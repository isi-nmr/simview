"""Expand the counted parts of a live PPG before SimView schedules its events."""

from collections import ChainMap, defaultdict
from dataclasses import dataclass, field
import itertools
import math
import operator
import re

from .ppg_acquisition import (
    SCAN_TAG_COUNTERS, TOPSPIN_DUMMY_COUNTS, TOPSPIN_PRESCAN_ACTIONS, TopSpinOutputFiles, topspin_buffer_count,
    topspin_receiver_channel,
)
from .ppg_decoupling import apply_rf_controls, cpd_bilevel_relation, rf_control_actions, rf_control_state
from .ppg_gradients import GRADIENT_VALUE_REGISTER, has_gradient_register_assignments, with_gradient_list_indices
from .ppg_loops import (
    ALIAS, ASSIGNMENT, CONDITIONAL_JUMP, COUNTED, COUNTER_INDEX_ASSIGNMENT, NUMERIC_FUNCTIONS, PROGRAM_EXIT,
    QUOTED_CONDITION, TIMING_LITERAL, UNCONDITIONAL_JUMP, collect_ppg_loops, counter_instructions,
    counter_references, has_pulse_list_index_assignments, integer_value, numeric_value, relation_round,
    timing_instructions, timing_targets,
)
from .ppg_phases import (
    DIRECT_PHASE, PHASE_ARITHMETIC, PHASE_CONTINUATION, PHASE_GROUP, PHASE_PROGRAM, PhaseProgramState,
    current_phase_entry, direct_phase_key,
    phase_correction, phase_offset, phase_pointer_changes, phase_program_increments, phase_tables_by_name,
)
from .ppg_rf import POWER_VALUE_REGISTER, rf_inline_power_commands, rf_power_commands, watts_power
from .ppg_signals import ROTOR_OPERATION, TRIGGER_JUMP, describe_trigger_branch, nominal_rotor_period, rotor_trigger_input
from .ppg_timed_lists import DIRECT_FREQUENCY, frequency_offset_hz


COUNTER_TEST = re.compile(r"(\w+)\s*([<>]\s*=?|==|!=)\s*([+-]?\w+)")
CONDITIONAL_BLOCK = re.compile(QUOTED_CONDITION, re.I)
COMPARISONS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
               "==": operator.eq, "!=": operator.ne}
INVERSE_COMPARISON = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}
MAX_INSTRUCTIONS = 4000
MODULE_MARKER = re.compile(r";\s*exec_(begin|end)\s+([A-Za-z_]\w*)", re.I)
CHANNEL_SELECTOR = re.compile(r"exec_on_chan((?:\s*:\s*(?:f[1-8]|g1|t1))+)", re.I)
POINTER_ONLY = re.compile(r"(?:\w+\s*,\s*)?(?:0u\s*)?(?:\w+\.(?:inc|dec|res|store|restore)\s*)*", re.I)
LABEL = re.compile(r"(\w+)\s*,")


def independent_channel_blocks(codes, *, include_openers=False):
    """Group active hardware channel branches that share an exec_wait barrier."""
    tracks = {}
    joins = set()
    branches = []
    claimed = set()
    opening = None

    def finish_group(*, joined=True):
        if branches:
            group = branches[0][0]
            for start, wait in branches:
                tracks.update((index, (group, start)) for index in range(start if include_openers else start + 1, wait))
            if joined:
                joins.add(branches[-1][1])
            branches.clear()
        claimed.clear()

    for index, code in enumerate(codes):
        command = code.casefold()
        selector = CHANNEL_SELECTOR.fullmatch(command) if command.startswith("exec_on_chan") else None
        if selector or command == "exec_on_other":
            channels = set(re.findall(r"\w+", selector[1])) if selector else {"other"}
            if opening is not None or "other" in claimed or claimed.intersection(channels):
                finish_group()
            claimed.update(channels)
            opening = index
        elif command == "exec_wait" and opening is not None:
            branches.append((opening, index))
            opening = None
        elif command and opening is None:
            finish_group()
    if opening is not None:
        branches.append((opening, len(codes)))
    finish_group(joined=opening is None)
    return tracks, joins


def independent_phase_channels(codes):
    """Map branch instructions to their synthesizers and timing controller (0)."""
    if not any(code.casefold().startswith("exec_on_chan") for code in codes):
        return {}
    tracks, _ = independent_channel_blocks(codes, include_openers=True)
    explicit = defaultdict(set)
    selected = {}
    for group, branch in dict.fromkeys(tracks.values()):
        if selector := CHANNEL_SELECTOR.fullmatch(codes[branch]):
            channels = {0 if name == "t1" else int(name[1]) for name in re.findall(r"f[1-8]|t1", selector[1].casefold())}
            selected[branch] = channels
            explicit[group].update(channels)
    all_controllers = set(range(9))
    for group, branch in dict.fromkeys(tracks.values()):
        if branch not in selected:
            selected[branch] = all_controllers - explicit[group]
    return {index: selected[branch] for index, (_, branch) in tracks.items()}


@dataclass(frozen=True)
class Jump:
    destination: int
    condition: str | None = None
    comparison: tuple | None = None
    trigger: str | None = None


@dataclass
class LoopRepeat:
    """Record one iteration whose integer counter updates may be replayed."""

    start: int
    end: int
    other_loops: dict
    pending: dict
    memory_buffers: tuple[int, ...]
    rf_controls: dict
    records: list = field(default_factory=list)
    counters: dict = field(default_factory=dict)
    guards: list = field(default_factory=list)
    count_dependencies: set = field(default_factory=set)

    def safe_repeats(self, limit):
        if self.count_dependencies.intersection(self.counters):
            return 0

        def guards_stay_constant(repeats):
            for left, left_value, compare, right, right_value in self.guards:
                before = left_value - right_value
                after = before + repeats * (self.counters.get(left, 0) - self.counters.get(right, 0))
                if compare(before, 0) != compare(after, 0):
                    return False
                if compare in (operator.eq, operator.ne) and before * after < 0:
                    return False
            return True

        # Additive counters make each comparison affine in the iteration.
        # Stop before a possible guard transition and execute it normally.
        low, high = 0, limit + 1
        while high - low > 1:
            middle = (low + high) // 2
            if guards_stay_constant(middle):
                low = middle
            else:
                high = middle
        return low


def fold_counter_blocks(records, parameters, counter_lists):
    """Translate runtime if/else blocks into conditional jumps."""
    normalized = []
    for record in records:
        code = record["text"].partition(";")[0].strip()
        combined = re.fullmatch(r"(\})\s*(else)\s*(\{)?", code, re.I)
        opening = re.fullmatch(r'(if\s*(?:\(.*\)|"[^"]+")|else|loop\s+\w+)\s*(\{)', code, re.I)
        if match := combined or opening:
            normalized.extend({**record, "text": part} for part in match.groups() if part)
        else:
            normalized.append(record)
    codes = [record["text"].partition(";")[0].strip() for record in normalized]
    counters = set(counter_lists)
    counters.update(match[1] for code in codes
                    if (match := ASSIGNMENT.fullmatch(code) or ALIAS.fullmatch(code)))
    counters.update(name for code in codes for name, _ in counter_instructions(code))

    def counter_operand(token):
        return token in counters or numeric_value(token, parameters, {}, {}) is not None

    statements = [index for index, code in enumerate(codes) if code]
    positions = {index: position for position, index in enumerate(statements)}
    blocks = {}
    braces = []
    for index in statements:
        if codes[index] == "{":
            braces.append(index)
        elif codes[index] == "}" and braces:
            blocks[braces.pop()] = index

    changes = {}
    for position, index in enumerate(statements):
        guard = CONDITIONAL_BLOCK.fullmatch(codes[index])
        if not guard:
            continue
        condition = guard[1].strip()
        simple = COUNTER_TEST.fullmatch(condition)
        dependencies = counter_references((condition,), {}) - NUMERIC_FUNCTIONS.keys()
        if not all(counter_operand(name) for name in dependencies):
            continue
        following = position + 1
        opening = statements[following] if following < len(statements) else None
        if opening not in blocks:
            continue
        closing = blocks[opening]
        following = positions[closing] + 1
        alternate = statements[following] if following < len(statements) else None
        alternate_open = (statements[following + 1] if alternate is not None and codes[alternate].lower() == "else"
                          and following + 1 < len(statements) else None)
        alternative = blocks.get(alternate_open)
        if simple:
            left, comparison, right = simple.groups()
            inverse = f"{left} {INVERSE_COMPARISON[''.join(comparison.split())]} {right}"
        else:
            inverse = f"!({condition})"
        past_then = f"__simview_after_guard_{index}"
        branch = {**normalized[index], "text": f'if "{inverse}" goto {past_then}'}
        changes[index] = opening, [branch]
        label = {**normalized[closing], "text": f"{past_then},"}
        if alternative is None:
            changes[closing] = closing, [label]
        else:
            past_else = f"__simview_after_else_{index}"
            changes[closing] = alternate_open, [{**normalized[closing], "text": f"goto {past_else}"}, label]
            changes[alternative] = alternative, [{**normalized[alternative], "text": f"{past_else},"}]
    if not changes:
        return records
    result = []
    index = 0
    while index < len(normalized):
        if index in changes:
            index, block = changes[index]
            result.extend(block)
        else:
            result.append(normalized[index])
        index += 1
    return result


def unit_counter_guard(expression, update, *, exits=False):
    comparison = COUNTER_TEST.fullmatch(expression.strip())
    if not comparison:
        return None
    counter, operator_name, bound = comparison.groups()
    operator_name = "".join(operator_name.split())
    if not counter.isidentifier() or operator_name not in (">", ">=", "<", "<="):
        return None
    if exits:
        operator_name = INVERSE_COMPARISON[operator_name]
    operation = "-" if operator_name.startswith(">") else "+"
    step = re.escape(operation)
    if re.fullmatch(rf'"\s*{counter}\s*(?:{step}=\s*1|=\s*{counter}\s*{step}\s*1)\s*"', update):
        return counter, operator_name, bound, -1 if operation == "-" else 1
    return None


def unit_counter_count(guard, initial=None):
    counter, operator_name, bound, step = guard
    if initial is not None:
        counter = f"({initial})"
    distance = f"{counter} - ({bound})" if step < 0 else f"({bound}) - {counter}"
    # A strict guard needs the ceiling, and an inclusive guard runs once
    # past an exact match. The body always runs once before either test.
    extra_step = "1" if operator_name.endswith("=") else f"(({distance}) % 1 != 0)"
    return f"max(1, trunc({distance}) + {extra_step})"


def fold_linear_counter_loops(records):
    """Expose unit-counter back edges, including a separate limit in the tail."""
    codes = [record["text"].partition(";")[0].strip() for record in records]
    aliases = {match[1]: match[2] for code in codes if (match := ALIAS.fullmatch(code))}
    first_labels = {}
    for index, code in enumerate(codes):
        if label := LABEL.match(code):
            first_labels.setdefault(label[1], index)
    labels = {}
    edges = {}
    candidates = []
    previous_code = {}
    previous = -1
    for index, code in enumerate(codes):
        previous_code[index] = previous
        if code:
            previous = index
        if label := LABEL.match(code):
            labels[label[1]] = index
        if jump := re.search(r"\bgoto\s+(\w+)\s*$", code, re.I):
            edges[index] = labels.get(jump[1], first_labels.get(jump[1]))
            if (guard := CONDITIONAL_JUMP.fullmatch(code)) and edges[index] is not None and edges[index] < index:
                candidates.append((index, edges[index], guard))
        elif counted := COUNTED.fullmatch(code):
            edges[index] = labels.get(counted[2])

    planned = records
    limited = {}
    for end, start, guard in candidates:
        tail = [index for index in range(start + 1, end) if codes[index]]
        if not tail or not (close_guard := unit_counter_guard(guard[1], codes[tail[-1]])):
            continue
        counter, _, bound, _ = close_guard
        if (aliases.get(counter, "").strip() in {"PVM_DummyScans", "NDummyScans"}
                and close_guard[1:] == (">=", "0", -1)
                and any(closer > end and target == start and COUNTED.fullmatch(codes[closer])
                        for closer, target in edges.items())):
            # The last pass through the countdown body is the first
            # acquisition. Keep the jump so the preview can separate them.
            continue
        dependencies = counter_references((bound,), aliases)
        if counter in dependencies:
            continue
        dependencies.update(counter_references((counter,), aliases))
        update = tail[-1]
        exit_index = None
        nested_updates = ()
        count = unit_counter_count(close_guard)
        exit_target = edges.get(tail[-2]) if len(tail) >= 3 else None
        if (exit_target is not None and exit_target > end
                and (exit_jump := CONDITIONAL_JUMP.fullmatch(codes[tail[-2]]))
                and (exit_guard := unit_counter_guard(exit_jump[1], codes[tail[-3]], exits=True))):
            exit_counter, _, exit_bound, _ = exit_guard
            exit_dependencies = counter_references((exit_bound,), aliases)
            if {counter, exit_counter} & exit_dependencies or exit_counter in dependencies:
                continue
            dependencies.update(counter_references((exit_counter,), aliases) | exit_dependencies)
            update, exit_index = tail[-3:-1]
            count = f"min({count}, {unit_counter_count(exit_guard)})"
        elif len(tail) >= 2 and tail[-2] in limited:
            inner_end = tail[-2]
            inner_start, inner_update, inner_exit, inner_close, inner_limit = limited[inner_end]
            reset = previous_code[inner_start]
            if reset <= start or not (assignment := ASSIGNMENT.fullmatch(codes[reset])):
                continue
            inner_counter, _, inner_bound, _ = inner_close
            limit_counter, _, limit_bound, _ = inner_limit
            if assignment[1] != inner_counter or assignment[2]:
                continue
            bounds = counter_references((assignment[3], inner_bound, limit_bound), aliases)
            inner_counters = {inner_counter, limit_counter}
            if inner_counters & dependencies or (inner_counters | {counter}) & bounds:
                continue
            if any(start <= source < reset and target is not None and target > reset
                   for source, target in edges.items()):
                continue
            dependencies.update(bounds | counter_references(inner_counters, aliases))
            shots = unit_counter_count(inner_close, assignment[3])
            remaining = unit_counter_count(inner_limit)
            # Each full outer pass consumes a fixed number of shots. The
            # final partial pass ends at the inner loop's acquisition limit.
            count = f"min({count}, 1 + trunc(({remaining} - 1) / {shots}))"
            exit_index = inner_exit
            nested_updates = (reset, inner_update, previous_code[inner_end])
        pointer_dependencies = {name.casefold() for name in dependencies}
        # A jump may leave the loop or enter between its label and closer. An
        # internal jump must still reach the update before it tests the guard.
        if any((start <= source < end and source != exit_index and (target is None or not start <= target <= update))
               or (not start <= source <= end and target is not None and start < target <= end)
               for source, target in edges.items()):
            continue
        body = (codes[index] for index in range(start, update) if index not in nested_updates)
        if any((assignment := ASSIGNMENT.fullmatch(code)) and assignment[1] in dependencies
               or (assignment := COUNTER_INDEX_ASSIGNMENT.fullmatch(code)) and assignment[1].casefold() in pointer_dependencies
               or any(name in dependencies for name, _ in counter_instructions(code))
               or any(name in pointer_dependencies for name, _, _ in timing_instructions(code))
               or any(name in pointer_dependencies for name, _ in phase_pointer_changes(code, ()))
               or PROGRAM_EXIT.fullmatch(code)
               for code in body):
            continue
        if planned is records:
            planned = list(records)
        prefix = label[0] + " " if (label := LABEL.match(codes[end])) else ""
        planned[end] = {**records[end], "text": f"{prefix}lo to {guard['target']} times {count}",
                        "source_text": records[end]["text"], "loop_label": counter}
        if exit_index is None:
            planned[end]["counter_guard"] = close_guard
        else:
            exits = planned[exit_index].get("loop_exits", ())
            planned[exit_index] = {**records[exit_index], "loop_exits": (*exits, end)}
            if not nested_updates:
                limited[end] = start, update, exit_index, close_guard, exit_guard
    return planned


def has_early_exit(codes):
    """Detect an exit followed by program instructions, ignoring phase tables."""
    after_exit = False
    phase_table = False
    for text in codes:
        code = text.strip()
        if PROGRAM_EXIT.fullmatch(code):
            after_exit = True
            phase_table = False
        elif after_exit and code:
            if PHASE_PROGRAM.fullmatch(code):
                phase_table = True
            elif not (phase_table and PHASE_CONTINUATION.fullmatch(code)):
                return True
    return False


def use_compiled_epi_train(structure):
    """The compact waveform builder expects one shaped train and a gate at EpiD2."""
    parameters = structure["parameters"]
    return (parameters.get("PVM_EpiRampMode") != "SystemRamp"
            and parameters.get("PVM_EpiPrefixNavYes") not in ("Yes", 1)
            and parameters.get("PVM_EpiDynCorr") not in ("Yes", 1)
            and parameters.get("PVM_MbEncNBands", 1) == 1)


def execute_records(records, structure, *, observe=None, skip_limit=None, repeat_pointers=None,
                    instruction_limit=MAX_INSTRUCTIONS, setup_cycles=1, checkpoint=None, extend_limit=None,
                    trigger_decision=None, setup_boundaries=False, dummy_navigation=None, record_sink=None):
    """Return the preview trace and whether it reached the instruction limit."""
    if record_sink is not None and (extend_limit is not None or trigger_decision is not None):
        raise ValueError("Streaming cannot use callbacks that inspect the expanded trace.")
    codes = [(record["source_text"] if (setup_cycles > 1 or setup_boundaries) and record.get("setup_cycle_end")
              else record["text"])
             .partition(";")[0].strip() for record in records]
    aliases = {match[1]: match[2] for code in codes if (match := ALIAS.fullmatch(code))}
    declared_counters = {match[1] for code in codes
                         if (match := re.match(r"define\s+loopcounter\s+(\w+)\b", code, re.I))}
    topspin = structure.get("topspin_source") or any(record.get("topspin_acquisition") for record in records)
    phase_channels = independent_phase_channels(codes) if topspin else {}
    parameters = {**structure["parameters"], **structure.get("loop_values", {})}
    frequency_names = set(structure.get("frequency_program_lists", ())) | set(structure.get("frequency_lists_hz", ()))
    frequency_commands = {}
    phase_commands = {}
    absolute_phases = {}
    rf_commands = {}
    power_lists = structure.get("power_program_lists", {})
    power_commands = {}
    inline_power_commands = {}
    power_assignments = False
    for index, code in enumerate(codes):
        if '"' in code:
            if assignment := ASSIGNMENT.fullmatch(code):
                power_assignments |= bool(POWER_VALUE_REGISTER.fullmatch(assignment[1]))
            continue
        if commands := rf_power_commands(code, power_lists):
            power_commands[index] = commands
        if commands := rf_inline_power_commands(code):
            inline_power_commands[index] = commands
        if commands := rf_control_actions(code) or records[index].get("rf_final_controls") or records[index].get("rf_wait_controls"):
            rf_commands[index] = commands
        changes = [match for match in DIRECT_FREQUENCY.findall(code) if match[0].strip().casefold() not in frequency_names]
        if changes:
            frequency_commands[index] = changes
        if phases := DIRECT_PHASE.findall(code):
            absolute_phases[index] = phases
        if topspin and not records[index].get("topspin_mc_phase_change"):
            if commands := PHASE_ARITHMETIC.findall(code):
                phase_commands[index] = commands
    phase_increments = phase_program_increments(codes) if phase_commands else {}
    loops = collect_ppg_loops(records, structure, aliases)
    topspin_loops = {record["topspin_scan_end"]: index for index, record in enumerate(records) if "topspin_scan_end" in record}
    mc_loops = {record["topspin_mc_end"]: index for index, record in enumerate(records) if "topspin_mc_end" in record}
    first_labels = {}
    for index, code in enumerate(codes):
        if label := LABEL.match(code):
            first_labels.setdefault(label[1], index)
    labels = {}
    branches = {}
    counted_starts = defaultdict(list)
    pointer_loops = set()
    block_starts = {}
    jumps = {}
    receiver_delays = [delay for record in records if (group := record.get("topspin_adc_delay_group"))
                       for delay in group[1] if delay is not None]
    if any(record.get("topspin_prescan_receiver") for record in records):
        receiver_delays.extend(TOPSPIN_PRESCAN_ACTIONS)
    rotor_stores = {index: match[2].casefold() for index, code in enumerate(codes) if '"' not in code
                    and (match := ROTOR_OPERATION.search(code)) and match[2]}
    rotor_period = nominal_rotor_period(parameters) if rotor_stores and rotor_trigger_input(codes) else None
    timed = timing_targets([*codes, *receiver_delays, *rotor_stores.values()])
    phase_groups = {}
    phase_setup_delays = defaultdict(list)
    delay_names = {"de", *structure.get("delay_names", ())} | {name.casefold() for name in timed}
    if topspin:
        for index, code in enumerate(codes):
            for token, symbol, corrected, channel in PHASE_GROUP.findall(code):
                is_delay = (token.casefold() in delay_names or TIMING_LITERAL.fullmatch(token)
                            or re.fullmatch(r"d\d+", token, re.I))
                if is_delay:
                    phase_setup_delays[index].append(token)
                phase_groups.setdefault(index, []).append((symbol, corrected, int(channel), token if is_delay else None))
    if not phase_setup_delays:
        phase_groups.clear()
    has_receiver_reference = any(corrected and delay for groups in phase_groups.values()
                                 for _, corrected, _, delay in groups)
    structured = {loop["source_record_index"] for index, loop in loops.items()
                  if loop["source_record_index"] != index}
    compact_epi = use_compiled_epi_train(structure)

    for index, code in enumerate(codes):
        if label := LABEL.match(code):
            labels[label[1]] = index
        if match := COUNTED.fullmatch(code):
            delay, target, expression = match.groups()
            start = labels.get(target)
            if start is None:
                raise ValueError(f"Unresolved counted loop at {records[index]['source']}:{records[index]['line']}")
            if (expression == "PVM_MbEpiSegShift" and expression not in parameters
                    and parameters.get("PVM_MbEncNBands") == 1
                    and all(not item or re.fullmatch(r"(?:\w+\s*,\s*)?0u(?:\s+mbBlipFactor\.inc)?", item, re.I)
                            for item in codes[start:index])):
                # The single-band method leaves this zero-time blip-list shift unset.
                continue
            branches[index] = start, expression, delay
            counted_starts[start].append(index)
            if not delay and all(POINTER_ONLY.fullmatch(item) for item in codes[start:index]):
                pointer_loops.add(index)
        elif match := CONDITIONAL_JUMP.fullmatch(code):
            condition, target = match.groups()
            destination = labels.get(target, first_labels.get(target))
            if destination is None:
                raise ValueError(f"Unresolved jump target {target} at {records[index]['source']}:{records[index]['line']}")
            simple = COUNTER_TEST.fullmatch(condition.strip())
            comparison = None
            if simple:
                left, operator_name, right = simple.groups()
                comparison = left, COMPARISONS["".join(operator_name.split())], right
            jumps[index] = Jump(destination, condition, comparison)
        elif match := UNCONDITIONAL_JUMP.fullmatch(code):
            target = match["target"]
            destination = labels.get(target, first_labels.get(target))
            if destination is None:
                raise ValueError(f"Unresolved jump target {target} at {records[index]['source']}:{records[index]['line']}")
            jumps[index] = Jump(destination)
        elif trigger := TRIGGER_JUMP.fullmatch(code):
            if trigger_decision is None or observe is not None:
                raise ValueError(describe_trigger_branch(trigger))
            target = trigger["target"]
            destination = labels.get(target, first_labels.get(target))
            if destination is None:
                raise ValueError(f"Unresolved jump target {target} at {records[index]['source']}:{records[index]['line']}")
            jumps[index] = Jump(destination, trigger=trigger["trigger"])
        elif index in loops:
            loop = loops[index]
            start = loop["start_record_index"]
            opener = loop["source_record_index"]
            if opener != index:
                # The combined EPI renderer needs its original loop to build
                # simultaneous gradient and receiver timing for the train.
                if compact_epi and records[opener]["source"].casefold() == "epi.mod":
                    continue
                block_starts[opener] = start, index, loop["count_token"]
                branches[index] = start, None, None
                continue
            raise ValueError(f"Unresolved loop at {records[index]['source']}:{records[index]['line']}")
        elif (re.search(r"\b(?:goto|lo\s+to)\b", code, re.I) or re.match(r'if\s+"', code, re.I)
              or re.match(r"loop\b", code, re.I) and index not in structured and code.split()[0] not in timed):
            raise ValueError(f"Unsupported jump at {records[index]['source']}:{records[index]['line']}")

    zero_skip = set(pointer_loops)
    for start, ends in counted_starts.items():
        # A shared label can also begin alternative loops on different jump paths.
        # Only skip from that label if the path cannot go around this closer.
        for end in ends:
            if len(ends) == 1 or all(start <= jump.destination <= end
                                     for index, jump in jumps.items() if start <= index < end):
                zero_skip.add(end)

    tagged_scans = any(record.get("scan_tag_job") for record in records)
    if not (branches or jumps or timed or topspin or frequency_commands or absolute_phases or rf_commands or tagged_scans
            or has_early_exit(codes)
            or power_commands or inline_power_commands or power_assignments
            or has_pulse_list_index_assignments(codes, structure) or has_gradient_register_assignments(codes)) and not any(
            record.get("unsupported_relation") or record.get("unsupported_topspin_mc") for record in records):
        return records, False
    parameters.update((name, value) for name, value in structure.get("initial_timing", {}).items() if name in timed)
    timing = {name.casefold(): parameters.get(name) for name in timed}
    register_updates = {index: updates for index, code in enumerate(codes)
                        if (updates := tuple(counter_instructions(code)))}
    timing_updates = {index: updates for index, code in enumerate(codes)
                      if (updates := tuple(timing_instructions(code)))}
    assignments = {}
    for index, code in enumerate(codes):
        if match := ASSIGNMENT.fullmatch(code):
            name, operation, expression = match.groups()
            if operation:
                # Normalize the update for dependency tracking and repeat detection.
                operand = expression.strip()
                operand = operand if operand.isdecimal() else f"({operand})"
                expression = f"{name} {operation} {operand}"
            assignments[index] = name, expression
    counter_lists = structure.get("loop_counter_lists", {})
    timed_lists = structure.get("timed_relation_lists", {})
    list_entries = {**counter_lists, **timed_lists}
    cpd_bilevel = {name: relation for name, source in structure.get("cpd_program_sources", {}).items()
                   if (relation := cpd_bilevel_relation(source))}
    expressions = [*aliases, *(loop["count_token"] for loop in loops.values()),
                   *(selector for commands in power_commands.values() for selector, _, _, unit in commands if unit),
                   *(expression for _, expression in cpd_bilevel.values()),
                   *(jump.condition for jump in jumps.values() if jump.condition is not None),
                   *(expression for changes in frequency_commands.values() for expression, _, _ in changes),
                   *(expression for phases in absolute_phases.values() for expression in phases),
                   *(argument for commands in phase_commands.values() for _, _, _, _, argument in commands if argument)]
    index_assignments = {index: match.groups() for index, code in enumerate(codes)
                         if (match := COUNTER_INDEX_ASSIGNMENT.fullmatch(code))}
    referenced_lists = {name.casefold() for name in counter_references(
        [*expressions, *(expression for _, expression in assignments.values()),
         *(expression for _, expression in index_assignments.values())], aliases)}
    referenced_lists.update(name.casefold() for name, _ in index_assignments.values())
    referenced_lists.update(selector for commands in power_commands.values() for selector, _, _, unit in commands
                            if unit is None
                            if selector in power_lists)
    list_names = {name.casefold(): name for name, entries in list_entries.items()
                  if (name in counter_lists and len(entries) > 1) or name.casefold() in referenced_lists}
    list_positions = dict.fromkeys(list_names, 0)
    saved_positions = list_positions.copy()
    pointer_changes = {}
    pointer_assignments = {}
    if list_names:
        for index, code in enumerate(codes):
            changes = [(name, mode) for name, mode in phase_pointer_changes(code, ()) if name in list_names]
            if changes:
                pointer_changes[index] = changes
        pointer_assignments = {index: assignment for index, assignment in index_assignments.items()
                               if assignment[0].casefold() in list_names}
    expressions.extend(expression for _, expression in pointer_assignments.values())
    tracked = counter_references(expressions, aliases)
    tracked.update(timed)
    if tagged_scans:
        tracked.update(SCAN_TAG_COUNTERS)
    tracked.update(counter_references((increment for updates in timing_updates.values()
                                       for _, increment, operation in updates if operation != "r"), aliases))
    legacy_phase_tables = {name: table for (name, channel), table in structure.get("rf_phase_lists", {}).items()
                           if topspin and channel == 0 and len(table) and re.fullmatch(r"ph\d+", name)}
    tracked.update(name for index, (name, _) in assignments.items()
                   if re.fullmatch(r"l\d+", name, re.I) or name in legacy_phase_tables or records[index].get("topspin_mc_phase")
                   or records[index].get("topspin_mc_gradient") or records[index].get("topspin_mc_pointer")
                   or POWER_VALUE_REGISTER.fullmatch(name) or GRADIENT_VALUE_REGISTER.fullmatch(name))
    while True:
        dependencies = counter_references((expr for name, expr in assignments.values() if name in tracked), aliases)
        additional = dependencies - tracked
        if not additional:
            break
        tracked.update(additional)
    assignments = {index: (name, expr) for index, (name, expr) in assignments.items() if name in tracked}
    dummy_counters = tuple(name for name, expression in aliases.items()
                           if not topspin and expression.strip() in {"PVM_DummyScans", "NDummyScans"}
                           and any(target == name and re.fullmatch(rf"{name}\s*-\s*1", update)
                                   for target, update in assignments.values()))
    expanded = []
    emit = expanded.append if record_sink is None else record_sink
    remaining = {}
    totals = {}
    pending_totals = {}
    runtime = {}
    temporaries = {}
    rf_controls = {}
    power_registers = {name.casefold(): value for name, value in parameters.items() if POWER_VALUE_REGISTER.fullmatch(name)}
    gradient_registers = {}
    channel_power = {}
    rf_scan_activation = 0
    cpd_programs = structure.get("cpd_program_names", {})
    relation_phases = legacy_phase_tables.keys() & tracked
    has_recph = any(record.get("topspin_receiver_phase_commands") for record in records)
    phase_tables = phase_tables_by_name(structure.get("rf_phase_lists", {})) if phase_groups or has_recph or phase_channels else {}
    phase_names = relation_phases | phase_tables.keys()
    phase_registers = tuple(name for name in phase_names if re.fullmatch(r"ph\d+", name))
    phase_pointer_instructions = {}
    if phase_names:
        for index, code in enumerate(codes):
            changes = tuple((name, operation) for name, operation in phase_pointer_changes(code, phase_registers)
                            if name in phase_names)
            if changes:
                phase_pointer_instructions[index] = changes
    phase_programs = {channel: PhaseProgramState(phase_names) for channel in (range(9) if phase_channels else (0,))}
    common_phase_program = phase_programs[0]
    default_phase_programs = tuple(phase_programs.values())
    scoped_phase_programs = {index: tuple(phase_programs[channel] for channel in channels)
                             for index, channels in phase_channels.items()}
    channel_phases = {}
    receiver_cycle_phases = {}
    explicit_receivers = set()
    mc_fid_positions = defaultdict(int)
    output_files = TopSpinOutputFiles(parameters) if any("topspin_file_actions" in record for record in records) else None
    buffer_counts = {receiver: topspin_buffer_count(parameters, receiver) for receiver in TOPSPIN_DUMMY_COUNTS}
    memory_buffers = dict.fromkeys(buffer_counts, 0)
    default_dummies = dict.fromkeys(buffer_counts, 0)
    buffer_dummies = {receiver: {} for receiver in buffer_counts}
    track_scans = topspin and ("nsdone" in tracked or bool(cpd_bilevel))
    buffer_scans = {}
    if track_scans:
        runtime["nsdone"] = 0
    if cpd_bilevel:
        parameters.setdefault("ds", 0)
    gradient_indices = {}

    def bilevel_selection(program):
        if relation := cpd_bilevel.get(program):
            register, expression = relation
            value = integer_value(expression, parameters, aliases, runtime)
            if value is not None and value > 0:
                return register, value
        return None

    def value(expression, record, values=None):
        number = integer_value(expression, parameters, aliases, runtime if values is None else values)
        if number is None:
            raise ValueError(f"Unresolved counter {expression} at {record['source']}:{record['line']}")
        return number

    def set_list_position(name, position):
        parameter = list_names[name]
        entries = list_entries[parameter]
        position %= len(entries)
        list_positions[name] = runtime[f"{parameter}.idx"] = position
        runtime[parameter] = entries[position]

    for name in list_names:
        set_list_position(name, 0)

    dummy_iterations = dict.fromkeys(dummy_navigation or (), 0)

    def counted_state(end):
        if end in dummy_iterations:
            return dummy_iterations[end], dummy_navigation[end]
        if end in totals:
            count = totals[end]
            return count - 1 - remaining[end], count
        if end not in pending_totals:
            expression = loops[end]["count_token"]
            resolved = integer_value(expression, parameters, aliases, runtime)
            if resolved is None and not loops[end]["runtime_count"]:
                fallback = loops[end]["count"]
                resolved = fallback if isinstance(fallback, int) else None
            if resolved is not None:
                pending_totals[end] = resolved
        return 0, pending_totals.get(end)

    def other_loops(end):
        return {key: (left, totals[key]) for key, left in remaining.items() if key != end}

    phase_state_changes = phase_names and (not phase_channels or phase_pointer_instructions or phase_groups
                                         or any(name in phase_names for name, _ in assignments.values()))
    can_skip = (observe is not None and skip_limit is not None and repeat_pointers is not None
                and not (pointer_changes or pointer_assignments or phase_state_changes))

    def timed_record(record):
        return {**record, "runtime_timing": timing} if timing else record

    def publish_timing(names):
        nonlocal timing
        updates = {}
        for name in names:
            value = runtime[name]
            try:
                updates[name.casefold()] = float(value) if value is not None else None
            except OverflowError:
                updates[name.casefold()] = None
        if updates:
            timing = {**timing, **updates}

    def track_count(end, expression, count):
        if iteration is None:
            return
        if count == 1 and (guard := records[end].get("counter_guard")):
            counter, comparison, bound, step = guard
            if counter not in aliases and bound not in aliases:
                left = numeric_value(counter, parameters, aliases, runtime)
                right = numeric_value(bound, parameters, aliases, runtime)
                if left is not None and right is not None:
                    # The count stays one for as long as the test after the
                    # first counter update stays false.
                    iteration.guards.append((counter, left + step, COMPARISONS[comparison], bound, right))
                    return
        iteration.count_dependencies.update(counter_references((expression,), aliases))

    iteration = None
    index = 0
    for instruction_number in itertools.count():
        if checkpoint is not None and instruction_number % 1024 == 0:
            checkpoint()
        if index == len(records):
            return expanded, False
        if instruction_number >= instruction_limit:
            next_limit = extend_limit(instruction_limit, expanded) if extend_limit is not None else None
            if next_limit is None or next_limit <= instruction_limit:
                break
            instruction_limit = next_limit
        record = records[index]
        active_phase_programs = scoped_phase_programs.get(index, default_phase_programs)
        if has_receiver_reference:
            if record.get("topspin_explicit_adc"):
                explicit_receivers.add(topspin_receiver_channel(record["topspin_receiver"]))
            if receiver := record.get("topspin_receiver_end"):
                explicit_receivers.discard(receiver)
            if preparation := record.get("topspin_scan_prepare"):
                explicit_receivers.discard(preparation[0])
        if relation_phases:
            relation_program = active_phase_programs[0] if len(active_phase_programs) == 1 else common_phase_program
            cursors, offsets, overrides = relation_program.snapshot()
            for phase in relation_phases:
                table = legacy_phase_tables[phase]
                runtime[phase] = overrides.get(phase, (table[cursors[phase] % len(table)] + offsets.get(phase, 0)) % 360)
        if record.get("unsupported_relation"):
            raise ValueError(f"Unsupported relation statement at {record['source']}:{record['line']}")
        if reason := record.get("unsupported_topspin_mc"):
            raise ValueError(f"Unsupported mc clause at {record['source']}:{record['line']}. {reason}")
        if record.get("relation_start"):
            temporaries.clear()
        values = ChainMap(temporaries, runtime) if "relation_start" in record else runtime
        if iteration and not iteration.start <= index <= iteration.end:
            iteration = None
        skipped_end = None
        for end in reversed(counted_starts.get(index, ())):
            if end in remaining or end in pending_totals:
                continue
            expression = branches[end][1]
            count = integer_value(expression, parameters, aliases, runtime)
            track_count(end, expression, count)
            if count == 0 and end in zero_skip:
                skipped_end = end
                break
            if count is not None:
                pending_totals[end] = count
        if skipped_end is not None:
            index = skipped_end + 1
            continue
        if index in block_starts:
            start, end, expression = block_starts[index]
            if iteration:
                iteration.count_dependencies.update(counter_references((expression,), aliases))
            count = value(expression, record)
            if count < 0:
                raise ValueError(f"Negative loop count {expression} at {record['source']}:{record['line']}")
            if count:
                totals[end] = count
                remaining[end] = count - 1
            index = start if count else end + 1
            continue
        if index in assignments:
            name, expression = assignments[index]
            if calculation := record.get("topspin_mc_point"):
                target, base, points = calculation
                if base and base not in runtime:
                    runtime[base] = numeric_value(target, parameters, aliases, runtime)
                schedule_loop, coordinates = record.get("topspin_mc_schedule", (None, {}))
                for group, point in points:
                    if group in coordinates:
                        entries = coordinates[group]
                        runtime[point] = 0 if entries is None else entries[counted_state(mc_loops[schedule_loop])[0]]
                        continue
                    if group not in mc_loops:
                        raise ValueError(f"Unresolved mc loop at {record['source']}:{record['line']}")
                    runtime[point] = counted_state(mc_loops[group])[0]
                iteration = None
            if name.startswith("$"):
                number = numeric_value(expression, parameters, aliases, values)
                if number is None:
                    raise ValueError(f"Unresolved temporary {name} at {record['source']}:{record['line']}")
                temporaries[name] = int(bool(number)) if name.startswith("$b") else number
                iteration = None
            elif phase := record.get("topspin_mc_phase"):
                offset = numeric_value(expression, parameters, aliases, values)
                if offset is None:
                    raise ValueError(f"Unresolved mc phase {phase} at {record['source']}:{record['line']}")
                for phase_program in active_phase_programs:
                    phase_program.calculate(phase, float(offset % 360))
            elif gradient := record.get("topspin_mc_gradient"):
                position = value(expression, record, values)
                gradient_indices = {**gradient_indices, gradient: position}
            elif pointer := record.get("topspin_mc_pointer"):
                position = value(expression, record, values)
                if pointer in list_names:
                    set_list_position(pointer, position)
                state = {"runtime_pointer_reset": {pointer: position}}
                if observe:
                    if not observe(index, counted_state, None, timing, state):
                        return expanded, True
                else:
                    emit({**record, **state})
                iteration = None
            elif name in timed:
                seconds = numeric_value(expression, parameters, aliases, values)
                try:
                    runtime[name] = float(seconds) if seconds is not None else None
                except OverflowError:
                    runtime[name] = None
                timing = {**timing, name.casefold(): runtime[name]}
                iteration = None
            elif (power_register := POWER_VALUE_REGISTER.fullmatch(name)) or GRADIENT_VALUE_REGISTER.fullmatch(name):
                number = numeric_value(expression, parameters, aliases, values)
                try:
                    runtime[name] = float(number) if number is not None else None
                except OverflowError:
                    runtime[name] = None
                if power_register:
                    power_registers = {**power_registers, name.casefold(): runtime[name]}
                else:
                    gradient_registers = {**gradient_registers, name: runtime[name]}
                iteration = None
            elif name in declared_counters or re.fullmatch(r"l\d+", name, re.I):
                if topspin and name in declared_counters:
                    number = numeric_value(expression, parameters, aliases, values)
                    if number is None:
                        raise ValueError(f"Unresolved counter {expression} at {record['source']}:{record['line']}")
                    runtime[name] = relation_round(number, 1)
                else:
                    runtime[name] = value(expression, record, values)
            elif name in phase_names:
                number = numeric_value(expression, parameters, aliases, values)
                if number is None:
                    raise ValueError(f"Unresolved phase entry {expression} at {record['source']}:{record['line']}")
                for phase_program in active_phase_programs:
                    phase_program.override(name, float(number % 360))
            else:
                number = numeric_value(expression, parameters, aliases, values)
                if number is None:
                    raise ValueError(f"Unresolved relation value {expression} at {record['source']}:{record['line']}")
                runtime[name] = number
            if iteration:
                step = re.fullmatch(rf"{name}\s*([+-])\s*(\d+)", expression)
                if step:
                    change = int(step[2]) if step[1] == "+" else -int(step[2])
                    iteration.counters[name] = iteration.counters.get(name, 0) + change
                else:
                    iteration = None
        elif index in jumps:
            if record.get("setup_cycle_end"):
                if setup_boundaries and observe is None:
                    emit({**record, "setup_boundary": True})
                setup_cycles -= 1
                if not setup_cycles:
                    return expanded, False
            jump = jumps[index]
            loop_exits = record.get("loop_exits", ())
            take_jump = True
            if jump.trigger is not None:
                take_jump = trigger_decision(jump.trigger, record, expanded)
                emit({**record, "runtime_trigger_decision": take_jump})
                iteration = None
            elif jump.condition is not None:
                outcome = numeric_value(jump.condition, parameters, aliases, values)
                if outcome is None:
                    raise ValueError(f"Unresolved condition {jump.condition} at {record['source']}:{record['line']}")
                take_jump = bool(outcome)
                # These loops' entry counts already include the early exit.
                if iteration and iteration.end not in loop_exits:
                    if jump.comparison is None:
                        iteration = None
                    else:
                        left, compare, right = jump.comparison
                        if left in aliases or right in aliases:
                            iteration = None
                        else:
                            left_value = numeric_value(left, parameters, aliases, runtime)
                            right_value = numeric_value(right, parameters, aliases, runtime)
                            iteration.guards.append((left, left_value, compare, right, right_value))
            if take_jump:
                if index in dummy_iterations and dummy_iterations[index] < dummy_navigation[index]:
                    if not observe(index, counted_state, None, timing):
                        return expanded, True
                    dummy_iterations[index] += 1
                for end in loop_exits:
                    # The final shot skips the normal closer but still ends
                    # the loop at this point in the displayed sequence.
                    current, count = counted_state(end)
                    if count is None or current + 1 != count:
                        raise ValueError(f"Unexpected early loop exit at {record['source']}:{record['line']}")
                    if observe and not observe(end, counted_state, None, timing):
                        return expanded, True
                destination = jump.destination
                for end in tuple(remaining):
                    start = branches[end][0]
                    # A branch in an overlapping inner loop can run before
                    # this loop's label while the loop is still counting.
                    if start <= index <= end and not start <= destination <= end:
                        del remaining[end], totals[end]
                for end in tuple(pending_totals):
                    start = loops[end]["start_record_index"]
                    if start <= index <= end and not start <= destination <= end:
                        del pending_totals[end]
                index = destination
                continue
        elif index in branches:
            start, expression, delay = branches[index]
            if index not in remaining:
                count = pending_totals.pop(index, None)
                if count is None:
                    count = value(expression, record) if expression is not None else 0
                    if iteration and expression is not None:
                        iteration.count_dependencies.update(counter_references((expression,), aliases))
                if count <= 0:
                    raise ValueError(f"Unresolved loop entry at {record['source']}:{record['line']}")
                totals[index] = count
                remaining[index] = count - 1
            if observe:
                state = rf_control_state(rf_controls)
                if not observe(index, counted_state, delay, timing, state):
                    return expanded, True
                if iteration:
                    iteration.records.append(index)
            elif delay:
                emit(timed_record({**record, "text": delay, **rf_control_state(rf_controls)}))
            if can_skip and (iteration is None or iteration.end == index):
                limit = min(remaining[index], skip_limit(index, *counted_state(index)))
                if iteration:
                    # The repeated path must leave enclosing and nested loop
                    # state unchanged. Its own remaining count advances here.
                    if (limit and iteration.other_loops == other_loops(index) and iteration.pending == pending_totals
                            and iteration.memory_buffers == tuple(memory_buffers.values())
                            and iteration.rf_controls == rf_controls):
                        skipped = iteration.safe_repeats(limit)
                        if skipped:
                            repeat_pointers(iteration.records, skipped)
                            for name, change in iteration.counters.items():
                                runtime[name] += skipped * change
                            publish_timing(timed.intersection(iteration.counters))
                            remaining[index] -= skipped
                    iteration = None
                if iteration is None and limit > 1 and remaining[index]:
                    iteration = LoopRepeat(start, index, other_loops(index), pending_totals.copy(),
                                           tuple(memory_buffers.values()), rf_controls)
            if remaining[index]:
                remaining[index] -= 1
                index = start
                continue
            del remaining[index], totals[index]
        elif index in pointer_assignments:
            name, expression = pointer_assignments[index]
            name = name.casefold()
            set_list_position(name, value(expression, record, values))
            if list_names[name] in timed_lists:
                state = {"runtime_pointer_reset": {name: list_positions[name]}}
                if observe:
                    if not observe(index, counted_state, None, timing, state):
                        return expanded, True
                else:
                    emit({**record, **state})
        else:
            dummy_scan = False
            acquisition_receiver = None
            if record.get("topspin_acquisition"):
                acquisition_receiver = topspin_receiver_channel(record["topspin_receiver"])
                if (end := topspin_loops.get(record["topspin_scan_group"])) is not None:
                    counted_state(end)
                dummy_scan = runtime.get(TOPSPIN_DUMMY_COUNTS[acquisition_receiver], 0) > 0
            elif receiver := record.get("topspin_prescan_receiver"):
                dummy_scan = runtime.get(TOPSPIN_DUMMY_COUNTS[receiver], 0) > 0
            state = {}
            if any((numeric_value(name, parameters, aliases, values) or 0) > 0 for name in dummy_counters):
                state["pv_dummy_scan"] = True
            if record.get("scan_tag_job"):
                state["runtime_scan_tags"] = tuple(integer_value(name, parameters, aliases, values) for name in SCAN_TAG_COUNTERS)
            for selector, channel, position, unit in power_commands.get(index, ()):
                if unit is not None:
                    number = numeric_value(selector, parameters, aliases, values)
                    try:
                        level = float(number) if number is not None else math.nan
                    except OverflowError:
                        level = math.nan
                    power = watts_power(level) if unit == "W" else (level, "dB") if math.isfinite(level) else None
                elif selector in power_lists:
                    unit, entries = power_lists[selector]
                    if position is None:
                        position = list_positions.get(selector, 0)
                    power = (entries[position % len(entries)], unit) if entries else None
                else:
                    power = watts_power(power_registers.get(f"{selector[:2]}w{selector[2:]}"))
                channel_power = {**channel_power, channel: power}
            if channel_power:
                state["runtime_rf_power"] = channel_power
            if power_registers:
                state["runtime_power_registers"] = power_registers
            for selector, channel in inline_power_commands.get(index, ()):
                power = watts_power(power_registers.get(f"plw{selector[2:]}"))
                channel_power = {**channel_power, channel: power}
            rf_controls = apply_rf_controls(
                rf_controls, rf_commands.get(index), cpd_programs, instruction_number, bilevel_selection)
            scan_controls = record.get("rf_scan_controls")
            if scan_controls and record.get("rf_scan_start"):
                rf_scan_activation = instruction_number
                affected = {channel for _, channel in scan_controls}
                rf_controls = {channel: control for channel, control in rf_controls.items() if channel not in affected}
            active = apply_rf_controls(rf_controls, scan_controls, cpd_programs, rf_scan_activation, bilevel_selection)
            state.update(rf_control_state(active, instruction_number))
            if acquisition_receiver and buffer_counts[acquisition_receiver] > 1:
                state["adc_memory_buffer"] = memory_buffers[acquisition_receiver] + 1
            if dummy_scan:
                state["topspin_dummy"] = True
            elif record.get("topspin_acquisition") and (group := record.get("topspin_mc_fid_group")) is not None:
                state["adc_fid_index"] = mc_fid_positions[group]
            if phase_channels:
                state["runtime_channel_phase_programs"] = {channel: program.snapshot() for channel, program in phase_programs.items()}
            else:
                _, offsets, overrides = common_phase_program.snapshot()
                if offsets:
                    state["runtime_phase_offsets"] = offsets
                if overrides:
                    state["runtime_phase_overrides"] = overrides
            if commands := record.get("topspin_receiver_phase_commands"):
                settings = []
                for channel, symbol in commands:
                    program = phase_programs.get(channel, common_phase_program)
                    entry = current_phase_entry(symbol, channel, phase_tables, *program.snapshot())
                    phase = entry[0] if entry is not None else None
                    receiver_cycle_phases[channel] = (symbol, phase)
                    settings.append((channel, symbol, phase))
                state["runtime_receiver_phase_setups"] = tuple(settings)
            if receiver_cycle_phases and record.get("topspin_explicit_adc") and not record.get("topspin_receiver_phase"):
                channel = topspin_receiver_channel(record["topspin_receiver"])
                if (setting := receiver_cycle_phases.get(channel)) and setting[1] is not None:
                    state["runtime_receiver_cycle_phase"] = setting
            if gradient_indices:
                state["runtime_gradient_indices"] = gradient_indices
            if gradient_registers:
                state["runtime_gradient_registers"] = gradient_registers
            if commands := frequency_commands.get(index):
                changes = []
                for expression, options, channel in commands:
                    flags = set(options.casefold().split())
                    frequency = numeric_value(expression, parameters, aliases, values)
                    if frequency is None or flags - {"sfo", "bf", "hz", "ppm", "receive"}:
                        continue
                    offset = frequency_offset_hz(frequency, channel, parameters,
                                                 "bf" if "bf" in flags else "sfo", "ppm" if "ppm" in flags else "hz")
                    if offset is not None:
                        changes.append(("Rx" if "receive" in flags else "Tx", f"f{channel}", expression, offset, offset))
                state["runtime_frequency_offsets"] = changes
            if phases := absolute_phases.get(index):
                state["runtime_direct_phases"] = {
                    direct_phase_key(expression): float(phase % 360) for expression in phases
                    if (phase := numeric_value(expression, parameters, aliases, values)) is not None}
            if groups := phase_groups.get(index):
                applied = []
                reference_updates = []
                for symbol, corrected, channel, delay in groups:
                    program = phase_programs.get(channel, common_phase_program)
                    entry = current_phase_entry(symbol, channel, phase_tables, *program.snapshot(),
                                                direct_values=state.get("runtime_direct_phases"))
                    if entry is not None:
                        name = symbol.casefold().strip().removesuffix("^").rstrip()
                        if corrected:
                            name += ":r"
                            if delay and channel in explicit_receivers:
                                correction = phase_correction(name, parameters,
                                                              default=phase_offset(parameters, "PH_ref"))
                                reference_updates.append((channel, name, (entry[0] + correction) % 360, delay))
                                continue
                            entry = (float((entry[0] + phase_correction(name, parameters)) % 360), *entry[1:])
                        channel_phases[channel] = (name, entry)
                        if delay:
                            applied.append((channel, symbol, entry[0], delay))
                if index in phase_setup_delays:
                    state["runtime_phase_setup"] = phase_setup_delays[index], applied
                if reference_updates:
                    state["runtime_receiver_reference"] = reference_updates
            if channel_phases:
                state["runtime_channel_phases"] = channel_phases.copy()
            if actions := record.get("topspin_file_actions"):
                try:
                    writes = output_files.apply(actions, lambda token: value(token, record))
                except ValueError as error:
                    raise ValueError(f"{error} at {record['source']}:{record['line']}") from error
                if writes:
                    state["topspin_file_writes"] = writes
                iteration = None
            if observe:
                if not observe(index, counted_state, None, timing, state):
                    return expanded, True
                if iteration:
                    iteration.records.append(index)
            else:
                emit(timed_record({**record, **state} if state else record))
            if PROGRAM_EXIT.fullmatch(codes[index]):
                return expanded, False
        finished_receiver = record.get("topspin_scan_finish")
        if finished_receiver:
            register = TOPSPIN_DUMMY_COUNTS[finished_receiver]
            if dummies := runtime.get(register, 0):
                buffer = memory_buffers[finished_receiver]
                runtime[register] = buffer_dummies[finished_receiver][buffer] = dummies - 1
                iteration = None
        if track_scans and finished_receiver == 1:
            runtime["nsdone"] += 1
            if buffer_counts[1] > 1:
                buffer_scans[memory_buffers[1]] = runtime["nsdone"]
                iteration = None
            elif iteration:
                iteration.counters["nsdone"] = iteration.counters.get("nsdone", 0) + 1
        if preparation := record.get("topspin_scan_prepare"):
            receiver, count = preparation
            default_dummies[receiver] = runtime[TOPSPIN_DUMMY_COUNTS[receiver]] = count
            buffer_dummies[receiver].clear()
            if track_scans and receiver == 1:
                buffer_scans.clear()
                runtime["nsdone"] = -count
            iteration = None
        for receiver, advance in record.get("topspin_buffer_steps", ()):
            size = buffer_counts[receiver]
            if size > 1:
                buffer = (memory_buffers[receiver] + 1) % size if advance else 0
                memory_buffers[receiver] = buffer
                runtime[TOPSPIN_DUMMY_COUNTS[receiver]] = buffer_dummies[receiver].get(buffer, default_dummies[receiver])
                if track_scans and receiver == 1:
                    runtime["nsdone"] = buffer_scans.get(buffer, -default_dummies[receiver])
        if (group := record.get("topspin_mc_fid_write")) is not None:
            mc_fid_positions[group] += 1
            iteration = None
        if phase_change := record.get("topspin_mc_phase_change"):
            phase, step = phase_change
            for phase_program in active_phase_programs:
                phase_program.shift(phase, step or 0, replace=step is None)
            iteration = None
        if commands := phase_commands.get(index):
            for operation, register, multiplier, delta_sign, expression in commands:
                phase = f"ph{register}"
                operation = operation.casefold()
                if operation == "r" or delta_sign:
                    degrees = numeric_value(expression, parameters, aliases, values) if delta_sign else 0
                    step = None if degrees is None else float(degrees if delta_sign != "-" else -degrees)
                    for phase_program in active_phase_programs:
                        phase_program.shift(phase, step, replace=True, clear_calculated=step is not None)
                else:
                    step = phase_increments.get(phase, 90) * int(multiplier or 1)
                    for phase_program in active_phase_programs:
                        phase_program.shift(phase, step if operation == "i" else -step)
            iteration = None
        if rotor_delay := rotor_stores.get(index):
            runtime[rotor_delay] = rotor_period
            publish_timing((rotor_delay,))
            iteration = None
        for phase, operation in phase_pointer_instructions.get(index, ()):
            for phase_program in active_phase_programs:
                phase_program.move(phase, operation, record.get("phase_reset_offset", 0))
        for name, operation in register_updates.get(index, ()):
            if operation == "r":
                initial = integer_value(name, parameters, {}, {})
                if initial is None:
                    raise ValueError(f"Unresolved initial counter {name} at {record['source']}:{record['line']}")
                runtime[name] = initial
                iteration = None
            else:
                change = 1 if operation == "i" else -1
                runtime[name] = value(name, record) + change
                if iteration:
                    iteration.counters[name] = iteration.counters.get(name, 0) + change
        if updates := timing_updates.get(index):
            for name, increment, operation in updates:
                if operation == "r":
                    runtime[name] = numeric_value(name, parameters, {}, {})
                    iteration = None
                    continue
                before = numeric_value(name, parameters, aliases, runtime)
                delta = numeric_value(increment, parameters, aliases, runtime)
                if before is None or delta is None:
                    runtime[name] = None
                    iteration = None
                    continue
                change = delta if operation == "i" else -delta
                runtime[name] = before + change
                if iteration:
                    iteration.counters[name] = iteration.counters.get(name, 0) + change
                    iteration.count_dependencies.update(counter_references((increment,), aliases))
            publish_timing(name for name, _, _ in updates)
        for name, mode in pointer_changes.get(index, ()):
            if mode == "store":
                saved_positions[name] = list_positions[name]
            elif mode == "restore":
                set_list_position(name, saved_positions[name])
            elif mode == "res":
                set_list_position(name, 0)
            else:
                set_list_position(name, list_positions[name] + (1 if mode == "inc" else -1))
        index += 1
    if not observe and not expanded and record_sink is None:
        raise ValueError(f"No timed records reached in {MAX_INSTRUCTIONS:,} instructions")
    return expanded, index != len(records)


class ProgramExecutionView:
    """Keep schematic rendering available when a live program cannot be expanded."""

    def select_active_ppg_records(self, records, parameters, compiled_lines=()):
        self.unresolved_condition = None
        live = self.pulseProgramStructure.get("execute_counted_loops")
        if live:
            records = [record for record in records
                       if record["text"].partition(";")[0].strip() or MODULE_MARKER.match(record["text"].lstrip())]
        if live and parameters.get("ACQ_scan_type") in ("No_Experiment", 0):
            # An idle editor has an assembled scan but no active acquisition.
            parameters = {**parameters, "ACQ_scan_type": "Scan_Experiment"}
        collapsed = live and not getattr(self, "expand_ppg_loops", True)
        relation_lists = {*self.pulseProgramStructure.get("loop_counter_lists", ()),
                          *self.pulseProgramStructure.get("timed_relation_lists", ()),
                          *(name for name, _ in self.pulseProgramStructure.get("rf_phase_lists", {}))}
        planned = fold_counter_blocks(records, parameters, relation_lists) if live else records
        selected = super().select_active_ppg_records(planned, parameters, compiled_lines)
        if not live:
            return selected
        selected = fold_linear_counter_loops(selected)
        setup_cycle = any(record.get("setup_cycle_end") for record in selected)
        setup_status = "Preview shows one setup cycle. The scanner repeats it until setup ends."
        if collapsed:
            trigger = next((match for record in selected
                            if (match := TRIGGER_JUMP.fullmatch(record["text"].partition(";")[0].strip()))), None)
            if self.unresolved_condition is not None:
                self.execution_status = f"Schematic preview. Unresolved condition {self.unresolved_condition}."
            elif trigger:
                self.execution_status = f"Schematic preview. {describe_trigger_branch(trigger)}."
            elif setup_cycle:
                self.execution_status = setup_status + " Time measurements cover displayed iterations."
            else:
                self.execution_status = "Time measurements cover displayed iterations. Right-click a loop label to expand it."
            return selected
        try:
            if self.unresolved_condition is not None:
                raise ValueError(f"Unresolved condition {self.unresolved_condition}")
            instruction_limit = getattr(self, "ppg_instruction_limit", MAX_INSTRUCTIONS)
            cycles = getattr(self, "ppg_setup_cycles", 1)
            extend_limit = getattr(self, "ppg_extend_instruction_limit", None)
            record_sink = getattr(self, "ppg_record_sink", None)
            expanded, truncated = execute_records(selected, self.pulseProgramStructure,
                                                  instruction_limit=instruction_limit, setup_cycles=cycles,
                                                  checkpoint=getattr(self, "ppg_execution_checkpoint", None),
                                                  extend_limit=extend_limit,
                                                  trigger_decision=getattr(self, "ppg_trigger_decision", None),
                                                  setup_boundaries=getattr(self, "ppg_setup_boundaries", False),
                                                  record_sink=record_sink)
            if truncated:
                self.execution_status = "Showing the start of the sequence. " + (
                    "Pulse-program execution reached its instruction limit." if extend_limit is not None
                    else f"Preview limit is {instruction_limit:,} instructions.")
            elif setup_cycle:
                self.execution_status = setup_status if cycles == 1 else f"Preview shows {cycles} setup cycles."
            elif expanded is not selected:
                self.execution_status = "Preview runs the counted loops with the current method values."
            else:
                self.execution_status = "Preview uses the current method values."
            return self.bind_executed_gradient_lists(expanded)
        except ValueError as error:
            if getattr(self, "ppg_record_sink", None) is not None:
                raise
            self.execution_status = f"Schematic preview. {error}."
            return (super().select_active_ppg_records(records, parameters, compiled_lines)
                    if planned is not records else selected)

    def bind_executed_gradient_lists(self, records, *, continuation=None):
        structure = self.pulseProgramStructure
        lists = set(structure.get("gradient_scalar_lists", ())) | set(structure.get("gradient_vector_lists", ()))
        lists.update(structure.get("shim_vector_widths", {}))
        if "grad_matrix" in structure["parameters"]:
            lists.add("grad_matrix")
        return with_gradient_list_indices(records, structure["parameters"], lists, continuation=continuation)

    def note_unresolved_ppg_condition(self, expression):
        self.unresolved_condition = expression
