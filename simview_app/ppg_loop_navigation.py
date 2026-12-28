"""Display selected loop iterations and resolve their programmed list pointers."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import re

from .pulse_program.ppg_decoupling import rf_control_actions
from .pulse_program.ppg_execution import MAX_INSTRUCTIONS, execute_records, has_early_exit, unit_counter_guard, use_compiled_epi_train
from .pulse_program.ppg_gradients import has_gradient_register_assignments
from .pulse_program.ppg_loops import (
    ALIAS, ASSIGNMENT, CONDITIONAL_JUMP, COUNTED, INDEX_ASSIGNMENT, UNCONDITIONAL_JUMP, has_pulse_list_index_assignments,
    resolve_loop_count, timing_targets,
)
from .pulse_program.ppg_phases import phase_pointer_changes
from .pulse_program.ppg_rf import POWER_VALUE_REGISTER, rf_inline_power_commands, rf_power_commands
from .pulse_program.ppg_signals import ROTOR_OPERATION

MAX_CONDITIONAL_STEPS = 250_000
NONDISPLAYED_RECORD = re.compile(r'^(?:[{}]$|(?:define|if|else|exit)\b|[";]|\w+\s*(?:=|,$))', re.I)


def display_costs(codes):
    return [int(bool(code := text.strip()) and not NONDISPLAYED_RECORD.match(code)) for text in codes]


@dataclass
class Loop:
    end: int
    count: int
    iteration: int
    key: tuple | None = None
    body: list = field(default_factory=list)
    step: dict = field(default_factory=dict)
    completed: dict = field(default_factory=dict)


def compose(first, second):
    """Apply pointer updates in order. Each update reads a slot and adds an offset."""
    updates = first.copy()
    for slot, (source, offset) in second.items():
        original, earlier_offset = first.get(source, (source, 0))
        updates[slot] = original, earlier_offset + offset
    return updates


def repeat(updates, count):
    result = {}
    while count:
        if count % 2:
            result = compose(result, updates)
        count //= 2
        if count:
            updates = compose(updates, updates)
    return result


def pointer_updates(code, names, registers, structure, aliases):
    updates = {}
    for name, operation in phase_pointer_changes(code, registers):
        if name not in names:
            continue
        slot = (name, "current")
        saved = (name, "saved")
        if operation in ("inc", "dec"):
            change = {slot: (slot, 1 if operation == "inc" else -1)}
        elif operation == "res":
            change = {slot: (None, 0)}
        elif operation == "store":
            change = {saved: (slot, 0)}
        else:
            change = {slot: (saved, 0)}
        updates = compose(updates, change)
    if match := INDEX_ASSIGNMENT.fullmatch(code.strip()):
        destination, source, sign, token = match.groups()
        name = destination.casefold()
        value = resolve_loop_count(token, structure, aliases)
        if name in names and (source is None or source.casefold() in names) and isinstance(value, int):
            slot = (name, "current")
            origin = (source.casefold(), "current") if source is not None else None
            updates = compose(updates, {slot: (origin, -value if sign == "-" else value)})
    return updates


def rf_shape_list_positions(records, structure, aliases):
    """Yield the RF list state before each displayed instruction."""
    names = structure.get("rf_shape_schedules", {}).keys() | structure.get("power_program_lists", {}).keys()
    if not names or (records and "loop_list_indices" in records[0]):
        yield from (record.get("loop_list_indices", {}) for record in records)
        return
    state, positions = {}, {}
    for record in records:
        yield positions
        updates = pointer_updates(record["text"].partition(";")[0], names, (), structure, aliases)
        if updates:
            state.update({slot: state.get(source, 0) + offset for slot, (source, offset) in updates.items()})
            positions = {name: state.get((name, "current"), 0) for name in names}


def rendered_list_names(structure):
    phases = {name for name, _ in structure.get("rf_phase_lists", {})}
    gradients = set(structure.get("gradient_scalar_lists", ())) | set(structure.get("gradient_vector_lists", ()))
    names = (phases | set(structure.get("frequency_lists_hz", {})) | set(structure.get("compiled_delay_lists", {}))
             | set(structure.get("compiled_pulse_lists", {}))
             | set(structure.get("power_program_lists", {}))
             | set(structure.get("receiver_gain_lists", {}))
             | set(structure.get("frequency_program_lists", {}))
             | {name.casefold() for name in structure.get("shim_vector_widths", {})}
             | set(structure.get("rf_shape_schedules", {})) | {name.casefold() for name in gradients})
    if "grad_matrix" in structure["parameters"]:
        names.add("grad_matrix")
    return names, phases, gradients


def bind_executed_pointer_positions(records, structure, aliases, *, continuation=None):
    """Resolve list positions on an already executed pulse-program trace."""
    if not records or "loop_list_indices" in records[0]:
        return records
    uses_lists = structure.get("receiver_gain_lists") or (structure.get("execute_counted_loops") and (
        structure.get("compiled_delay_lists") or structure.get("compiled_pulse_lists") or structure.get("frequency_program_lists")))
    if continuation is None and not uses_lists and not any("runtime_pointer_reset" in row for row in records):
        return records
    names, phases, gradients = rendered_list_names(structure)
    registers = [name for name in phases if re.fullmatch(r"ph\d+", name)]
    if continuation is None:
        continuation = {}
    state = continuation.setdefault("registers", {})
    positions = continuation.setdefault("positions", dict.fromkeys(names, 0))
    result = []
    for record in records:
        result.append({**record, "loop_list_indices": positions,
                       "gradient_list_indices": {**record.get("gradient_list_indices", {}),
                                                 **{name: positions[name.casefold()] for name in gradients},
                                                 **record.get("runtime_gradient_indices", {})}})
        updates = pointer_updates(record["text"].partition(";")[0], names, registers, structure, aliases)
        if "phase_reset_offset" in record:
            updates.update({(name, "current"): (None, record["phase_reset_offset"]) for name in registers})
        updates.update({(name, "current"): (None, position)
                        for name, position in record.get("runtime_pointer_reset", {}).items()})
        if updates:
            state.update({slot: state.get(source, 0) + offset for slot, (source, offset) in updates.items()})
            positions = {name: state.get((name, "current"), 0) for name in names}
    continuation["positions"] = positions
    return result


def navigable_loops(records, loops, structure, *, runtime_counts):
    starts = defaultdict(list)
    occurrences = Counter()
    for end, loop in sorted(loops.items(), reverse=True):
        start, count = loop["start_record_index"], loop["count"]
        runtime = runtime_counts and loop["runtime_count"]
        if start is None or (not runtime and (not isinstance(count, int) or count < 1)):
            continue
        # A conditional backward jump need not run the same body each time.
        if (loop["source_record_index"] == end and not loop.get("dummy_countdown")
                and not re.search(r"\blo\s+to\b", records[end]["text"], re.I)):
            continue
        opener = records[loop["source_record_index"]]
        identity = (structure.get("source"), opener.get("source_path", opener.get("source")), opener["line"],
                    loop["target"], loop["count_token"])
        key = (*identity, occurrences[identity])
        occurrences[identity] += 1
        starts[start].append((end, loop, key))
    return starts


def dummy_countdown_loops(codes, loops, structure, aliases):
    """Recognize leading PV dummy passes that re-enter a counted scan loop."""
    parameters = {match[1]: match[2].strip() for code in codes
                  if (match := ALIAS.fullmatch(code.strip())) and match[2].strip() in {"PVM_DummyScans", "NDummyScans"}}
    counted_starts = {loop["start_record_index"]: end for end, loop in loops.items()
                      if COUNTED.fullmatch(codes[end].strip())}
    result = {}
    for end, loop in loops.items():
        start = loop["start_record_index"]
        if start is None or counted_starts.get(start, -1) <= end:
            continue
        if not (branch := CONDITIONAL_JUMP.fullmatch(codes[end].strip())):
            continue
        update = next((code.strip() for code in reversed(codes[start:end]) if code.strip()), "")
        guard = unit_counter_guard(branch[1], update)
        if not guard or guard[1:] != (">=", "0", -1) or guard[0] not in parameters:
            continue
        count = resolve_loop_count(parameters[guard[0]], structure, aliases)
        if isinstance(count, int) and count > 0:
            result[end] = {**loop, "count": count, "dummy_countdown": True}
    return result


def select_loop_records(records, loops, structure, aliases, selections, expanded_loops, *, follow_jumps=True):
    codes = [record["text"].partition(";")[0] for record in records]
    dummy_loops = dummy_countdown_loops(codes, loops, structure, aliases) if follow_jumps else {}
    starts = navigable_loops(records, {**loops, **dummy_loops}, structure, runtime_counts=follow_jumps)
    parallel_epi_loops = {
        key for entries in starts.values() for end, loop, key in entries
        if end != loop["source_record_index"]
        and records[loop["source_record_index"]]["source"].casefold() == "epi.mod"
    } if follow_jumps and not use_compiled_epi_train(structure) else set()
    program_flow = follow_jumps and (
        any(CONDITIONAL_JUMP.fullmatch(code.strip()) or UNCONDITIONAL_JUMP.fullmatch(code.strip()) for code in codes)
        or has_early_exit(codes)
    )
    dynamic_timing = follow_jumps and (bool(timing_targets(codes)) or has_pulse_list_index_assignments(codes, structure))
    unsupported_relation = follow_jumps and any(record.get("unsupported_relation") for record in records)
    topspin_acquisition = follow_jumps and any(
        record.get("topspin_acquisition") or record.get("unsupported_topspin_mc")
        for record in records
    )
    independent_channels = follow_jumps and any(code.strip().casefold().startswith("exec_on_chan") for code in codes)
    rotor_storage = follow_jumps and any((action := ROTOR_OPERATION.search(code)) and action[2] for code in codes)
    scan_tags = follow_jumps and any(record.get("scan_tag_job") for record in records)
    rf_controls = (follow_jumps and bool(structure.get("cpd_program_sources"))
                   and any(rf_control_actions(code.strip()) for code in codes))
    power_lists = structure.get("power_program_lists", {})
    rf_power = follow_jumps and (bool(power_lists) or any(
        rf_power_commands(code, ()) or rf_inline_power_commands(code)
        or ((assignment := ASSIGNMENT.fullmatch(code.strip())) and POWER_VALUE_REGISTER.fullmatch(assignment[1]))
        for code in codes))
    zero_count = follow_jumps and any(loop["count"] == 0 and COUNTED.fullmatch(codes[end].strip())
                                      for end, loop in loops.items())
    executed = (program_flow or dynamic_timing or zero_count or unsupported_relation or topspin_acquisition
                or independent_channels or rotor_storage or scan_tags
                or rf_controls or rf_power or parallel_epi_loops
                or (follow_jumps and has_gradient_register_assignments(codes)))
    if not (starts or executed):
        return records, loops, (), False
    costs = display_costs(codes)
    # Bound bookkeeping records separately from instructions eligible for display.
    record_limit = 4 * MAX_INSTRUCTIONS

    names, phases, gradient_names = rendered_list_names(structure)
    registers = tuple(name for name in phases if re.fullmatch(r"ph\d+", name))
    # Acquisition phase tables can be used as gradient lists without a PPG declaration.
    pointer_names = {name for code in codes for name, _ in phase_pointer_changes(code, ())}
    gradient_names.update(name for name, values in structure["parameters"].items()
                          if isinstance(values, list) and name.casefold() in pointer_names)
    names.update(name.casefold() for name in gradient_names)
    changes = [pointer_updates(code, names, registers, structure, aliases) for code in codes]
    for record, updates in zip(records, changes):
        if "phase_reset_offset" in record:
            updates.update({(name, "current"): (None, record["phase_reset_offset"]) for name in registers})

    def summarize(node):
        for item in node.body:
            if isinstance(item, Loop):
                summarize(item)
                update = item.completed
            else:
                update = changes[item]
            node.step = compose(node.step, update)
        node.completed = repeat(node.step, node.count)

    def apply(state, updates):
        return {**state, **{slot: state.get(source, 0) + offset for slot, (source, offset) in updates.items()}}

    expanded = dict.fromkeys(expanded_loops)
    rejected = []

    result = []
    displayed_loops = {}
    locations = {}

    def append_record(index, state, *, text=None, timing=None):
        positions = {name: state.get((name, "current"), 0) for name in names}
        result.append({**records[index], "original_record_index": index, "loop_list_indices": positions,
                       "gradient_list_indices": {name: positions[name.casefold()] for name in gradient_names},
                       "saved_phase_indices": {name: state.get((name, "saved"), 0) for name in phases}})
        if text is not None:
            result[-1]["text"] = text
        if timing:
            result[-1]["runtime_timing"] = timing

    dynamic_counts = structure.get("variable_loop_counts") or any(loop["runtime_count"] for loop in loops.values())
    if follow_jumps and (dynamic_counts or executed):
        while True:
            truncated = select_executed_loop_records(records, structure, starts, selections, expanded, changes,
                append_record, result, displayed_loops, costs, record_limit, parallel_epi_loops)
            if not truncated or not expanded:
                return result, displayed_loops, rejected, truncated
            key, _ = expanded.popitem()
            rejected.append(key)
            result.clear()
            displayed_loops.clear()

    root = Loop(len(records), 1, 0)
    active = [root]
    for index in range(len(records)):
        while active[-1].end < index:
            active.pop()
        for end, loop, key in starts[index]:
            if end > active[-1].end:
                # Overlapping control flow has no single nested iteration to display.
                continue
            count = loop["count"]
            iteration = min(selections.get(key, 0), count - 1)
            node = Loop(end, count, iteration, key)
            active[-1].body.append(node)
            active.append(node)
            if count > 1:
                loop.update(selection_key=key, iteration=iteration)
        active[-1].body.append(index)

    def displayed_size(node):
        instructions = materialized = 0
        for item in node.body:
            cost, size = displayed_size(item) if isinstance(item, Loop) else (costs[item], 1)
            instructions += cost
            materialized += size
        copies = node.count if node.key in expanded else 1
        return instructions * copies, materialized * copies

    while expanded:
        instructions, materialized = displayed_size(root)
        if instructions <= MAX_INSTRUCTIONS and materialized <= record_limit:
            break
        key, _ = expanded.popitem()
        rejected.append(key)

    def record_loop(index, start=None, *, unfolded=False):
        loop = loops[index]
        displayed_loops[locations[index]] = {
            **loop, "source_record_index": locations[loop["source_record_index"]],
            "start_record_index": start if start is not None else locations.get(loop["start_record_index"]),
            "unfolded": unfolded,
        }

    def display(node, entry):
        unfolded = node.key in expanded
        state = entry if unfolded else apply(entry, repeat(node.step, node.iteration))
        start = len(result)
        copies = node.count if unfolded else 1
        for iteration in range(copies):
            for item in node.body:
                if isinstance(item, Loop):
                    display(item, state)
                    state = apply(state, item.completed)
                    continue
                if item == node.end and iteration + 1 < copies:
                    match = COUNTED.fullmatch(codes[item].strip())
                    if match and match[1]:
                        append_record(item, state, text=match[1])
                else:
                    locations[item] = len(result)
                    append_record(item, state)
                    if item in loops:
                        record_loop(item, start if item == node.end else None, unfolded=unfolded and item == node.end)
                state = apply(state, changes[item])

    summarize(root)
    display(root, {})
    return result, displayed_loops, rejected, False


def select_executed_loop_records(records, structure, starts, selections, expanded, changes, append_record,
                                 output, displayed_loops, costs, record_limit, parallel_epi_loops):
    # A conditional can skip timed records and list operations, so observe the
    # actual execution path while retaining only the requested iterations.
    enclosing = [[] for _ in records]
    by_end = {}
    expanded_keys = set(expanded) | parallel_epi_loops
    for start, loops in starts.items():
        for end, loop, key in loops:
            by_end[end] = loop, key
            entry = end, selections.get(key, 0), key in expanded_keys
            for index in range(start, end + 1):
                enclosing[index].append(entry)

    state = {}
    openings = {}
    structured_openers = {}
    dummy_by_start = {}
    for end, (loop, _) in by_end.items():
        opener = loop["source_record_index"]
        if loop.get("dummy_countdown"):
            dummy_by_start[loop["start_record_index"]] = end
        if opener != end:
            structured_openers[opener] = end
    dummy_at_record = {}
    for start, end in dummy_by_start.items():
        dummy_at_record.update(dict.fromkeys(range(start, end + 1), end))
    last_end = max(by_end, default=-1)
    terminal_end = None
    if last_end >= 0:
        for record in records[last_end + 1:]:
            code = record["text"].partition(";")[0].strip()
            if code.casefold() == "exit":
                terminal_end = last_end
                break
            if code and not re.fullmatch(r"subr\s+\w+", code, re.I):
                break
        else:
            terminal_end = last_end
    finished_preview = False
    displayed_openers = set()
    displayed_instructions = 0

    def skip_limit(end, iteration, count):
        if end not in by_end:
            return 0
        _, key = by_end[end]
        if key in expanded_keys:
            return 0
        selected = min(selections.get(key, 0), count - 1)
        return selected - iteration - 1 if selected > iteration else count - iteration - 1

    def repeat_pointers(indices, count):
        update = {}
        for index in indices:
            update = compose(update, changes[index])
        state.update({slot: state.get(source, 0) + offset
                      for slot, (source, offset) in repeat(update, count).items()})

    def observe(index, counted_state, delay, timing, execution_state=None):
        nonlocal displayed_instructions, finished_preview
        visible = True
        active = []
        dummy_end = dummy_at_record.get(index)
        dummy_active = False
        if dummy_end is not None:
            iteration, count = counted_state(dummy_end)
            dummy_active = iteration < count
        for end, selected, unfolded in enclosing[index]:
            loop, _ = by_end[end]
            if loop.get("dummy_countdown") and not dummy_active:
                continue
            if (dummy_active and end > dummy_end
                    and dummy_by_start.get(loop["start_record_index"]) == dummy_end):
                # The dummy preamble is outside the acquired loop even
                # though the pulse program jumps to the same label.
                continue
            active.append(end)
            if not unfolded:
                iteration, count = counted_state(end)
                if count is not None and iteration != min(selected, count - 1):
                    visible = False
                    break
        if visible:
            cost = costs[index]
            if displayed_instructions + cost > MAX_INSTRUCTIONS or len(output) >= record_limit:
                return False
            previous_size = len(output)
            for end in active:
                openings.setdefault(end, len(output))
            if index in by_end:
                loop, key = by_end[index]
                iteration, count = counted_state(index)
                expanded_loop = key in expanded_keys
                if not expanded_loop or iteration + 1 == count:
                    position = len(output)
                    source_text = records[loop["source_record_index"]]["text"]
                    if index in displayed_openers:
                        # The compiled EPI block still contains its opening brace.
                        # Preserve the closing brace and keep the label for the loop marker.
                        append_record(index, state, timing=timing)
                        output[-1]["source_text"] = source_text
                        displayed_openers.remove(index)
                    else:
                        append_record(index, state, text=source_text, timing=timing)
                    if loop.get("dummy_countdown"):
                        output[-1]["loop_label"] = "Dummy scans"
                    displayed_loops[position] = {
                        **loop, "source_record_index": position, "start_record_index": openings.pop(index),
                        "count": count, "iteration": iteration, "unfolded": expanded_loop,
                    }
                    if count > 1 and key not in parallel_epi_loops:
                        displayed_loops[position]["selection_key"] = key
                elif delay:
                    append_record(index, state, text=delay, timing=timing)
            else:
                append_record(index, state, text=delay, timing=timing)
                if index in structured_openers:
                    displayed_openers.add(structured_openers[index])
            if len(output) > previous_size:
                if execution_state:
                    output[-1].update(execution_state)
                    output[-1]["gradient_list_indices"].update(execution_state.get("runtime_gradient_indices", {}))
                displayed_instructions += cost
            if index == terminal_end and index in by_end and by_end[index][1] not in expanded_keys:
                # The outer loop's selected body and brace are already on
                # screen, and there are no displayable records after it.
                finished_preview = True
                return False
        if changes[index]:
            state.update({slot: state.get(source, 0) + offset for slot, (source, offset) in changes[index].items()})
        if execution_state:
            state.update({(name, "current"): position
                          for name, position in execution_state.get("runtime_pointer_reset", {}).items()})
        return True

    _, truncated = execute_records(records, structure, observe=observe, skip_limit=skip_limit,
                                   repeat_pointers=repeat_pointers, instruction_limit=MAX_CONDITIONAL_STEPS,
                                   dummy_navigation={end: loop["count"] for end, (loop, _) in by_end.items()
                                                     if loop.get("dummy_countdown")})
    return truncated and not finished_preview
