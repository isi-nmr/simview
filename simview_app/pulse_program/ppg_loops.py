"""Resolve loop spans in a precompiled Bruker pulse program."""

from bisect import bisect_left
import math
import re

import numpy as np

from .ppg_expressions import integer_value
from .ppg_timed_lists import FREQUENCY_LIST_USE, NUMBER, advance_pointer

DURATION_MULTIPLIER = rf"(?:\s*\*\s*(?:{NUMBER}|[A-Za-z_]\w*))?"
DURATION_REGISTER = rf"[A-Za-z_]\w*(?:\[\d+\])?{DURATION_MULTIPLIER}"
CARRIER_DURATION = rf"(?:{DURATION_REGISTER}|{NUMBER}(?:ns?|us?|ms?|s)?)"
LEADING_DURATION = re.compile(rf"^(?:\w+\s*,\s*)?({CARRIER_DURATION})(?=\^|\s|$)", re.I)
GRADIENT_TIMING_OPTIONS = re.compile(r"\bgrad_(?:ramp|shape|off)\s*<([^>]+)>", re.I)
GRADIENT_QUALIFIERS = {"magnet_coord", "object_coord", "rps_coord", "xyzb0", "shims"}
SHIM_RAMP = re.compile(
    r"\b(shim_ramp|grad_ramp(?=\s*<[^>]*\bshims\b))(?:\s*<([^>]+)>)?\s*\{([^}]*)\}", re.I,
)
OPTIONAL_LABEL = r"(?:\w+\s*,\s*)?"
QUOTED_CONDITION = r'if\s+"([^"]+)"'
CONDITIONAL_JUMP = re.compile(OPTIONAL_LABEL + QUOTED_CONDITION + r"\s+goto\s+(?P<target>\w+)", re.I)
UNCONDITIONAL_JUMP = re.compile(OPTIONAL_LABEL + r"goto\s+(?P<target>\w+)", re.I)
PROGRAM_EXIT = re.compile(OPTIONAL_LABEL + r"exit", re.I)
COUNTED = re.compile(rf"{OPTIONAL_LABEL}(?:({CARRIER_DURATION})\s+)?\blo\s+to\s+(\w+)\s+times\s+(.+)", re.I)
ALIAS = re.compile(r"define\s+loopcounter\s+(\w+)\s*=\s*\{\s*\$?([^}]+)\}", re.I)
ASSIGNMENT = re.compile(r'"\s*(\w+|\$[db][0-9])\s*([+*/-]?)=\s*(.+)"')
COUNTER_INSTRUCTION = re.compile(r"\b([idr])u([0-9]|[12][0-9]|3[01])\b", re.I)
TIMING_INSTRUCTION = re.compile(r"(?:^|\s)([idr])(d|pu)([0-9]|[1-5][0-9]|6[0-3])(?=\s|$)", re.I)
TIMING_ACTIONS = re.compile(rf"(?!(?:define|goto|if|lo|subr)\b){CARRIER_DURATION}\s+(.+)", re.I)
TIMING_DECLARATION = re.compile(r"define\s+(?:delay|pulse)\s+(\w+)\b", re.I)
TIMING_REGISTER = re.compile(r"[dp]\d+", re.I)
IDENTIFIER = re.compile(r"\$[db][0-9]\b|(?<![.$])\b[A-Za-z_]\w*\b")
INDEX_ASSIGNMENT = re.compile(
    r'"\s*(\w+)\.idx\s*=\s*(?:(\w+)\.idx\s*([+-])\s*)?([+-]?\d+|\w+(?:\[\d+\])?)\s*"',
    re.I,
)
COUNTER_INDEX_ASSIGNMENT = re.compile(r'"\s*(\w+)\.idx\s*=\s*(.+)"', re.I)


def counter_instructions(code):
    if '"' not in code:
        for operation, index in COUNTER_INSTRUCTION.findall(code):
            yield f"l{index}", operation.casefold()


def timing_instructions(code):
    # These commands follow a delay and take effect after that delay.
    body = re.sub(r"^\w+\s*,\s*", "", code)
    if '"' not in body and (actions := TIMING_ACTIONS.fullmatch(body)):
        for operation, register, index in TIMING_INSTRUCTION.findall(actions[1]):
            if register.casefold() == "d":
                yield f"d{index}", f"in{index}", operation.casefold()
            else:
                yield f"p{index}", f"inp{index}", operation.casefold()


def timing_targets(codes):
    declared = {match[1].casefold() for code in codes if (match := TIMING_DECLARATION.match(code.strip()))}
    referenced = {duration_base(match[1]).casefold() for code in codes
                  if '"' not in code and (match := LEADING_DURATION.match(code.strip()))
                  and not match.string[match.end():].lstrip().startswith("=")}
    referenced.update(duration_base(token).casefold() for code in codes
                      if '"' not in code and (match := GRADIENT_TIMING_OPTIONS.search(code))
                      and (token := gradient_duration_option(match[1].split(","))))
    assigned = {match[1] for code in codes if (match := ASSIGNMENT.fullmatch(code.strip()))
                and (match[1].casefold() in declared or match[1].casefold() in referenced
                     or TIMING_REGISTER.fullmatch(match[1]))}
    return assigned | {name for code in codes for name, _, _ in timing_instructions(code)}


def duration_base(token):
    return token.partition("*")[0].partition("[")[0].strip()


def gradient_duration_option(options):
    return next((token for option in options if (token := option.strip()) and token.casefold() not in GRADIENT_QUALIFIERS),
                None)


def has_pulse_list_index_assignments(codes, structure):
    lists = structure.get("compiled_pulse_lists", {})
    return bool(lists) and any((match := COUNTER_INDEX_ASSIGNMENT.fullmatch(code.strip()))
                               and lists.get(match[1].casefold()) for code in codes)


def counter_references(expressions, aliases):
    """Find the named counters read by expressions and their aliases."""
    names = set()
    pending = list(expressions)
    while pending:
        for name in IDENTIFIER.findall(pending.pop()):
            if name in names:
                continue
            names.add(name)
            if name in aliases:
                pending.append(aliases[name])
    return names


def scheduled_loop_cuts(scheduled):
    """Locate gaps where collapsed loop iterations are absent from the timeline."""
    timeline = sorted(scheduled, key=lambda row: row[0]["record_index"])
    indices = [event["record_index"] for event, _, _ in timeline]
    cuts = set()
    for event, _, _ in timeline:
        if event["kind"] != "loop" or event.get("expanded") or (count := event.get("count")) == 1:
            continue
        iteration = event.get("iteration")
        if iteration is None or count is None or iteration + 1 < count:
            cuts.add(bisect_left(indices, event["record_index"]))
        if iteration != 0 and event.get("start_record_index") is not None:
            cuts.add(bisect_left(indices, event["start_record_index"]))
    return timeline, sorted(cuts)


def resolve_loop_count(token: str, structure: dict, aliases: dict[str, str]) -> int | str:
    parameters = structure.get("parameters", {})
    for name in (token, aliases.get(token, token)):
        value = structure.get("loop_values", {}).get(name, parameters.get(name, name))
        if indexed := re.fullmatch(r"(\w+)\[(\d+)\]", name):
            values = parameters.get(indexed[1])
            index = int(indexed[2])
            if isinstance(values, list) and index < len(values):
                value = values[index]
        if isinstance(value, int) or isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value):
            return int(value)
    value = integer_value(token, parameters, aliases, structure.get("loop_values", {}))
    return aliases.get(token, token) if value is None else value


def _frequency_strides(loops, operations):
    """Net pointer increments across each loop, excluding lists that reset inside it."""
    strides = {}
    for end, loop in loops.items():
        start = loop.get("start_record_index")
        count = loop["count"]
        if start is None or not isinstance(count, int) or count < 2:
            continue
        advances = {}
        resets = set()
        for index in range(start, end):
            for name, operation, amount in operations[index]:
                if operation in {"inc", "dec"}:
                    advances[name] = advances.get(name, 0) + amount
                elif operation in {"res", "restore", "set"}:
                    resets.add(name)
            for name, stride in strides.get(index, {}).items():
                advances[name] = advances.get(name, 0) + stride * (loops[index]["count"] - 1)
        strides[end] = {name: stride for name, stride in advances.items() if name not in resets}
    return strides


def _frequency_selection(values, name, explicit, record, index, cursor, strides, loops):
    if explicit:
        return values[[int(explicit) % len(values)]]
    if (positions := record.get("loop_list_indices")) is not None:
        return values[[positions.get(name, 0) % len(values)]]
    # Collapsed loops display the range traversed by their innermost list.
    enclosing = (end for end, advances in strides.items()
                 if name in advances and loops[end]["start_record_index"] <= index < end)
    end = min(enclosing, key=lambda stop: stop - loops[stop]["start_record_index"], default=None)
    if end is None:
        return values[[cursor % len(values)]]
    stride = strides[end][name]
    count = min(loops[end]["count"], len(values) // math.gcd(stride, len(values)))
    return values[(cursor + stride * np.arange(count)) % len(values)]


def ppg_frequency_offsets(
    records: list[dict], loops: dict[int, dict], lists: dict[str, np.ndarray],
    structure: dict, aliases: dict[str, str],
) -> dict[int, list[tuple[str, str, str, float, float]]]:
    """Find programmed Tx/Rx list offsets at their use sites and in counted loops."""
    program_lists = structure.get("frequency_program_lists", {})
    if program_lists:
        lists = {**lists, **{name: np.asarray(table.values) for name, table in program_lists.items()}}
    offsets = {index: list(changes) for index, record in enumerate(records)
               if (changes := record.get("runtime_frequency_offsets"))}
    if not lists:
        return offsets

    codes = [str(record["text"]).partition(";")[0] for record in records]
    operations = []
    for code in codes:
        changes = [
            (name.casefold(), operation.casefold() or "inc", 1 if operation.casefold() in {"", "inc"} else -1)
            for name, operation in re.findall(r"\b(\w+)(?:\.(inc|dec|res|store|restore)\b|\s*\^)", code, re.IGNORECASE)
            if name.casefold() in lists
        ]
        operations.append(changes)
        assignment = INDEX_ASSIGNMENT.fullmatch(code.strip())
        if not assignment:
            continue
        destination, source, sign, operand = assignment.groups()
        name = destination.casefold()
        if name not in lists or (source is not None and source.casefold() != name):
            continue
        value = resolve_loop_count(operand, structure, aliases)
        if not isinstance(value, int):
            continue
        if source is None:
            changes.append((name, "set", value))
        else:
            changes.append((name, "inc", -value if sign == "-" else value))
    strides = _frequency_strides(loops, operations)
    cursors = dict.fromkeys(lists, 0)
    saved = cursors.copy()
    for index, code in enumerate(codes):
        for symbol, explicit, receive, channel in FREQUENCY_LIST_USE.findall(code):
            name = symbol.casefold()
            if name not in lists:
                continue
            values = lists[name]
            selected = _frequency_selection(values, name, explicit, records[index], index, cursors[name], strides, loops)
            lower, upper = float(np.min(selected)), float(np.max(selected))
            if table := program_lists.get(name):
                parameters = structure["parameters"]
                lower, upper = (table.offset_hz(value, channel, parameters) for value in (lower, upper))
            if lower is not None and upper is not None:
                offsets.setdefault(index, []).append(("Rx" if receive else "Tx", f"f{channel}", symbol, lower, upper))
        for name, operation, amount in operations[index]:
            advance_pointer(cursors, saved, name, operation, amount=amount)
        for name, stride in strides.get(index, {}).items():
            cursors[name] += stride * (loops[index]["count"] - 1)
    return offsets


def collect_ppg_loops(records: list[dict], structure: dict, aliases: dict[str, str]) -> dict[int, dict]:
    codes = [str(record["text"]).partition(";")[0].strip() for record in records]
    assigned = ({match[1] for code in codes if (match := ASSIGNMENT.fullmatch(code))}
                if structure.get("execute_counted_loops") else set())
    if structure.get("execute_counted_loops"):
        assigned.update(name for code in codes for name, _ in counter_instructions(code))
        assigned.update(name for name, entries in structure.get("loop_counter_lists", {}).items() if len(entries) > 1)
    labels: dict[str, list[int]] = {}
    for index, code in enumerate(codes):
        label = re.match(r"(\w+)\s*,", code)
        if label:
            labels.setdefault(label[1], []).append(index)

    loops = {}
    braces: list[tuple[int, int | None]] = []
    previous: int | None = None
    for index, code in enumerate(codes):
        if not code:
            continue
        if code == "{":
            braces.append((index, previous))
        elif code == "}" and braces:
            opening, opener_index = braces.pop()
            opener = codes[opener_index] if opener_index is not None else ""
            block_loop = re.fullmatch(r"loop\s+(\w+)", opener, re.IGNORECASE)
            if block_loop:
                token = block_loop[1]
                loops[index] = {
                    "target": token, "count_token": token, "count": resolve_loop_count(token, structure, aliases),
                    "start_record_index": opening + 1, "source_record_index": opener_index,
                    "runtime_count": bool(assigned and counter_references((token,), aliases) & assigned),
                }
        else:
            counted = COUNTED.search(code)
            jump = re.search(r'\bgoto\s+(\w+)\s*$', code, re.IGNORECASE)
            if counted or jump:
                target = counted[2] if counted else jump[1]
                start = next((i for i in reversed(labels.get(target, [])) if i < index), None)
                if counted:
                    token = counted[3]
                    count = resolve_loop_count(token, structure, aliases)
                elif start is not None:
                    conditions = [codes[opener] for _, opener in braces if opener is not None]
                    token, count = resolve_backward_jump_count(
                        codes, labels, start, index, conditions, structure, aliases,
                    )
                else:
                    previous = index
                    continue
                loops[index] = {
                    "target": target, "count_token": token, "count": count,
                    "start_record_index": start, "source_record_index": index,
                    "runtime_count": bool(counted and assigned and counter_references((token,), aliases) & assigned),
                }
        previous = index
    return loops


def resolve_backward_jump_count(
    codes: list[str], labels: dict[str, list[int]], start: int, end: int,
    conditions: list[str], structure: dict, aliases: dict[str, str],
) -> tuple[str, int | str | None]:
    """Resolve the common countdown loop with a forward exit and backward jump."""
    direct_condition = CONDITIONAL_JUMP.fullmatch(codes[end])
    if direct_condition:
        countdown = re.fullmatch(r"(\w+)\s*>\s*=\s*0", direct_condition[1])
        if countdown:
            counter = countdown[1]
            update = next((code for code in reversed(codes[start:end]) if code), "")
            if re.fullmatch(rf'"{counter}\s*=\s*{counter}\s*-\s*1"', update):
                return counter, resolve_loop_count(counter, structure, aliases)
        return direct_condition[1], None
    for opener in reversed(conditions):
        condition = re.fullmatch(r'if\s+"([^"]+)"', opener, re.IGNORECASE)
        if condition:
            countdown = re.fullmatch(r"(\w+)\s*>=\s*0", condition[1])
            if countdown:
                counter = countdown[1]
                decrement = re.compile(rf'"{counter}\s*=\s*{counter}\s*-\s*1"')
                preceding = next((i for i in range(end - 1, start, -1) if codes[i] == opener), None)
                if preceding is not None:
                    update = next((code for code in reversed(codes[start:preceding]) if code), "")
                    if decrement.fullmatch(update):
                        return counter, resolve_loop_count(counter, structure, aliases)
            return condition[1], None

    for index in range(start + 1, end):
        exit_jump = CONDITIONAL_JUMP.fullmatch(codes[index])
        if not exit_jump or not any(position > end for position in labels.get(exit_jump["target"], [])):
            continue
        if not (test := re.fullmatch(r"(\w+)\s*<\s*(\d+)", exit_jump[1])):
            continue
        counter, limit = test[1], int(test[2])
        update = re.compile(rf'"{counter}\s*=\s*{counter}\s*-\s*1"')
        if sum(bool(update.fullmatch(code)) for code in codes[index + 1:end]) != 1:
            continue
        initializer = re.compile(rf'"{counter}\s*=\s*(\w+)"')
        for code in reversed(codes[:start]):
            match = initializer.fullmatch(code)
            if match:
                initial_count = resolve_loop_count(match[1], structure, aliases)
                if isinstance(initial_count, int):
                    return match[1], max(1, initial_count - limit + 2)
                return match[1], initial_count
    return "runtime", None
