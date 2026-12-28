"""Resolve loop spans in a precompiled Bruker pulse program."""

import ast
from bisect import bisect_left
from collections import ChainMap
from fractions import Fraction
from functools import lru_cache
import math
import operator
import re

import numpy as np

from .ppg_timed_lists import FREQUENCY_LIST_USE, NUMBER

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
TIMING_LITERAL = re.compile(r"(?<![\w.])((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(ns?|us?|ms?|s)\b", re.I)
TIMING_UNITS = {"n": "1e-9", "u": "1e-6", "m": "1e-3", "s": "1"}
RELATION_TEMPORARY = re.compile(r"\$([db][0-9])\b")
RELATION_TEMPORARY_PREFIX = "_ppg_temporary_"
IDENTIFIER = re.compile(r"\$[db][0-9]\b|(?<![.$])\b[A-Za-z_]\w*\b")
OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
COMPARISONS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
               ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
INDEX_ASSIGNMENT = re.compile(
    r'"\s*(\w+)\.idx\s*=\s*(?:(\w+)\.idx\s*([+-])\s*)?([+-]?\d+|\w+(?:\[\d+\])?)\s*"',
    re.I,
)
COUNTER_INDEX_ASSIGNMENT = re.compile(r'"\s*(\w+)\.idx\s*=\s*(.+)"', re.I)


def relation_trunc(value, base=None):
    if base is None:
        return int(value)
    return math.trunc(float(value / base)) * base


def relation_round(value, base):
    multiples = float(value / base)
    whole = math.trunc(multiples)
    if abs(multiples - whole) >= 0.5:
        whole += 1 if multiples > 0 else -1
    return whole * base


def kronecker_delta(left, right):
    if left.denominator != 1 or right.denominator != 1:
        raise ValueError("kronecker_delta requires integer arguments")
    return int(left == right)


NUMERIC_CONSTANTS = {
    "DEG": 180 / math.pi, "E": math.e, "LN10": math.log(10), "PI": math.pi, "RAD": math.pi / 180,
}
NUMERIC_FUNCTIONS = {
    "abs": (abs, (1,)), "trunc": (relation_trunc, (1, 2)),
    "max": (max, (2,)), "larger": (max, (2,)), "min": (min, (2,)), "round": (relation_round, (2,)),
    "tdmax": (lambda base, budget, increment: min(base, budget / increment), (3,)),
    "kronecker_delta": (kronecker_delta, (2,)), "pow": (math.pow, (2,)),
    **{name: (getattr(math, name), (1,))
       for name in ("acos", "asin", "atan", "cos", "exp", "log", "log10", "sin", "sqrt", "tan")},
}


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


@lru_cache(maxsize=1024)
def numeric_expression(expression):
    if "~" in expression:
        raise ValueError("Unsupported bitwise operator")
    expression = TIMING_LITERAL.sub(lambda match: f"({match[1]}*{TIMING_UNITS[match[2][0].casefold()]})", expression)
    # Python's unary ~ has the precedence of the PPG logical ! operator.
    expression = re.sub(r"!(?!=)", "~", expression)
    expression = re.sub(r"([<>])\s+=", r"\1=", expression)
    expression = RELATION_TEMPORARY.sub(lambda match: RELATION_TEMPORARY_PREFIX + match[1], expression)
    expression = expression.translate(str.maketrans("{}", "()")).replace("&&", " and ").replace("||", " or ")
    return ast.parse(expression.strip(), mode="eval").body


def numeric_value(expression, parameters, aliases, runtime):
    def indexed_value(entries, index):
        if not isinstance(entries, (list, tuple)) or index.denominator != 1 or not 0 <= index < len(entries):
            raise ValueError
        return entries[int(index)]

    def evaluate(node, active=()):
        if isinstance(node, ast.Name):
            name = node.id
            if name.startswith(RELATION_TEMPORARY_PREFIX):
                name = "$" + name[len(RELATION_TEMPORARY_PREFIX):]
            if name not in runtime and name in aliases and name not in active:
                return evaluate(numeric_expression(aliases[name]), (*active, name))
            value = values[name]
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            name = node.value.id
            entries = values.get(f"{name}.entries", values.get(name))
            value = indexed_value(entries, evaluate(node.slice, active))
        elif (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Subscript)
              and isinstance(node.value.value, ast.Name)):
            entries = values.get(f"{node.value.value.id}.{node.attr}")
            value = indexed_value(entries, evaluate(node.value.slice, active))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.attr in {"idx", "len", "max"}:
            value = values[f"{node.value.id}.{node.attr}"]
        elif isinstance(node, ast.Constant):
            value = node.value
        elif isinstance(node, ast.BinOp) and (apply := OPERATIONS.get(type(node.op))) is not None:
            return apply(evaluate(node.left, active), evaluate(node.right, active))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            left, right = evaluate(node.left, active), evaluate(node.right, active)
            return left - int(left / right) * right
        elif isinstance(node, ast.BoolOp):
            combine = all if isinstance(node.op, ast.And) else any
            return Fraction(combine(evaluate(operand, active) for operand in node.values))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            compare = COMPARISONS[type(node.ops[0])]
            return Fraction(compare(evaluate(node.left, active), evaluate(node.comparators[0], active)))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return Fraction(not evaluate(node.operand, active))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = evaluate(node.operand, active)
            return -operand if isinstance(node.op, ast.USub) else operand
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            function, arities = NUMERIC_FUNCTIONS[node.func.id]
            if len(node.args) not in arities:
                raise ValueError
            return Fraction(function(*(evaluate(argument, active) for argument in node.args)))
        else:
            raise ValueError
        if type(value) not in (int, float, Fraction):
            raise ValueError
        return Fraction(value)

    values = ChainMap(runtime, parameters, NUMERIC_CONSTANTS)
    try:
        return evaluate(numeric_expression(expression))
    except (KeyError, SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def integer_value(expression, parameters, aliases, runtime):
    value = numeric_value(expression, parameters, aliases, runtime)
    return int(value) if value is not None and value.denominator == 1 else None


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

    cursors = dict.fromkeys(lists, 0)
    saved = cursors.copy()
    for index, code in enumerate(codes):
        for symbol, explicit, receive, channel in FREQUENCY_LIST_USE.findall(code):
            name = symbol.casefold()
            if name not in lists:
                continue
            values = lists[name]
            if explicit:
                selected = values[[int(explicit) % len(values)]]
            elif (positions := records[index].get("loop_list_indices")) is not None:
                selected = values[[positions.get(name, 0) % len(values)]]
            else:
                enclosing = [
                    end for end, advances in strides.items()
                    if name in advances and loops[end]["start_record_index"] <= index < end
                ]
                if enclosing:
                    end = min(enclosing, key=lambda stop: stop - loops[stop]["start_record_index"])
                    stride = strides[end][name]
                    count = min(loops[end]["count"], len(values) // math.gcd(stride, len(values)))
                    indices = (cursors[name] + stride * np.arange(count)) % len(values)
                    selected = values[indices]
                else:
                    selected = values[[cursors[name] % len(values)]]
            lower, upper = float(np.min(selected)), float(np.max(selected))
            if table := program_lists.get(name):
                parameters = structure["parameters"]
                lower, upper = (table.offset_hz(value, channel, parameters) for value in (lower, upper))
            if lower is not None and upper is not None:
                offsets.setdefault(index, []).append(("Rx" if receive else "Tx", f"f{channel}", symbol, lower, upper))
        for name, operation, amount in operations[index]:
            if operation in {"inc", "dec"}:
                cursors[name] += amount
            elif operation == "res":
                cursors[name] = 0
            elif operation == "set":
                cursors[name] = amount
            elif operation == "store":
                saved[name] = cursors[name]
            else:
                cursors[name] = saved[name]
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
