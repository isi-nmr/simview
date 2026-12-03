"""Expand the counted parts of a live PPG before SimView schedules its events."""

import ast
from collections import ChainMap
from fractions import Fraction
import operator
import re

from .ppg_gradients import with_gradient_list_indices


COUNTED = re.compile(r"(?:\w+\s*,\s*)?(?:(\w+)\s+)?lo\s+to\s+(\w+)\s+times\s+(.+)", re.I)
ALIAS = re.compile(r"define\s+loopcounter\s+(\w+)\s*=\s*\{\s*\$?([^}]+)\}", re.I)
COUNTER_TEST = r'if\s+"(\w+)\s*([<>]\s*=?|==|!=)\s*([+-]?\w+)"'
COUNTER_JUMP = re.compile(COUNTER_TEST + r"\s+goto\s+(\w+)", re.I)
COUNTER_BLOCK = re.compile(COUNTER_TEST + r"\s*(\{)?", re.I)
ASSIGNMENT = re.compile(r'"\s*(\w+)\s*=\s*(.+)"')
BRANCH_BODY_END = re.compile(r'(?:[{}"]|\w+\s*,|(?:if|else|loop|lo|goto|exit|define)\b)', re.I)
OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
COMPARISONS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
               "==": operator.eq, "!=": operator.ne}
INVERSE_COMPARISON = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}
MAX_INSTRUCTIONS = 4000


def integer_value(expression, parameters, aliases, runtime):
    def evaluate(node, active=()):
        if isinstance(node, ast.Name):
            name = node.id
            if name not in runtime and name in aliases and name not in active:
                return evaluate(ast.parse(aliases[name], mode="eval").body, (*active, name))
            value = values[name]
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            entries = values[node.value.id]
            index = evaluate(node.slice, active)
            if not isinstance(entries, list) or index.denominator != 1 or not 0 <= index < len(entries):
                raise ValueError
            value = entries[int(index)]
        elif isinstance(node, ast.Constant):
            value = node.value
        elif isinstance(node, ast.BinOp) and (apply := OPERATIONS.get(type(node.op))) is not None:
            return apply(evaluate(node.left, active), evaluate(node.right, active))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = evaluate(node.operand, active)
            return -operand if isinstance(node.op, ast.USub) else operand
        else:
            raise ValueError
        if type(value) not in (int, float):
            raise ValueError
        return Fraction(value)

    values = ChainMap(runtime, parameters)
    try:
        value = evaluate(ast.parse(expression.strip(), mode="eval").body)
    except (KeyError, SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None
    return int(value) if value.denominator == 1 else None


def fold_counter_blocks(records):
    """Translate simple guarded blocks into conditional jumps."""
    codes = [record["text"].partition(";")[0].strip() for record in records]
    statements = [index for index, code in enumerate(codes) if code]
    changes = {}
    for position, index in enumerate(statements):
        guard = COUNTER_BLOCK.fullmatch(codes[index])
        if not guard:
            continue
        following = position + 1
        if guard[4] is None:
            if following >= len(statements) or codes[statements[following]] != "{":
                continue
            following += 1
        opening = index if guard[4] is not None else statements[following - 1]
        while following < len(statements) and not BRANCH_BODY_END.match(codes[statements[following]]):
            following += 1
        if following >= len(statements):
            continue
        end = statements[following]
        target = re.fullmatch(r"goto\s+(\w+)", codes[end], re.I)
        closing_position = following + bool(target)
        if closing_position >= len(statements):
            continue
        closing = statements[closing_position]
        if codes[closing] != "}" or (closing_position + 1 < len(statements)
                                    and re.match(r"else\b", codes[statements[closing_position + 1]], re.I)):
            continue
        name, comparison, value, _ = guard.groups()
        comparison = "".join(comparison.split())
        body = records[opening + 1:end]
        if target:
            branch = {**records[index], "text": f'if "{name} {comparison} {value}" goto {target[1]}',
                      "jump_prefix": body}
            changes[index] = closing, [branch]
        else:
            label = f"__mrlibs_after_guard_{index}"
            branch = {**records[index], "text": f'if "{name} {INVERSE_COMPARISON[comparison]} {value}" goto {label}'}
            changes[index] = closing, [branch, *body, {**records[closing], "text": f"{label},"}]
    if not changes:
        return records
    result = []
    index = 0
    while index < len(records):
        if index in changes:
            index, block = changes[index]
            result.extend(block)
        else:
            result.append(records[index])
        index += 1
    return result


def execute_records(records, structure):
    """Return the preview trace and whether it reached the instruction limit."""
    from simview_app.ppg_loops import collect_ppg_loops

    codes = [record["text"].partition(";")[0].strip() for record in records]
    aliases = {match[1]: match[2] for code in codes if (match := ALIAS.fullmatch(code))}
    parameters = structure["parameters"]
    loops = collect_ppg_loops(records, structure, aliases)
    first_labels = {}
    for index, code in enumerate(codes):
        if label := re.match(r"(\w+)\s*,", code):
            first_labels.setdefault(label[1], index)
    labels = {}
    branches = {}
    block_starts = {}
    jumps = {}
    structured = {loop["source_record_index"] for index, loop in loops.items()
                  if loop["source_record_index"] != index}

    for index, code in enumerate(codes):
        if label := re.match(r"(\w+)\s*,", code):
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
        elif match := COUNTER_JUMP.fullmatch(code):
            counter, comparison, value, target = match.groups()
            destination = labels.get(target, first_labels.get(target))
            if destination is None:
                raise ValueError(f"Unresolved jump target {target} at {records[index]['source']}:{records[index]['line']}")
            jumps[index] = counter, COMPARISONS["".join(comparison.split())], value, destination
        elif index in loops:
            loop = loops[index]
            start = loop["start_record_index"]
            opener = loop["source_record_index"]
            if opener != index:
                # The combined EPI renderer needs its original loop to build
                # simultaneous gradient and receiver timing for the train.
                if records[opener]["source"].casefold() == "epi.mod":
                    continue
                block_starts[opener] = start, index, loop["count_token"]
                branches[index] = start, None, None
                continue
            raise ValueError(f"Unresolved loop at {records[index]['source']}:{records[index]['line']}")
        elif (re.search(r"\b(?:goto|lo\s+to)\b", code, re.I) or re.match(r'if\s+"', code, re.I)
              or re.match(r"loop\b", code, re.I) and index not in structured):
            raise ValueError(f"Unsupported jump at {records[index]['source']}:{records[index]['line']}")

    if not branches and not jumps:
        return records, False
    tracked = set(aliases) | {name for left, _, right, _ in jumps.values() for name in (left, right)}
    assignments = {index: match.groups() for index, code in enumerate(codes)
                   if (match := ASSIGNMENT.fullmatch(code)) and
                   (match[1] in tracked or re.fullmatch(r"l\d+", match[1], re.I))}
    expanded = []
    remaining = {}
    runtime = {}

    def value(expression, record):
        number = integer_value(expression, parameters, aliases, runtime)
        if number is None:
            raise ValueError(f"Unresolved counter {expression} at {record['source']}:{record['line']}")
        return number

    index = 0
    for _ in range(MAX_INSTRUCTIONS):
        if index == len(records):
            return expanded, False
        record = records[index]
        if index in block_starts:
            start, end, expression = block_starts[index]
            count = value(expression, record)
            if count < 0:
                raise ValueError(f"Negative loop count {expression} at {record['source']}:{record['line']}")
            remaining[end] = count - 1
            index = start if count else end + 1
            continue
        if index in assignments:
            name, expression = assignments[index]
            runtime[name] = value(expression, record)
        elif index in jumps:
            counter, compare, right, destination = jumps[index]
            if compare(value(counter, record), value(right, record)):
                expanded.extend(record.get("jump_prefix", ()))
                if len(expanded) >= MAX_INSTRUCTIONS:
                    break
                index = destination
                continue
        elif index in branches:
            start, expression, delay = branches[index]
            if delay:
                expanded.append({**record, "text": delay})
            if index not in remaining:
                count = value(expression, record) if expression is not None else 0
                if count <= 0:
                    raise ValueError(f"Unresolved loop entry at {record['source']}:{record['line']}")
                remaining[index] = count - 1
            if remaining[index]:
                remaining[index] -= 1
                index = start
                continue
            del remaining[index]
        else:
            expanded.append(record)
            if codes[index].casefold() == "exit":
                return expanded, False
        index += 1
    if not expanded:
        raise ValueError(f"No timed records reached in {MAX_INSTRUCTIONS:,} instructions")
    return expanded, index != len(records)


class ProgramExecutionView:
    """Keep schematic rendering available when a live program cannot be expanded."""

    def select_active_ppg_records(self, records, parameters, compiled_lines=()):
        self.unresolved_condition = None
        live = self.pulseProgramStructure.get("execute_counted_loops")
        if live and parameters.get("ACQ_scan_type") == "No_Experiment":
            # An idle editor has an assembled scan but no active acquisition.
            parameters = {**parameters, "ACQ_scan_type": "Scan_Experiment"}
        if live and not getattr(self, "expand_ppg_loops", True):
            self.execution_status = "Loop brackets show repetition counts. Timing shows the displayed instructions."
            return super().select_active_ppg_records(records, parameters, compiled_lines)
        planned = fold_counter_blocks(records) if live else records
        selected = super().select_active_ppg_records(planned, parameters, compiled_lines)
        if not live:
            return selected
        try:
            if self.unresolved_condition is not None:
                raise ValueError(f"Unresolved condition {self.unresolved_condition}")
            expanded, truncated = execute_records(selected, self.pulseProgramStructure)
            if truncated:
                self.execution_status = f"Showing the start of the sequence. Preview limit is {MAX_INSTRUCTIONS:,} instructions."
            elif expanded is not selected:
                self.execution_status = "Preview runs the counted loops with the current method values."
            else:
                self.execution_status = "Preview uses the current method values."
            structure = self.pulseProgramStructure
            lists = set(structure.get("gradient_scalar_lists", ())) | set(structure.get("gradient_vector_lists", ()))
            if "grad_matrix" in structure["parameters"]:
                lists.add("grad_matrix")
            return with_gradient_list_indices(expanded, structure["parameters"], lists)
        except ValueError as error:
            self.execution_status = f"Schematic preview. {error}."
            return (super().select_active_ppg_records(records, parameters, compiled_lines)
                    if planned is not records else selected)

    def note_unresolved_ppg_condition(self, expression):
        self.unresolved_condition = expression
