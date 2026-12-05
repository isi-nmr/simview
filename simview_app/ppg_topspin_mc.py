"""Expand TopSpin F0 and phase-insensitive indirect-dimension acquisition loops."""

from collections import defaultdict
import re


MC = re.compile(r"(.+?)\s+mc\s+#\d+\s+to\s+(\w+)(.*)", re.I)
LABEL = re.compile(r"(\w+)\s*,\s*")
CLAUSE = re.compile(r"F(\d+)(PH|EA|QF|I)?\s*\(", re.I)
CALCULATION = re.compile(r"(caldel|calclc)\(\s*([dl]\d+)\s*(?:,\s*([^()]+))?\)", re.I)
COMMAND = re.compile(r"(?:[idr](?:d|u|pu|pp)\d+|zd)", re.I)


def mc_clauses(text):
    text = text.strip()
    while text:
        header = CLAUSE.match(text)
        if not header:
            raise ValueError("Invalid mc clause")
        depth = 1
        for token in re.finditer(r"[()]", text[header.end():]):
            depth += 1 if token[0] == "(" else -1
            if depth == 0:
                end = header.end() + token.start()
                yield int(header[1]), (header[2] or "").upper(), text[header.end():end]
                text = text[end + 1:].lstrip()
                break
        else:
            raise ValueError("Unclosed mc clause")


def mc_actions(arguments, record, group):
    commands, calculations = [], []
    for action in re.split(r"\s*&\s*|\s+(?![^()]*\))", arguments.strip()):
        if not action:
            continue
        if calculation := CALCULATION.fullmatch(action):
            operation, target, step = calculation.groups()
            target = target.casefold()
            if operation.casefold() == "caldel" and target.startswith("d"):
                step = step or f"in{target[1:]}"
            elif operation.casefold() == "calclc" and target.startswith("l"):
                step = step or "1"
            else:
                raise ValueError("Unsupported mc calculation target")
            base = f"__simview_mc_base_{group}_{target}"
            point = f"__simview_mc_point_{group}"
            calculations.append({**record, "text": f'"{target} = {base} + {point} * ({step.strip()})"',
                                 "topspin_mc_point": (group, target, base, point)})
        elif COMMAND.fullmatch(action):
            commands.append({**record, "text": f"0u {action}"})
        else:
            raise ValueError("Unsupported mc action")
    return commands, calculations


def expand_topspin_mc(records, parameters):
    codes = [record["text"].partition(";")[0].strip() for record in records]
    if not any(MC.fullmatch(code) for code in codes):
        return records
    labels = {}
    entries = defaultdict(list)
    replacements = {}
    aqseq = next((match[1] for code in codes if (match := re.fullmatch(r"aqseq\s+(\d+)", code, re.I))), "")
    index = 0
    while index < len(records):
        code = codes[index]
        if label := LABEL.match(code):
            labels[label[1]] = index
        macro = MC.fullmatch(code)
        if not macro:
            index += 1
            continue
        source = records[index]
        carrier, target, inline = macro.groups()
        end = index + 1
        clauses = [inline]
        depth = inline.count("(") - inline.count(")")
        while end < len(codes) and (depth > 0 or not codes[end] or CLAUSE.match(codes[end])):
            line = codes[end]
            clauses.append(line)
            depth += line.count("(") - line.count(")")
            end += 1
        actions, initial = [], []
        has_f0 = False
        try:
            if target not in labels:
                raise ValueError("Unresolved mc target")
            parsed = list(mc_clauses(" ".join(clauses))) or [(0, "", "zd")]
            dimensions = {dimension for dimension, _, _ in parsed}
            has_f0 = 0 in dimensions
            if len(dimensions) != len(parsed) or (has_f0 and len(parsed) > 1):
                raise ValueError("Unsupported combination of mc clauses")
            for dimension, mode, arguments in sorted(parsed, reverse=aqseq == "321"):
                if (dimension == 0 and mode) or (dimension and mode != "QF"):
                    raise ValueError("Unsupported mc mode")
                group = f"{index}_{dimension}"
                commands, calculations = mc_actions(arguments, source, group)
                initial.extend(calculations)
                actions.extend(command for command in commands if command["text"].casefold() != "0u zd")
                actions.append({**source, "text": f"lo to {target} times td{dimension}",
                                "source_text": source["text"], "loop_label": f"F{dimension}", "topspin_mc_end": group})
        except ValueError:
            replacements[index] = end, [{**source, "unsupported_topspin_mc": True}]
        else:
            if has_f0:
                parameters.setdefault("td0", 1)
            entries[labels[target]].extend(initial)
            replacements[index] = end, [{**source, "text": carrier}, {**source, "text": "0u zd"}, *actions]
        index = end

    expanded = []
    index = 0
    while index < len(records):
        if index in replacements:
            index, steps = replacements[index]
            expanded.extend(steps)
            continue
        record = records[index]
        if index in entries and (label := LABEL.match(codes[index])):
            expanded.append({**record, "text": f"{label[1]},"})
            expanded.extend(entries[index])
            if body := codes[index][label.end():]:
                expanded.append({**record, "text": body})
        else:
            expanded.append(record)
        index += 1
    return expanded
