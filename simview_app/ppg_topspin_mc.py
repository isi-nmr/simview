"""Expand TopSpin acquisition loops for the standalone schematic."""

from collections import defaultdict
from dataclasses import dataclass, replace
import math
import re


MC = re.compile(r"(.+?)\s+mc\s+#\d+\s+to\s+(\w+)(.*)", re.I)
LABEL = re.compile(r"(\w+)\s*,\s*")
CLAUSE = re.compile(r"F(\d+)(PH|EA|QF|I)?\s*\(", re.I)
CALCULATION = re.compile(r"(caldel|calclc|calph|calgrad|calclist|calphptr)\(\s*(\w+)\s*(?:,\s*(.+?))?\s*\)", re.I)
COMMAND = re.compile(r"(?:[idr](?:d|u|pu|pp)\d+|zd)", re.I)
LIST_STEP = re.compile(r"\w+\.(?:inc|dec|res|store|restore)", re.I)
PHASE_ACTION = re.compile(r"([id])p(\d+)(?:\s*\*\s*(\d+))?", re.I)
PHASE_RESET = re.compile(r"rp(\d+)", re.I)
DELAY_ACTION = re.compile(r"([id])d(\d+)", re.I)
GRADIENT_ACTION = re.compile(r"\b([id])grad\s+(\w+)\b", re.I)
PHASE_BASE = re.compile(r"(ph\d+)\s*=\s*\(\s*(\d+)\s*\)", re.I)
PHASE_MODES = {2: "qseq", 3: "tppi", 4: "states", 5: "states-tppi", 6: "echo-antiecho"}


@dataclass(frozen=True)
class McStage:
    target: str
    count: str
    label: str
    actions: list
    weight: int = 1
    dimension: int | None = None


def sampling_mode(parameters):
    mode = str(parameters.get("FnTYPE", "traditional")).casefold().replace("-", " ").replace("_", " ")
    if mode in {"0", "0.0", "traditional", ""}:
        return "traditional"
    if mode in {"2", "2.0", "non uniform sampling", "nus"}:
        return "nus"
    if mode in {"1", "1.0", "full(points)", "full (points)"}:
        return "full"
    if mode in {"3", "3.0", "projection spectroscopy"}:
        return "projection"
    raise ValueError(f"Unsupported TopSpin sampling mode {mode}")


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


def split_mc_terms(text, separators):
    start = depth = 0
    for index, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif not depth and character in separators:
            yield text[start:index].strip()
            start = index + 1
    yield text[start:].strip()


def indexed_calculation(action):
    match = CALCULATION.fullmatch(action)
    if not match:
        return None
    operation, target, step = match.groups()
    operation = operation.casefold()
    name = target.casefold()
    if operation == "caldel" and re.fullmatch(r"d\d+", name):
        return name, step or f"in{name[1:]}"
    if operation == "calclc" and re.fullmatch(r"l\d+", name):
        return name, step or "1"
    if operation == "calph" and re.fullmatch(r"ph\d+", name):
        return f"phase:{name}", step or "90"
    if operation == "calgrad":
        return f"gradient:{target}", step or "1"
    if operation == "calclist" or (operation == "calphptr" and re.fullmatch(r"ph\d+", name)):
        return f"pointer:{name}", step or "1"
    raise ValueError(f"Unsupported {operation} calculation target")


def calculation_record(source, group, target, expression, points, delay_scale):
    kind, separator, name = target.partition(":")
    base = None if separator else f"__simview_mc_base_{group}_{target}"
    assignment = f"__simview_mc_{kind}_{group}_{name}" if separator else target
    if base:
        if target.startswith("d") and delay_scale != 1:
            expression = f"({expression}) * {delay_scale:.16g}"
        expression = f"{base} + {expression}"
    return {**source, "text": f'"{assignment} = {expression}"',
            "topspin_mc_point": (target, base, points),
            **({f"topspin_mc_{kind}": name} if separator else {})}


def mc_actions(arguments, record, group, delay_scale=1):
    commands, calculations = [], []
    for action in split_mc_terms(arguments, ", &\t\r\n"):
        if not action:
            continue
        if calculation := indexed_calculation(action):
            target, step = calculation
            point = f"__simview_mc_point_{group}"
            calculations.append(calculation_record(record, group, target, f"{point} * ({step.strip()})",
                                                   ((group, point),), delay_scale))
        elif (COMMAND.fullmatch(action) or LIST_STEP.fullmatch(action)
              or PHASE_ACTION.fullmatch(action) or PHASE_RESET.fullmatch(action)):
            commands.append(action)
        else:
            raise ValueError("Unsupported mc action")
    return commands, calculations


def phase_sensitive_terms(arguments, mode, outer, inner, phase_bases):
    parts = list(split_mc_terms(arguments, ","))
    if len(parts) != 2:
        raise ValueError("A phase-sensitive clause needs two arguments")
    ordinal = f"(2 * {outer} + {inner})" if inner else outer
    terms = defaultdict(list)
    commands = [[], []]
    weights = [max(1, part.count("&") + 1) for part in parts]
    for position, part in enumerate(parts):
        point = inner if position == 0 and inner else outer
        part = GRADIENT_ACTION.sub(lambda match: f"{match[1].casefold()}grad-{match[2]}", part)
        for action in split_mc_terms(part, " &\t\r\n"):
            if not action:
                continue
            if phase := PHASE_ACTION.fullmatch(action):
                name = f"ph{phase[2]}"
                target = f"phase:{name}"
                sign = 1 if phase[1].casefold() == "i" else -1
                step = f"{sign * 360 * int(phase[3] or 1)} / {phase_bases.get(name, 4)}"
            elif calculation := indexed_calculation(action):
                target, step = calculation
            elif gradient := re.fullmatch(r"([id])grad-\s*(\w+)", action, re.I):
                target = f"gradient:{gradient[2]}"
                step = "1" if gradient[1].casefold() == "i" else "-1"
            elif delay := DELAY_ACTION.fullmatch(action):
                target = f"d{delay[2]}"
                step = f"{'-' if delay[1].casefold() == 'd' else ''}in{delay[2]}"
            elif re.fullmatch(r"rd\d+", action, re.I):
                commands[position if inner and mode != "qseq" else 0].append(action)
                continue
            else:
                raise ValueError("Unsupported phase-sensitive action")
            factor = point
            if mode in {"qseq", "tppi"} and not target.startswith("pointer:"):
                if target.startswith("d"):
                    factor = f"({ordinal} / 2)"
                elif mode == "tppi" or not target.startswith("phase:"):
                    factor = ordinal
                else:
                    factor = inner or "0"
            elif mode == "states-tppi" and position == 0 and target.startswith("phase:"):
                factor = ordinal
            terms[target].append(f"({step.strip()}) * {factor}")
    if not inner or mode == "qseq":
        weights = [max(weights), 1]
    return terms, commands, weights


def phase_sensitive_stages(source, group, dimension, clause, arguments, parameters, phase_bases, *,
                           multidimensional, sampling, delay_scale):
    raw_mode = parameters.get(f"FnMODE{dimension}")
    mode = (PHASE_MODES.get(raw_mode) if isinstance(raw_mode, (int, float))
            else str(raw_mode).casefold().replace("_", "-"))
    if mode not in PHASE_MODES.values() or (mode == "echo-antiecho") != (clause == "EA"):
        raise ValueError("Missing or unsupported FnMODE")
    td = f"td{dimension}"
    size = parameters.get(td)
    # Traditional TPPI counts individual FIDs. Full-point and NUS
    # coordinates index pairs of those FIDs, preserving the half-step.
    pair = size != 1 and (mode != "tppi" or sampling != "traditional")
    if pair and isinstance(size, (int, float)) and size % 2:
        raise ValueError("Phase-sensitive pairs require an even TD")
    outer = f"__simview_mc_{group}_point"
    inner = f"__simview_mc_{group}_pair" if pair else None
    points = tuple((name, name) for name in (outer, inner) if name)
    # TD=1 intentionally measures just the first phase of a pair.
    terms, commands, weights = phase_sensitive_terms(arguments, mode, outer, inner, phase_bases)
    calculations = [calculation_record(source, group, target, " + ".join(expression), points, delay_scale)
                    for target, expression in terms.items()]

    stages = []
    point_stage = 0
    if pair:
        label = "Echo / antiecho" if clause == "EA" else "Quadrature"
        if multidimensional:
            label = f"F{dimension} {label.lower()}"
        stages.append(McStage(inner, "2", label, commands[0], weights[0]))
        point_stage = 1
    stages.append(McStage(outer, f"{td} / 2" if pair else td, f"F{dimension}",
                          commands[point_stage], weights[point_stage], dimension))
    return stages, calculations


def interleave_stages(group, dimension, arguments):
    parts = list(split_mc_terms(arguments, ","))
    if len(parts) % 2:
        raise ValueError("An interleave needs a loop count for each action group")
    stages = []
    for index, (action_group, count) in enumerate(zip(parts[::2], parts[1::2]), 1):
        actions = re.split(r"\s*&\s*|\s+", re.sub(r"\s*\*\s*", "*", action_group))
        if not count or not all(COMMAND.fullmatch(action) or PHASE_ACTION.fullmatch(action)
                                or PHASE_RESET.fullmatch(action) for action in actions):
            raise ValueError("Unsupported mc interleave action or count")
        stages.append(McStage(f"{group}_interleave_{index}", count, f"F{dimension} interleave {index}",
                              actions, action_group.count("&") + 1))
    return stages


def mc_stage_action(source, action, phase_bases):
    record = {**source, "text": f"0u {action}"}
    if phase := PHASE_ACTION.fullmatch(action):
        target = f"ph{phase[2]}"
        base = phase_bases.get(target, 4)
        if not base:
            raise ValueError("Invalid interleave phase base")
        sign = 1 if phase[1].casefold() == "i" else -1
        record["topspin_mc_phase_change"] = target, sign * 360 * int(phase[3] or 1) / base
    elif phase := PHASE_RESET.fullmatch(action):
        record["topspin_mc_phase_change"] = f"ph{phase[1]}", None
    return record


def projection_weights(parameters, dimensions):
    """Convert APSY's angles in indirect status files to Euler coefficients."""
    if len(dimensions) < 2 or dimensions != list(range(1, len(dimensions) + 1)):
        raise ValueError("Projection needs consecutive indirect dimensions")
    weights = {}
    remaining = 1.0
    for axis in dimensions[1:]:
        angle = parameters.get(f"ProjAngle{axis}")
        if not isinstance(angle, (int, float)) or not 0 <= angle <= 90:
            raise ValueError(f"Missing or invalid projection angle in F{axis} status")
        radians = math.radians(angle)
        weight = remaining * math.sin(radians)
        weights[axis - 1] = 0 if abs(weight) < 1e-12 else weight
        remaining *= math.cos(radians)
    weights[dimensions[-1]] = 0 if abs(remaining) < 1e-12 else remaining
    return weights


def arrange_projection(stages, points, calculations, group, projected_td, weights):
    acquisitions_per_point = math.prod(int(stage.count) for stage in stages)
    if (not isinstance(projected_td, (int, float)) or not math.isfinite(projected_td)
            or projected_td <= 0 or projected_td % acquisitions_per_point):
        raise ValueError("Saved projection TD does not match the quadrature group")
    count = int(projected_td) // acquisitions_per_point
    target = f"__simview_mc_{group}_projection"
    coordinates = {stage.target: range(count) if weights[stage.dimension] else None for stage in points}
    for calculation in calculations:
        calculation["topspin_mc_schedule"] = target, coordinates
    return stages + [McStage(target, str(count), "Projection points", [], sum(stage.weight for stage in points))]


def arrange_sampling_stages(stages, calculations, mode, schedule, group, aqseq, grid_limits, projection):
    if mode == "traditional":
        return stages
    points = [stage for stage in stages if stage.dimension is not None]
    inner = [stage for stage in stages if stage.dimension is None]
    if any(stage.actions for stage in points):
        raise ValueError("Advanced sampling requires indexed mc calculations")
    if mode == "full":
        return inner + points
    if mode == "projection":
        return arrange_projection(inner, points, calculations, group, *projection)
    columns = len(points)
    if not schedule or len(schedule) % columns or any(coordinate < 0 for coordinate in schedule):
        raise ValueError("Missing or invalid NUS schedule")
    target = f"__simview_mc_{group}_nus"
    # Saved TopSpin lists contain descending F dimensions in natural order.
    by_column = sorted(points, key=lambda stage: stage.dimension, reverse=aqseq != "312")
    coordinates = {stage.target: schedule[column::columns] for column, stage in enumerate(by_column)}
    for stage in by_column:
        limit = grid_limits.get(stage.dimension)
        if limit is not None and max(coordinates[stage.target]) >= limit:
            raise ValueError(f"NUS coordinate outside F{stage.dimension} grid")
    for calculation in calculations:
        calculation["topspin_mc_schedule"] = target, coordinates
    return inner + [McStage(target, str(len(schedule) // columns), "NUS points", [],
                            sum(stage.weight for stage in points))]


def expand_indirect_dimensions(source, start, carrier, group, clauses, interleaves, parameters, phase_bases,
                               mode, schedule, aqseq):
    stages, calculations = [], []
    grid_limits = {}
    weights = {}
    projection = None
    if mode == "projection":
        dimensions = sorted(dimension for dimension, _, _ in clauses)
        if interleaves or 0 in dimensions:
            raise ValueError("Projection preview requires unmodified quadrature loops")
        weights = projection_weights(parameters, dimensions)
        projection = parameters.get(f"td{dimensions[-1]}"), weights
    for dimension, clause, arguments in clauses:
        name = f"{group}_{dimension}"
        original_size = parameters.get(f"NusTD{dimension}")
        if dimension == 0:
            if clause:
                raise ValueError("Unsupported F0 mode")
            commands, initial = mc_actions(arguments, source, name)
            loops = [McStage(name, "td0", "F0", commands, arguments.count("&") + 1)]
        elif clause in {"PH", "EA"}:
            dimension_parameters = parameters
            if mode != "traditional":
                if mode == "nus" and original_size:
                    dimension_parameters = {**parameters, f"td{dimension}": original_size}
                if mode == "projection":
                    dimension_parameters = {**parameters, f"td{dimension}": 2 if weights[dimension] else 1}
                if re.search(r"\b(?:[idr](?:p|d)\d+|[id]grad)\b", arguments, re.I):
                    raise ValueError("Advanced sampling requires indexed mc calculations")
            loops, initial = phase_sensitive_stages(source, name, dimension, clause, arguments, dimension_parameters,
                                                    phase_bases, multidimensional=len(clauses) > 1, sampling=mode,
                                                    delay_scale=weights.get(dimension, 1))
        elif clause == "QF":
            commands, initial = mc_actions(arguments, source, name, delay_scale=weights.get(dimension, 1))
            actions = [command for command in commands if command.casefold() != "zd"]
            loops = [McStage(name, f"td{dimension}", f"F{dimension}", actions, dimension=dimension)]
        else:
            raise ValueError("Unsupported mc mode")
        if mode == "nus" and isinstance(original_size, (int, float)) and original_size > 0 and dimension not in interleaves:
            grid_limits[dimension] = original_size / (2 if len(loops) > 1 else 1)
        if dimension in interleaves:
            inner_loops = interleave_stages(name, dimension, interleaves[dimension])
            divisor = " * ".join(f"({stage.count})" for stage in inner_loops)
            loops[-1] = replace(loops[-1], count=f"{loops[-1].count} / ({divisor})")
            stages.extend(inner_loops)
        stages.extend(loops)
        calculations.extend(initial)
    stages = arrange_sampling_stages(stages, calculations, mode, schedule, group, aqseq, grid_limits, projection)

    label = LABEL.match(start["text"])
    rest = start["text"][label.end():].partition(";")[0].split(maxsplit=1)
    if not rest:
        raise ValueError("Missing delay at mc target")
    first_delay, *options = rest
    carrier_delay, *tail_options = carrier.split(maxsplit=1)
    remainder = f"__simview_mc_rest_{group}"
    mixed_f0 = stages[0].label == "F0"
    write_stage = 1 if mixed_f0 else 0
    total_weight = sum(stage.weight for stage in stages)
    delays = {stage.weight: f"__simview_mc_work_{group}_{stage.weight}" for stage in stages}
    before = [f"{label[1]},", f"define delay {remainder}", f'"{remainder} = {first_delay} - {carrier_delay}"']
    for weight, token in delays.items():
        before.extend((f"define delay {token}", f'"{token} = {carrier_delay} * {weight} / {total_weight}"'))
    before.append(" ".join([delays[stages[0].weight], *options]))
    tail = []
    # Each return path consumes the remaining fractions at entry so the
    # delay is the same regardless of which indirect dimension advances.
    for index, stage in enumerate(stages):
        following = delays[stages[index + 1].weight] if index + 1 < len(stages) else remainder
        before.append(f"{stage.target}, {following}")
        carrier_text = " ".join([delays[stage.weight], *(tail_options if index == 0 else [])])
        carrier_record = {**source, "text": carrier_text}
        if mixed_f0 and index == write_stage:
            carrier_record["topspin_mc_fid_write"] = group
        tail.append(carrier_record)
        if index == write_stage:
            tail.append({**source, "text": "0u zd"})
        tail.extend(mc_stage_action(source, action, phase_bases) for action in stage.actions)
        tail.append({**source, "text": f"lo to {stage.target} times {stage.count}", "loop_label": stage.label,
                     "topspin_mc_end": stage.target, "source_text": source["text"]})
    return [{**start, "text": text} for text in before] + calculations, tail


def expand_topspin_mc(records, parameters, nus_schedule=()):
    codes = [record["text"].partition(";")[0].strip() for record in records]
    if not any(MC.fullmatch(code) for code in codes):
        return records
    labels = {}
    entries = defaultdict(list)
    indirect_entries = {}
    fid_groups = {}
    replacements = {}
    phase_bases = {match[1].casefold(): int(match[2]) for code in codes if (match := PHASE_BASE.match(code))}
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
        try:
            if target not in labels:
                raise ValueError("Unresolved mc target")
            parsed = list(mc_clauses(" ".join(clauses))) or [(0, "", "zd")]
            advanced_order = aqseq
            mode = sampling_mode(parameters)
            if mode != "traditional" and not advanced_order:
                advanced_order = "312" if parameters.get("AQSEQ") == 1 else "321"
            ordered = sorted((item for item in parsed if item[1] != "I"),
                             key=lambda item: (item[0] != 0, -item[0] if advanced_order == "321" else item[0]))
            interleaves = {dimension: args for dimension, mode, args in parsed if mode == "I"}
            dimensions = {dimension for dimension, _, _ in ordered}
            has_f0 = 0 in dimensions
            if (len(dimensions) != len(ordered) or len(ordered) + len(interleaves) != len(parsed)
                    or 0 in interleaves or not interleaves.keys() <= dimensions):
                raise ValueError("Unsupported combination of mc clauses")
            if dimensions - {0}:
                start = labels[target]
                head, tail = expand_indirect_dimensions(source, records[start], carrier, index, ordered, interleaves,
                                                        parameters, phase_bases, mode, nus_schedule, advanced_order)
                indirect_entries[start] = head
                replacements[index] = end, tail
                if has_f0:
                    parameters.setdefault("td0", 1)
                    fid_groups.update(dict.fromkeys(range(start + 1, index), index))
                index = end
                continue
            (_, mode, arguments), = ordered
            if mode:
                raise ValueError("Unsupported F0 mode")
            group = f"{index}_0"
            commands, initial = mc_actions(arguments, source, group)
            actions = [mc_stage_action(source, command, phase_bases) for command in commands if command.casefold() != "zd"]
            actions.append({**source, "text": f"lo to {target} times td0",
                            "source_text": source["text"], "loop_label": "F0", "topspin_mc_end": group})
        except ValueError as error:
            replacements[index] = end, [{**source, "unsupported_topspin_mc": str(error)}]
        else:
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
        if index in indirect_entries:
            expanded.extend(indirect_entries[index])
        elif index in entries and (label := LABEL.match(codes[index])):
            expanded.append({**record, "text": f"{label[1]},"})
            expanded.extend(entries[index])
            if body := codes[index][label.end():]:
                expanded.append({**record, "text": body})
        else:
            group = fid_groups.get(index)
            expanded.append({**record, "topspin_mc_fid_group": group} if group is not None else record)
        index += 1
    return expanded
