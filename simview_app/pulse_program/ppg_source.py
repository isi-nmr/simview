"""Evaluate ParaVision PPG source with a method parameter snapshot."""

import math
from pathlib import Path
import re

from .ppg_acquisition import (
    TOPSPIN_AQ_TOKEN, TOPSPIN_PRESCAN_ACTIONS, expand_topspin_acquisition, receiver_gain_values, receiver_jobs,
    receiver_numeric_fields, scan_tag_commands,
)
from .ppg_decoupling import cpd_program_names, cpd_program_sources, cpd_shape_names
from .ppg_gradients import GRADIENT_EXPRESSION, VECTOR_USE, prepare_topspin_gradients
from .ppg_jcamp import ARRAY_HEADER, INDEXED_ARRAY_HEADER, numeric_values, parameter_text, topspin_receiver_times
from .ppg_phases import PHASE_CONTINUATION, PHASE_PROGRAM, phase_tables
from .ppg_relations import QUOTED_RELATION, relation_records
from .ppg_rf import combine_rf_groups
from .ppg_signals import program_message_record, realtime_update_records
from .ppg_timed_lists import (
    TIMED_LIST_FILE, TIMED_LIST_INITIALIZER, combine_list_initializers, delay_values,
    frequency_values, list_tokens, power_values, relation_frequency_lists, timed_list_tokens,
)
from .ppg_topspin_mc import expand_topspin_mc

LINE_MARKER = re.compile(r'\s*#\s+(\d+)\s+"([^"]+)"(?:\s+\d+)*\s*$')
NUMERIC_LABEL = re.compile(r"^(\d+)(?=\s|;|$)")
MACRO_LINE_TOKEN = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|;.*|(\\n)(?!\w)''')
SUBROUTINE_CLASS = r"(?:\s*:\s*(\w+))?"
SUBROUTINE = re.compile(rf"subroutine\s+(\w+){SUBROUTINE_CLASS}(?:\s*\((.*)\))?\s*(\{{)?", re.I)
CALL = re.compile(rf"(?:(\w+)\s*,\s*)?subr\s+(\w+|<\s*\$SUBNAM\d+\s*>){SUBROUTINE_CLASS}\s*\((.*)\)", re.I)
SUBROUTINE_LABEL = re.compile(r"^(\w+)(?=\s*,)")
SUBROUTINE_BRANCH_LABEL = re.compile(
    r'"[^"\n]*"|\b((?:goto\s+|lo\s+to\s+|(?:go(?:np)?|rcyc(?:np)?)[1-8]?\s*=\s*))(\w+)\b', re.I,
)
LIST_REFERENCE = re.compile(
    r"define\s+(delay|pulse|list\s*<\s*(?:delay|pulse|power|frequency|loopcounter|grad_scalar|grad_shape|grad_vector)\s*>)\s+(\w+)\s*=\s*"
    r"\{\s*(?:(Watt|dBo?)\s+)?\$(\w+(?:\.\w+)*)(?:\[(\d+)\](?:\.(\w+))?)?\s*\}", re.I,
)
SHAPE_LIST = re.compile(r"define\s+list\s*<\s*shape\s*>\s+(\w+)\s*=\s*\{\s*\$(\w+)\s*\}", re.I)
SAVED_SHAPE_ROW = re.compile(r"\(\s*<([^<>]*)>\s*,\s*([^,]+),\s*([^,]+),")
SAVED_PARALLEL_WEIGHTS = re.compile(r"\s*[^,()]+,\s*1\s*,([^,]+),([^,]+)\)\s*")
NUMERIC_LIST_CONSTANTS = re.compile(
    r"define\s+list\s*<\s*(gradient|grad_scalar|grad_shape|grad_vector|loopcounter)\s*>\s+(\w+)\s*=\s*\{([^}]*)\}", re.I,
)
COUNTER_LIST_FILE = re.compile(r"define\s+list\s*<\s*loopcounter\s*>\s+(\w+)\s*=\s*<\s*([^<>]+?)\s*>", re.I)
GRADIENT_PARAMETER_LIST = re.compile(r"define\s+list\s*<\s*grad_(scalar|vector)\s*>\s+(\w+)", re.I)
SHIM_PARAMETER_LIST = re.compile(r"define\s+list\s*<\s*shim_vector\s*>\s+(\w+)(?:\s*=\s*\{\s*\$(\w+)\s*\})?", re.I)
SETUP_ZERO_GRADIENTS = re.compile(r"grad_zero_for_gs\s*<\s*(\w+(?:\s*,\s*\w+)*)\s*>", re.I)
SETUP_MODULE = re.compile(r";\s*exec_(begin|end)\s+SetupGoTo\b", re.I)
SETUP_RETURN = re.compile(r"goto\s+\w+", re.I)
DELAY_SCALE = re.compile(r'"(\w+)\s*=\s*\1\s*([*/])\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)"', re.I)
DELAY_COMPENSATION = re.compile(r'"(\w+)\s*=\s*\1\s*-\s*de"', re.I)
RECEIVER_JOB_TOKEN = re.compile(r"\b(aq_|adc_|dwgen_|eoscnpzbwrif_|switch_|syrec_|f_)\s+(\w+)\b", re.I)
LIST_DECLARATION = re.compile(r"define\s+list\s*<[^>]+>\s+(\w+)\s*=", re.I)
SPLIT_LIST_TOKEN = re.compile(r"\b(\w+_)[ \t]+(\w+)\b")


def macro_instructions(line):
    """Split escaped instruction separators emitted literally by the C preprocessor."""
    start = 0
    if r"\n" in line:
        for token in MACRO_LINE_TOKEN.finditer(line):
            if token[1]:
                yield line[start:token.start()]
                start = token.end()
    yield line[start:]


def program_records(text, path, *, include_blank=False, initial_source=None):
    line = 1
    source = path.name if initial_source is None else initial_source
    records = []
    phase_program = False
    for internal_line, raw in enumerate(text.splitlines(), start=1):
        if marker := LINE_MARKER.fullmatch(raw):
            line, path = int(marker[1]), Path(marker[2])
            source = path.name
            continue
        # All instructions emitted by a macro call share its physical source line.
        for instruction in macro_instructions(raw):
            instruction = instruction.strip()
            if not (include_blank or instruction):
                continue
            code = instruction.partition(";")[0].strip()
            if code and not (phase_program and PHASE_CONTINUATION.fullmatch(code)):
                phase_program = PHASE_PROGRAM.fullmatch(code) is not None
                # ParaVision and TopSpin omit the comma on numeric labels.
                instruction = NUMERIC_LABEL.sub(r"\1,", instruction, count=1)
            record = program_message_record(dict(source=source, source_path=str(path), line=line,
                                                 internal_line=internal_line, text=instruction))
            records.extend(realtime_update_records(record))
        line += 1
    # The C preprocessor can preserve physical line breaks inside a
    # backslash-continued gradient instruction in ParaVision source.
    joined = []
    pending = None
    depth = 0
    for record in records:
        code = record["text"].partition(";")[0].strip()
        if pending is not None and record["source_path"] == pending["source_path"] and code:
            pending["text"] += " " + code
            depth += code.count("{") - code.count("}")
            if depth <= 0:
                pending = None
            continue
        pending = None
        joined.append(record)
        if re.search(r"\bgrad_(?:shape|ramp)\b[^{}]*\{", code, re.IGNORECASE):
            depth = code.count("{") - code.count("}")
            if depth > 0:
                pending = record
    return joined


def call_arguments(text):
    # The program can pass expressions such as AQ_(job0) or indexed registers.
    arguments, start, depth = [], 0, 0
    for index, character in enumerate(text):
        if character in "([":
            depth += 1
        elif character in ")]":
            depth -= 1
        elif character == "," and depth == 0:
            arguments.append(text[start:index].strip())
            start = index + 1
    if text.strip():
        arguments.append(text[start:].strip())
    return arguments


def expand_subroutines(records, raw=None):
    """Expand called PPG bodies in program order for SimView's timing evaluator."""
    routines, program = {}, []
    used_labels = {label[1] for record in records if (label := SUBROUTINE_LABEL.match(record["text"]))}
    next_label = 0
    active = None
    depth, opened = 0, False
    for record in records:
        code = record["text"].partition(";")[0].strip()
        if active is None:
            declaration = SUBROUTINE.fullmatch(code)
            if not declaration:
                program.append(record)
                continue
            name, category, arguments, brace = declaration.groups()
            formals = [argument.split()[-1] for argument in call_arguments(arguments or "")]
            body = []
            active = (name.casefold(), (category or "").casefold())
            routines[active] = formals, body
            depth, opened = (1, True) if brace else (0, False)
            continue
        if not opened and not code:
            continue
        if not opened:
            if code != "{":
                raise ValueError(f"Expected a body for PPG subroutine {active[0]}")
            depth, opened = 1, True
            continue
        if not QUOTED_RELATION.fullmatch(record["text"]):
            depth += code.count("{") - code.count("}")
        if depth == 0:
            active = None
        else:
            body.append(record)
    if active is not None:
        raise ValueError(f"Unclosed PPG subroutine {active[0]}")

    def local_labels(body):
        nonlocal next_label
        labels = {}
        for record in body:
            label = SUBROUTINE_LABEL.match(record["text"])
            if label and label[1] not in labels:
                while (name := f"__ppg_local_{next_label}") in used_labels:
                    next_label += 1
                labels[label[1]] = name
                next_label += 1
        return labels

    def expand(sequence, substitutions, labels, stack):
        for record in sequence:
            code, delimiter, comment = record["text"].partition(";")
            original_code = code
            if labels:
                code = SUBROUTINE_LABEL.sub(lambda match: labels.get(match[1], match[1]), code)
                code = SUBROUTINE_BRANCH_LABEL.sub(
                    lambda match: match[1] + labels.get(match[2], match[2]) if match[1] else match[0], code,
                )
            text = code + delimiter + comment
            if substitutions:
                text = re.sub(r"\b[A-Za-z_]\w*\b", lambda match: substitutions.get(match[0], match[0]), text)
            if text != record["text"]:
                record = {**record, "text": text}
            call = CALL.fullmatch(text.partition(";")[0].strip())
            if not call:
                yield record
                continue
            label, name, category, arguments = call.groups()
            location = f"{record['source']}:{record['line']}"
            if name.startswith("<"):
                selector = name.strip("<> \t")[1:].upper()
                name = parameter_text((raw or {}).get(selector, "")).strip()
                if not re.fullmatch(r"\w+", name):
                    raise ValueError(f"Unresolved PPG subroutine selector {selector} at {location}")
            key = (name.casefold(), (category or "").casefold())
            qualified_name = f"{name}:{category}" if category else name
            if key not in routines or key in stack:
                raise ValueError(f"Cannot expand PPG subroutine {qualified_name} at {location}")
            formals, body = routines[key]
            arguments = call_arguments(arguments)
            if len(formals) != len(arguments):
                raise ValueError(f"Unexpected arguments for PPG subroutine {qualified_name} at {location}")
            if label:
                yield {**record, "text": f"{label},"}
            yield {**record, "text": f"; exec_begin {name}"}
            # A caller can pass a local label as an `any` argument. Only
            # rename the argument where the callee uses it as a branch target.
            forwarded = {}
            if labels and (original_call := CALL.fullmatch(original_code.strip())):
                forwarded = {formal: labels[actual] for formal, actual in zip(formals, call_arguments(original_call[4]))
                             if actual in labels}
            yield from expand(body, dict(zip(formals, arguments)), {**forwarded, **local_labels(body)}, (*stack, key))
            yield {**record, "text": f"; exec_end {name}"}

    return list(expand(program, {}, {}, ()))


def parameter_values(raw):
    values = {}
    for name, value in raw.items():
        try:
            if value.startswith("(") and "\n" in value:
                values[name] = numeric_values(value, float, 1_000_000)
            else:
                values[name] = float(parameter_text(value))
        except ValueError:
            values[name] = parameter_text(value)
    return values


def bind_acquisition_registers(parameters, raw):
    for register, prefix, factor, offset in (
        ("D", "d", 1.0, 0), ("P", "p", 1e-6, 0), ("L", "l", 1.0, 0),
        ("IN", "in", 1.0, 0), ("INP", "inp", 1e-6, 0), ("CNST", "cnst", 1.0, 0),
        ("PCPD", "pcpd", 1e-6, 0), ("INF", "inf", 1e-6, 1),
        ("GPX", "gpx", 1.0, 0), ("GPY", "gpy", 1.0, 0), ("GPZ", "gpz", 1.0, 0), ("PHCOR", "phcor", 1.0, 0),
        ("PLW", "plw", 1.0, 0), ("SPW", "spw", 1.0, 0), ("SPOFFS", "spoffs", 1.0, 0),
        ("ACQ_gradient_amplitude", "g", 1.0, 0),
    ):
        values = parameters.get(register)
        if isinstance(values, list):
            header = INDEXED_ARRAY_HEADER.match(raw.get(register, ""))
            start = offset + (int(header[1]) if header else 0)
            for index, value in enumerate(values, start):
                parameters.setdefault(f"{prefix}{index}", value * factor)
    for name in tuple(parameters):
        if re.fullmatch(r"TD[0-8]?|(?:BF|SFO)[1-8]|NS|DS|NBL[1-8]?|DECIM|GRPDLY|MASR|MASRATE|SPINCNT", name):
            parameters.setdefault(name.casefold(), parameters[name])
        if re.fullmatch(r"PCPD[1-8]", name) and isinstance(parameters[name], (int, float)):
            parameters[name.casefold()] = parameters[name] * 1e-6
    for name, value in topspin_receiver_times(parameters).items():
        if value is not None:
            parameters.setdefault(name, value)
        if name in parameters:
            parameters.setdefault(f"{name}1", parameters[name])


def read_counter_list(filename, directories):
    if not filename or filename in {".", ".."} or Path(filename).name != filename:
        return []
    for folder in directories:
        path = folder / filename
        if path.is_file():
            try:
                lines = path.read_text(errors="replace").splitlines()
                return numeric_values("\n".join(line.partition(";")[0] for line in lines), int, 1_000_000)
            except (OSError, ValueError):
                return []
    return []


def evaluate_program(records, raw, source, *, gradient_ramp_us=None, pre_scan_delay_us=None,
                     counter_list_directories=(), gradient_directories=(), nus_schedule=(), timed_list_roots=(),
                     topspin=False):
    import numpy as np

    # ParaVision uses comment concatenation in its receiver macros.
    # Standard cpp expands those comments into whitespace. Normalize the
    # tokens after subroutine expansion so job arguments have been substituted.
    list_names = {match[1].casefold() for record in records if (match := LIST_DECLARATION.match(record["text"]))}

    def join_list_token(match):
        symbol = match[1] + match[2]
        return symbol if symbol.casefold() in list_names else match[0]

    normalized_records = []
    setup_module = False
    for index, record in enumerate(combine_rf_groups(combine_list_initializers(records))):
        for statement in relation_records(record, index):
            if marker := SETUP_MODULE.match(statement["text"].lstrip()):
                setup_module = marker[1].casefold() == "begin"
            code, separator, comment = statement["text"].partition(";")
            if setup_module and SETUP_RETURN.fullmatch(code.strip()):
                # The scanner repeats this block indefinitely. Preview one pass.
                normalized_records.append({**statement, "text": "exit", "source_text": statement["text"],
                                           "setup_cycle_end": True})
                continue
            joined = SPLIT_LIST_TOKEN.sub(join_list_token, RECEIVER_JOB_TOKEN.sub(r"\1\2", code))
            normalized_records.append(statement if joined == code else {**statement, "text": joined + separator + comment})
    records = list(scan_tag_commands(normalized_records, raw))

    parameters = parameter_values(raw)
    parameters.update(receiver_numeric_fields(raw))
    dimensions = {name: tuple(int(extent) for extent in header[1].split(","))
                  for name, value in raw.items() if isinstance(parameters.get(name), list)
                  and (header := ARRAY_HEADER.match(value))}
    parameters.setdefault("ACQ_scan_type", "Scan_Experiment")
    dimension = re.fullmatch(r"([123])D", str(parameters.get("PVM_SpatDimEnum", "")), re.I)
    if dimension:
        parameters.setdefault("PVM_SpatDim", int(dimension[1]))
    bind_acquisition_registers(parameters, raw)
    prescan = parameters.get("DE")
    # ParaVision can save DE=0 even though the compiler uses the station delay.
    if ((not isinstance(prescan, (int, float)) or (not topspin and prescan == 0))
            and isinstance(pre_scan_delay_us, (int, float))
            and math.isfinite(pre_scan_delay_us) and pre_scan_delay_us >= 0):
        prescan = pre_scan_delay_us
    if isinstance(prescan, (int, float)):
        parameters["de"] = prescan * 1e-6
    if topspin:
        for delay in TOPSPIN_PRESCAN_ACTIONS:
            microseconds = parameters.get(delay.upper())
            parameters[delay] = (microseconds * 1e-6
                                 if isinstance(microseconds, (int, float)) and 0 <= microseconds < math.inf
                                 else "unavailable")
    records = expand_topspin_acquisition(expand_topspin_mc(records, parameters, nus_schedule), parameters)
    records, gradient_scalars = prepare_topspin_gradients(records, raw, parameters, gradient_directories, topspin=topspin)
    delays, delay_lists, pulse_lists, frequencies = {}, {}, {}, {}
    power_lists = {}
    receiver_gain_lists = {}
    frequency_program_lists = {}
    delay_relation_lists = {}
    initial_timing = {}
    counter_lists = {}

    def bind_counter_list(name, values):
        if not values or not all(math.isfinite(value) and value == int(value) for value in values):
            return
        entries = tuple(map(int, values))
        parameters.update({name: entries[0], f"{name}.entries": entries, f"{name}.idx": 0,
                           f"{name}.len": len(entries), f"{name}.max": max(entries)})
        counter_lists[name] = entries

    gradient_vectors = set()
    shim_vector_widths = {}
    setup_zero = set()
    uses_polarity_list = False
    delay_updates = set()
    for record in records:
        code = record["text"].partition(";")[0].strip()
        if gradient := GRADIENT_EXPRESSION.search(code):
            options = {part.strip().casefold() for part in (gradient[1] or "").split(",")}
            if "shims" not in options:
                # Dataset-backed XYZ vectors can be used without a list declaration.
                for name in VECTOR_USE.findall(gradient[2]):
                    shape = dimensions.get(name, ())
                    values = parameters.get(name)
                    if (len(shape) in (1, 2) and shape[-1] == 3
                            and isinstance(values, list) and math.prod(shape) == len(values)):
                        gradient_vectors.add(name)
        if directive := SETUP_ZERO_GRADIENTS.fullmatch(code):
            setup_zero.update(re.findall(r"\w+", directive[1]))
            continue
        if declaration := SHIM_PARAMETER_LIST.fullmatch(code):
            name, parameter = declaration.groups()
            parameter = parameter or name
            values = parameters.get(parameter)
            if isinstance(values, list) and values:
                shape = dimensions.get(parameter, (len(values),))
                if 1 <= len(shape) <= 2 and math.prod(shape) == len(values) and np.isfinite(values).all():
                    parameters[name] = values
                    shim_vector_widths[name] = shape[-1]
            continue
        uses_polarity_list |= bool(re.search(r"\bplusminus\b", code))
        if declaration := GRADIENT_PARAMETER_LIST.fullmatch(code):
            kind, name = declaration.groups()
            values = parameters.get(name)
            if isinstance(values, list) and values:
                if kind.casefold() == "scalar":
                    gradient_scalars.add(name)
                elif len(values) % 3 == 0:
                    gradient_vectors.add(name)
            continue
        if list_file := COUNTER_LIST_FILE.fullmatch(code):
            name, filename = list_file.groups()
            if filename.startswith("$"):
                filename = parameter_text(raw.get(filename[1:], ""))
            bind_counter_list(name, read_counter_list(filename, counter_list_directories))
            continue
        reference = LIST_REFERENCE.fullmatch(code)
        if not reference:
            file_list = TIMED_LIST_FILE.fullmatch(code)
            initializer = TIMED_LIST_INITIALIZER.match(code) if code.endswith("}") else None
            if initializer and initializer[2].casefold() == "phase":
                continue
            if file_list or initializer:
                if file_list:
                    kind, name, filename = file_list.groups()
                    tokens = timed_list_tokens(kind.casefold(), filename, raw, timed_list_roots)
                else:
                    _, kind, name = initializer.groups()
                    tokens = list_tokens(code[initializer.end():-1])
                if kind.casefold() == "delay":
                    if values := delay_values(tokens):
                        delay_lists[name.casefold()] = values
                        delay_relation_lists[name] = values
                elif kind.casefold() == "pulse":
                    pulse_lists[name] = delay_values(tokens, default_unit="u")
                elif kind.casefold() == "power":
                    power_lists[name] = power_values(tokens)
                elif kind.casefold() == "receivergain":
                    receiver_gain_lists[name] = receiver_gain_values(tokens)
                elif values := frequency_values(tokens):
                    frequency_program_lists[name] = values
                continue
            scale = DELAY_SCALE.fullmatch(code)
            if update := scale or DELAY_COMPENSATION.fullmatch(code):
                name = update[1].casefold()
                location = record["source_path"], record["line"], code
                if name in delays and location not in delay_updates:
                    if scale:
                        factor = float(update[3])
                        if update[2] == "*":
                            delays[name] *= factor
                        elif factor:
                            delays[name] /= factor
                    elif "de" in parameters:
                        delays[name] = max(0.0, delays[name] - parameters["de"])
                    else:
                        del delays[name]
                    if name in delays:
                        parameters[update[1]] = delays[name]
                    else:
                        parameters.pop(update[1], None)
                    delay_updates.add(location)
            if constants := NUMERIC_LIST_CONSTANTS.fullmatch(code):
                kind, name, values = constants.groups()
                kind = kind.casefold()
                try:
                    entries = numeric_values(values.replace(",", " "), float, 1_000_000)
                    if kind == "loopcounter":
                        bind_counter_list(name, entries)
                    elif kind == "grad_vector":
                        if entries and len(entries) % 3 == 0:
                            parameters[name] = entries
                            gradient_vectors.add(name)
                    else:
                        parameters[name] = entries
                        if kind != "grad_shape":
                            gradient_scalars.add(name)
                except ValueError:
                    pass
            continue
        kind, name, unit, parameter, index, field = reference.groups()
        kind = kind.casefold()
        if unit and "power" not in kind:
            continue
        value = parameters.get(f"{parameter}.{field}" if field else parameter)
        if index is not None:
            index = int(index)
            shape = dimensions.get(parameter, ())
            if kind.startswith("list") and not field and len(shape) > 1:
                # PARX stores the first index contiguously. An indexed
                # list fixes that index and advances through the remaining axes.
                value = (value[index::shape[0]] if isinstance(value, list) and index < shape[0]
                         and len(value) == math.prod(shape) else None)
            else:
                value = value[index] if isinstance(value, list) and index < len(value) else None
        if kind in ("delay", "pulse") and isinstance(value, (int, float)):
            seconds = value * (1e-6 if kind == "pulse" else 1)
            delays[name.casefold()] = seconds
            initial_timing[name] = seconds
            parameters[name] = seconds
        elif "delay" in kind and isinstance(value, list) and value:
            delay_lists[name.casefold()] = value
            delay_relation_lists[name] = value
        elif "pulse" in kind:
            pulse_lists[name] = ([sample * 1e-6 for sample in value]
                                 if isinstance(value, list) and all(0 <= sample < math.inf for sample in value) else [])
        elif "power" in kind:
            values = value if isinstance(value, list) else ()
            power_lists[name] = power_values((unit or "Watt", *values))
        elif "frequency" in kind and isinstance(value, list):
            frequencies[name.casefold()] = np.asarray(value, dtype=float)
        elif "loopcounter" in kind and isinstance(value, (list, int, float)):
            bind_counter_list(name, value if isinstance(value, list) else [value])
        elif "grad_" in kind and isinstance(value, (list, float, int)):
            parameters[name] = value
            if "grad_scalar" in kind:
                gradient_scalars.add(name)
            if "grad_vector" in kind and isinstance(value, list) and value and len(value) % 3 == 0:
                gradient_vectors.add(name)
    if uses_polarity_list:
        parameters.setdefault("plusminus", [1., -1.])
        gradient_scalars.add("plusminus")
    if parameters["ACQ_scan_type"] in ("Setup_Experiment", 2) and parameters.get("ACQ_SetupDim", 1) == 1:
        for name in setup_zero:
            values = parameters.get(name)
            if isinstance(values, list):
                parameters[name] = [0.] * len(values)
            elif isinstance(values, (int, float)):
                parameters[name] = 0.
    # ParaVision stores each logical axis as a column of the logical-to-magnet transform.
    for name in ("ACQ_GradientMatrix", "ACQ_grad_matrix"):
        values = parameters.get(name)
        if isinstance(values, list) and values and len(values) % 9 == 0 and np.isfinite(values).all():
            parameters["grad_matrix"] = np.asarray(values).reshape(-1, 3, 3).transpose(0, 2, 1).tolist()
            break
    timed_relation_lists = {**delay_relation_lists, **{name: values for name, values in pulse_lists.items() if values},
                            **{name: values for name, (_, values) in power_lists.items() if values},
                            **{name: values for name, values in receiver_gain_lists.items() if values},
                            **relation_frequency_lists(records, frequency_program_lists, parameters)}
    for name, entries in timed_relation_lists.items():
        parameters.update({f"{name}.entries": entries, f"{name}.len": len(entries)})
        if all(value is not None for value in entries):
            parameters[f"{name}.max"] = max(entries)
    delay_names = [*delays, *delay_lists]
    if topspin:
        delay_names.extend(TOPSPIN_PRESCAN_ACTIONS)
    delay_names.extend(name for name in parameters if re.fullmatch(r"(?:dw(?:ov)?|aq)[1-8]?", name))
    delay_names.extend(name for name in parameters if name.startswith(TOPSPIN_AQ_TOKEN))
    cpd_names = cpd_program_names(raw)
    cpd_sources = cpd_program_sources(cpd_names.values(), timed_list_roots)
    cpd_frequencies = {}
    if cpd_sources:
        for index in range(1, 9):
            field = f"FQ{index}LIST"
            if field in raw and (table := frequency_values(timed_list_tokens("frequency", f"${field}", raw, timed_list_roots))):
                cpd_frequencies[f"fq{index}"] = table
    saved_shape_names = cpd_shape_names(raw) if topspin or cpd_sources else {}
    structure = dict(source=source, records=records, parameters=parameters, parameter_dimensions=dimensions,
                     compiled_delays=delays,
                     initial_timing=initial_timing,
                     compiled_delay_lists=delay_lists, delay_names=delay_names,
                     compiled_pulse_lists={name.casefold(): values for name, values in pulse_lists.items()},
                     power_program_lists={name.casefold(): power for name, power in power_lists.items()},
                     receiver_gain_lists={name.casefold(): values for name, values in receiver_gain_lists.items()},
                     loop_counter_lists=counter_lists,
                     variable_loop_counts=any(len(entries) > 1 for entries in counter_lists.values()),
                     frequency_lists_hz=frequencies,
                     frequency_program_lists={name.casefold(): values for name, values in frequency_program_lists.items()},
                     timed_relation_lists=timed_relation_lists,
                     gradient_vector_lists=gradient_vectors, source_program=True, topspin_source=topspin,
                     gradient_scalar_lists=gradient_scalars,
                     shim_vector_widths=shim_vector_widths,
                     receiver_jobs=receiver_jobs(raw),
                     receiver_job_table_present="ACQ_jobs" in raw or "ACQ_jobs_size" in raw,
                     cpd_program_names=cpd_names,
                     cpd_program_sources=cpd_sources, cpd_frequency_lists=cpd_frequencies,
                     cpd_shape_names=saved_shape_names if cpd_sources else {},
                     topspin_rf_shape_names=saved_shape_names if topspin else {},
                     rf_phase_lists=phase_tables(records, parameters, raw, timed_list_roots))
    for time, unit, origin in ((parameters.get("PVM_RampTime"), 1e-3, "PVM_RampTime"),
                               (gradient_ramp_us, 1e-6, "scanner RAMPTM")):
        if isinstance(time, (int, float)) and math.isfinite(time) and time > 0:
            structure["gradient_ramp_durations"] = [time * unit] * 3
            structure["gradient_ramp_time_source"] = origin
            break
    # Source programs specify the target and timing. Use linear interpolation
    # for those transitions while retaining explicit gradient shape samples.
    structure["gradient_ramps"] = [[0.0, 1.0]] * 3
    return structure


def read_program_waveform(name, raw, libraries):
    import numpy as np

    try:
        if name.startswith("$") and name[1:] in raw:
            return np.asarray(numeric_values(raw[name[1:]], float, 1_000_000)).reshape(-1, 2)
        if name in {".", ".."} or name != Path(name).name:
            return None
        path = next((directory / name for directory in libraries if (directory / name).is_file()), None)
        if path is not None:
            text = path.read_text(errors="replace")
            entries = re.search(r"^##XYPOINTS[^\n]*\n(.*?)(?=^##|\Z)", text, re.M | re.S)
            if entries is not None:
                return np.loadtxt(entries[1].splitlines(), delimiter=",", comments="$$", ndmin=2)
    except (OSError, ValueError):
        return None
    return None


def add_program_waveforms(structure, tables, waveforms, *, regenerated=(), shape_libraries=()):
    """Bind the simulated RF events to the shape rows selected by the method."""
    import numpy as np

    cpd_names = structure.get("cpd_shape_names", {})
    topspin_names = structure.get("topspin_rf_shape_names", {})
    waveforms = dict(waveforms)
    for name in (set(cpd_names.values()) | set(topspin_names.values())).difference(waveforms):
        if (points := read_program_waveform(name, {}, shape_libraries)) is not None:
            waveforms[name] = points
    samples = {}
    for name, points in waveforms.items():
        array = np.asarray(points, dtype=float)
        if array.ndim == 2 and array.shape[1] == 2 and array.shape[0] and np.isfinite(array).all():
            samples[name] = array[:, 0] / 100, np.mod(array[:, 1], 360)
    structure["cpd_shapes"] = {name: samples[name] for name in set(cpd_names.values()) if name in samples}
    def envelope(row, count, **position):
        name = row["waveform"]
        if name not in samples:
            return None
        amplitude, phase = samples[name]
        return {
            "amplitude": amplitude, "phase": phase, "duration": 0.0, "source_waveform": name,
            "offset_hz": row.get("offset_hz"), "power_watts": row.get("power_watts"),
            "transmit_weights": row.get("transmit_weights"),
            "schedule_size": count, "regenerated": name in regenerated, **position,
        }

    structure["rf_shapes"] = {
        (f"sp{index}", 0): [shape] for index, row in enumerate(tables.get("ACQ_RfShapes", ()))
        if (shape := envelope(row, 1)) is not None
    }
    for selector, name in topspin_names.items():
        if (selector, 0) not in structure["rf_shapes"] and (shape := envelope({"waveform": name}, 1)) is not None:
            structure["rf_shapes"][selector, 0] = [shape]
    schedules = {}
    for record in structure["records"]:
        match = SHAPE_LIST.fullmatch(record["text"].partition(";")[0].strip())
        if not match or not (rows := tables.get(match[2])):
            continue
        schedules[match[1].casefold()] = [
            envelope(row, len(rows), shape_index=index) for index, row in enumerate(rows)
        ]
    structure["rf_shape_schedules"] = schedules


def add_saved_program_waveforms(structure, raw, libraries, regenerated_waveforms=None):
    """Recover RF samples available alongside the saved sequence parameters."""
    tables, waveforms = {}, {}
    table_names = {"ACQ_RfShapes"}
    for record in structure["records"]:
        if match := SHAPE_LIST.fullmatch(record["text"].partition(";")[0].strip()):
            table_names.add(match[2])
    for name in sorted(table_names):
        value = raw.get(name, "")
        rows = list(SAVED_SHAPE_ROW.finditer(value))
        if not (header := ARRAY_HEADER.match(value)) or header[1].strip() != str(len(rows)):
            continue
        try:
            table = [{"waveform": row[1], "power_watts": float(row[2]), "offset_hz": float(row[3])}
                     for row in rows]
        except ValueError:
            continue
        tables[name] = table
        for index, row in enumerate(rows):
            end = rows[index + 1].start() if index + 1 < len(rows) else len(value)
            if not (weights := SAVED_PARALLEL_WEIGHTS.fullmatch(value[row.end():end])):
                continue
            try:
                amplitude, phase = (numeric_values(field, float, 24) for field in weights.groups())
            except ValueError:
                continue
            if len(amplitude) == len(phase) == 24:
                table[index]["transmit_weights"] = [
                    (sgu, scaling, degrees) for sgu, (scaling, degrees) in enumerate(zip(amplitude, phase), 1)
                    if scaling > 0 and math.isfinite(scaling) and math.isfinite(degrees)
                ]
    names = {row["waveform"] for table in tables.values() for row in table if row["waveform"]}
    names.update(structure.get("cpd_shape_names", {}).values())
    names.update(structure.get("topspin_rf_shape_names", {}).values())
    for name in names:
        if (samples := read_program_waveform(name, raw, libraries)) is not None:
            waveforms[name] = samples
    # Match the saved shape table by name. Its recorded power and offset stay in use.
    regenerated_waveforms = regenerated_waveforms or {}
    regenerated = names.intersection(regenerated_waveforms).difference(waveforms)
    waveforms.update((name, regenerated_waveforms[name]) for name in regenerated)
    add_program_waveforms(structure, tables, waveforms, regenerated=regenerated)
