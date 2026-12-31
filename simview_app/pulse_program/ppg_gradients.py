"""Resolve programmed PPG gradients from method and acquisition parameters."""

import ast
from collections import ChainMap
from functools import lru_cache
import operator
from pathlib import Path
import re

import numpy as np

from .ppg_expressions import OPERATIONS
from .ppg_jcamp import INDEXED_ARRAY_HEADER, numeric_values
from .ppg_loops import ASSIGNMENT, CARRIER_DURATION, SHIM_RAMP, gradient_duration_option
from .ppg_rf import GLOBAL_ALIGNMENT, RF_GROUP
from .ppg_timed_lists import NUMBER, advance_pointer

SHAPED_GRADIENT = re.compile(r"\bgrad_shape\s*(?:<\s*([^<>]*)\s*>)?\s*\{([^}]*)\}", re.I)
GRADIENT_EXPRESSION = re.compile(r"\bgrad_(?:shape|ramp)\s*(?:<\s*([^<>]*)\s*>)?\s*\{([^}]*)\}", re.I)
GRADIENT_POINT = re.compile(r"\bgrad_(?:ramp|shape|off)\b", re.IGNORECASE)
POLARITY_LIST = re.compile(r"\bplusminus\b", re.IGNORECASE)
GRADIENT_COMMAND = re.compile(
    r"\b(grad_(?:ramp|shape|off)|groff)\b(?:\s*<([^>]+)>)?(?:\s*\{([^}]*)\})?", re.I,
)
BARE_TRANSITION = re.compile(r"^(?:\w+\s*,\s*)?(?:grad_ramp|grad_off|groff)\b", re.I)
LIST_OPERATION = re.compile(r"\b(\w+)\s*\.\s*(inc|dec|res|store|restore)\b", re.I)
VECTOR_USE = re.compile(r"\b([A-Za-z_]\w*)\s*\[\s*\]")
GRADIENT_LIST_FILE = re.compile(r"define\s+list\s*<\s*(gradient|grad_scalar|grad_shape)\s*>\s+(\w+)\s*=\s*<\s*([^<>]+?)\s*>", re.I)
GAUSSIAN = re.compile(r"\bgauss\d+(?:\.\d+)?\b", re.I)
GRADIENT_FUNCTION_LIST = re.compile(
    rf"define\s+list\s*<\s*grad_(scalar|shape)\s*,\s*(\d{{1,7}})\s*>\s+({GAUSSIAN.pattern}|\w+)", re.I,
)
TOPSPIN_GRADIENT_POINTER = re.compile(r"\b([iz])grad\s+([A-Za-z_]\w*)\b", re.I)
TOPSPIN_GRADIENT = re.compile(
    rf"(?:(\w+)\s*,\s*)?(?:({NUMBER}[nums])p|({CARRIER_DURATION}))\s*:\s*gp(\d+)\s*([*+].*)?", re.I,
)
INLINE_GRADIENT_FUNCTION = re.compile(
    rf"\b({GAUSSIAN.pattern}|__simview_gauss\d+_\d+|sinp?|cos|step|plusm(?:inus)?|r[123]d)"
    rf"\s*\(\s*(\d{{1,7}})\s*\)", re.I,
)
LEGACY_GRADIENT = re.compile(rf"((?:\w+\s*,\s*)?(?:{CARRIER_DURATION}\s+)?)grad\s*\{{([^}}]*)\}}", re.I)
LEGACY_WAVEFORM = re.compile(
    rf"\b([A-Za-z_]\w*)\s*\(\s*({NUMBER}|[A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*|\d+)\s*\)",
)
LEGACY_PHASE_RAMP = re.compile(rf"\b(r([123])d)\s*\(\s*({NUMBER}|[A-Za-z_]\w*)\s*\)", re.I)
TOPSPIN_RECTANGULAR_GRADIENT = re.compile(
    rf"(?:(\w+)\s*,\s*)?(?:({CARRIER_DURATION})\s+)?(?:gron([0-9]|[12][0-9]|3[01])\s*(\*.+)?|groff)",
    re.I,
)
GRADIENT_VALUE_REGISTER = re.compile(r"gp[xyz](?:[0-9]|[12][0-9]|3[01])")


def has_gradient_register_assignments(codes):
    return any((assignment := ASSIGNMENT.fullmatch(code.strip())) and GRADIENT_VALUE_REGISTER.fullmatch(assignment[1])
               for code in codes)


def gradient_function_samples(name, count, *, topspin):
    """Evaluate the documented built-in gradient functions on their native grids."""
    if not 0 < count <= 1_000_000:
        return []
    name = name.casefold()
    if name == "step":
        return np.linspace(0.0, 1.0, count).tolist()
    if GAUSSIAN.fullmatch(name):
        edge = float(name[5:]) / 100
        if not 0 < edge <= 1:
            return []
        positions = np.linspace(-1.0, 1.0, count) if count > 1 else np.zeros(1)
        return np.power(edge, positions ** 2).tolist()
    if name in {"plusm", "plusminus"}:
        return np.resize([1.0, -1.0], count).tolist()
    if topspin and name in {"r1d", "r2d", "r3d"}:
        return np.linspace(-1.0, 1.0, count, endpoint=False).tolist()
    if name in {"sin", "cos"}:
        angles = np.linspace(0.0, np.pi, count, endpoint=False)
    elif name == "sinp":
        angles = np.linspace(0.0 if topspin else np.pi / count, np.pi, count)
    elif name in {"sin90", "cos90"}:
        angles = np.linspace(np.pi / (2 * count), np.pi / 2, count)
    else:
        return []
    return (np.cos(angles) if name.startswith("cos") else np.sin(angles)).tolist()


def read_gradient_table(filename, directories):
    if not filename or filename in {".", ".."} or Path(filename).name != filename:
        return []
    for folder in directories:
        path = folder / filename
        if not path.is_file():
            continue
        try:
            source = path.read_text(errors="replace")
            if not (data := re.search(r"^##XYDATA[^\n]*\n(.*?)(?=^##|\Z)", source, re.M | re.S)):
                return []
            values = numeric_values(data[1], float, 1_000_000)
            count = re.search(r"^##NPOINTS=\s*(\d+)", source, re.M)
            if (count is None or int(count[1]) == len(values)) and np.isfinite(values).all():
                return values
        except (OSError, ValueError):
            return []
    return []


def inline_gradient_key(name, count):
    return f"__simview_gradient_{name}_{count}"


def prepare_topspin_gradients(records, raw, parameters, directories, *, topspin=False):
    """Use JCAMP gradient tables and saved axis amplitudes in the regular shape renderer."""
    names = set()
    prepared = []
    shape_table = raw.get("GPNAM", "")
    waveform_names = re.findall(r"<([^<>]*)>", shape_table)
    first_shape = int(header[1]) if (header := INDEXED_ARRAY_HEADER.match(shape_table)) else 0
    loaded = set()
    inline_lists = {}
    # Decimal truncation levels are part of the TopSpin name but are not valid Python identifiers.
    gaussian_names = {}
    for record in records:
        code = record["text"].partition(";")[0].strip()
        symbols = [name for name, _ in INLINE_GRADIENT_FUNCTION.findall(code)] if topspin else []
        if declaration := GRADIENT_FUNCTION_LIST.fullmatch(code):
            symbols.append(declaration[3])
        for name in symbols:
            if "." in name:
                gaussian_names[name] = "__simview_" + name.replace(".", "_")
    gaussian_functions = {identifier: name for name, identifier in gaussian_names.items()}

    def shape_instruction(gradient):
        _, literal_duration, duration, number, factor = gradient.groups()
        shape = f"__simview_topspin_gp_{number}"
        index = int(number) - first_shape
        if 0 <= index < len(waveform_names) and number not in loaded:
            loaded.add(number)
            if samples := read_gradient_table(waveform_names[index], directories):
                parameters[shape] = samples
        gain = factor or ""
        if topspin:
            for name, count_text in INLINE_GRADIENT_FUNCTION.findall(gain):
                count = int(count_text)
                key = inline_gradient_key(name, count)
                function = gaussian_functions.get(name, name)
                if key not in parameters and (samples := gradient_function_samples(function, count, topspin=True)):
                    parameters[key] = samples
                    inline_lists.setdefault(name, samples)
                    names.add(name)
        components = ", ".join(f"(gp{axis}{number}{gain}) * {shape}()" for axis in "xyz")
        return literal_duration or duration, f"grad_shape<magnet_coord>{{{components}}}"

    def legacy_waveform(match):
        name, gain, extent = match.groups()
        key = f"__simview_legacy_{name}_{extent}"
        if key not in parameters:
            size = int(extent) if extent.isdecimal() else parameters.get(extent)
            samples = parameters.get(name)
            if (isinstance(samples, list) and isinstance(size, (int, float))
                    and 1 <= size <= len(samples) and size == int(size)):
                parameters[key] = samples[:int(size)]
        return f"({gain} * {key}())"

    def legacy_phase_ramp(match):
        symbol, dimension, gain = match.groups()
        name = symbol.casefold()
        # The direct dimension uses TD, followed by TD1 and TD2.
        size = parameters.get({"1": "td", "2": "td1", "3": "td2"}[dimension])
        if (name not in inline_lists and isinstance(size, (int, float))
                and 1 <= size <= 1_000_000 and size == int(size)):
            inline_lists[name] = gradient_function_samples(name, int(size), topspin=True)
            names.add(name)
        return f"({gain} * {name})"

    for record in records:
        code, separator, comment = record["text"].partition(";")
        code = code.strip()
        if gaussian_names and not code.casefold().startswith("define") and '"' not in code:
            normalized = GAUSSIAN.sub(lambda match: gaussian_names.get(match[0], match[0]), code)
            if normalized != code:
                record = {**record, "text": normalized + separator + comment, "source_text": record["text"]}
                code = normalized
        if topspin and '"' not in code:
            normalized = TOPSPIN_GRADIENT_POINTER.sub(
                lambda match: f"{match[2]}.{'inc' if match[1].casefold() == 'i' else 'res'}", code)
            if normalized != code:
                record = {**record, "text": normalized + separator + comment,
                          "source_text": record.get("source_text", record["text"])}
                code = normalized
        if topspin and (rectangular := TOPSPIN_RECTANGULAR_GRADIENT.fullmatch(code)):
            label, duration, number, factor = rectangular.groups()
            prefix = f"{label}, " if label else ""
            instruction = "grad_off<0u>"
            if number is not None:
                components = ", ".join(f"gp{axis}{number}{factor or ''}" for axis in "xyz")
                instruction = f"grad_ramp<magnet_coord,0u>{{{components}}}"
            record = {**record, "text": f"{prefix}{duration or '0u'} {instruction}",
                      "topspin_rectangular_gradient": record["text"]}
        elif table := GRADIENT_LIST_FILE.fullmatch(code):
            kind, name, filename = table.groups()
            if samples := read_gradient_table(filename, directories):
                parameters[name] = samples
                if kind.casefold() != "grad_shape":
                    names.add(name)
        elif function := GRADIENT_FUNCTION_LIST.fullmatch(code):
            kind, count, name = function.groups()
            if samples := gradient_function_samples(name, int(count), topspin=topspin):
                name = gaussian_names.get(name, name)
                parameters[name] = samples
                if kind.casefold() == "scalar":
                    names.add(name)
        elif legacy := LEGACY_GRADIENT.fullmatch(code):
            prefix, body = legacy.groups()
            body = LEGACY_WAVEFORM.sub(legacy_waveform, body)
            if topspin:
                body = LEGACY_PHASE_RAMP.sub(legacy_phase_ramp, body)
            body = body.replace("|", ",")
            record = {**record, "text": f"{prefix}grad_shape{{{body}}}", "source_text": record["text"]}
        elif gradient := TOPSPIN_GRADIENT.fullmatch(code):
            label = gradient[1]
            duration, instruction = shape_instruction(gradient)
            prefix = f"{label}, " if label else ""
            record = {**record, "text": f"{prefix}{duration} {instruction}",
                      "source_text": record["text"]}
            if topspin:
                record["topspin_shaped_gradient"] = True
        elif topspin and re.search(r":\s*gp\d", code, re.I):
            tracks = [(group, gradient) for group in RF_GROUP.finditer(code) if group[3] is None
                      and (gradient := TOPSPIN_GRADIENT.fullmatch(group[2].strip()))]
            if len(tracks) == 1:
                (group, gradient), = tracks
                alignment = group[1] or ((global_alignment := GLOBAL_ALIGNMENT.match(code)) and global_alignment[1])
                duration, instruction = shape_instruction(gradient)
                record = {**record, "rf_track_code": code[:group.start()] + " " + code[group.end():],
                          "parallel_gradient_track": ((alignment or "lalign").casefold(), duration, instruction)}
        prepared.append(record)
    for name, samples in inline_lists.items():
        parameters.setdefault(name, samples)
    return prepared, names


def indexed_parameter(node, parameters, dimensions, evaluate):
    indices = []
    while isinstance(node, ast.Subscript):
        index = float(evaluate(node.slice))
        if not index.is_integer() or index < 0:
            raise ValueError("Invalid gradient parameter index")
        indices.append(int(index))
        node = node.value
    name = ast.unparse(node)
    values = parameters.get(name)
    if not isinstance(values, list):
        raise ValueError("Unresolved gradient parameter")
    shape = dimensions.get(name, (len(values),))
    if len(indices) != len(shape):
        raise ValueError("Gradient parameter needs one index per dimension")
    offset = 0
    for index, extent in zip(reversed(indices), shape, strict=True):
        if index >= extent:
            raise ValueError("Gradient parameter index exceeds its dimension")
        offset = offset * extent + index
    return float(values[offset])


def gradient_binary(node, evaluate):
    apply = OPERATIONS.get(type(node.op))
    if apply is None:
        raise ValueError("Unsupported gradient arithmetic")
    if apply is not operator.mul:
        return apply(evaluate(node.left), evaluate(node.right))
    try:
        left = evaluate(node.left)
    except ValueError:
        right = evaluate(node.right)
        if not (np.any(right) if isinstance(right, np.ndarray) else right):
            return right
        raise
    if not (np.any(left) if isinstance(left, np.ndarray) else left):
        return left
    return left * evaluate(node.right)


def with_gradient_list_indices(records, parameters, names, *, continuation=None):
    """Track list pointers on the executed records before any display grouping."""
    operations = [[match.groups() for match in LIST_OPERATION.finditer(record["text"].partition(";")[0])]
                  for record in records]
    listed = set(names) | {name for row in operations for name, _ in row}
    positions = {name: 0 for name in listed if isinstance(parameters.get(name), list)}
    if continuation is not None:
        positions.update(continuation.get("positions", {}))
    if not positions:
        return records
    saved = positions.copy()
    if continuation is not None:
        saved.update(continuation.get("saved", {}))
    result = []
    for record, changes in zip(records, operations, strict=True):
        indices = record.get("runtime_gradient_indices")
        result.append({**record, "gradient_list_indices": {**positions, **indices} if indices else positions})
        for name, command in changes:
            if name not in positions:
                continue
            command = command.casefold()
            if command != "store":
                positions = positions.copy()  # Previously emitted records retain their positions.
            advance_pointer(positions, saved, name, command)
    if continuation is not None:
        continuation.update(positions=positions, saved=saved)
    return result


@lru_cache(maxsize=512)
def _gradient_sample_nodes(text, b0):
    """Parse the instruction once while leaving all parameter values live."""
    match = (GRADIENT_EXPRESSION if b0 else SHAPED_GRADIENT).search(text.partition(";")[0])
    if not match:
        return None
    qualifiers = {option.strip().casefold() for option in (match[1] or "").split(",")}
    components = match[2].split(",")
    has_b0 = len(components) == 4 and "xyzb0" in qualifiers
    if b0 and not has_b0:
        return None
    if has_b0:
        components = components[3:] if b0 else components[:3]
    vector_expression = not b0 and len(components) == 1 and VECTOR_USE.search(components[0]) is not None
    if not (b0 or vector_expression) and len(components) != 3:
        return None
    if vector_expression:
        # An empty tuple preserves the empty PPG subscript in the Python AST.
        components[0] = VECTOR_USE.sub(r"\1[()]", components[0].strip())
    try:
        return vector_expression, tuple(ast.parse(part.strip(), mode="eval").body for part in components)
    except SyntaxError:
        return None


def gradient_samples(text, parameters, *, dimensions=None, iteration=0, indexed_lists=(), list_indices=None,
                     vector_lists=(), b0=False):
    """Evaluate axis expressions or one vector expression with a sample axis."""
    parsed = _gradient_sample_nodes(text, b0)
    if parsed is None:
        return None
    vector_expression, nodes = parsed
    list_indices = list_indices or {}
    dimensions = dimensions or {}

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return float(node.value)
        if isinstance(node, ast.Name):
            name = node.id
            value = parameters.get(name)
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, list) and value:
                if name in list_indices:
                    return float(value[list_indices[name] % len(value)])
                index = iteration if name in indexed_lists or name.startswith("ACQ_spatial_phase_") else 0
                return float(value[index])
            if name.startswith("ACQ_spatial_phase_"):
                return 0.0
        if isinstance(node, ast.Attribute):
            value = parameters.get(ast.unparse(node))
            if isinstance(value, (int, float)):
                return float(value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if not node.args:
                samples = parameters.get(name)
                if isinstance(samples, list) and samples:
                    return np.asarray(samples, dtype=float)
            elif len(node.args) == 1 and isinstance(count := node.args[0], ast.Constant) and type(count.value) is int:
                entries = parameters.get(inline_gradient_key(name, count.value))
                if entries:
                    return float(entries[list_indices.get(name, 0) % len(entries)])
        if isinstance(node, ast.Subscript):
            if (vector_expression and isinstance(node.value, ast.Name)
                    and isinstance(node.slice, ast.Tuple) and not node.slice.elts):
                name = node.value.id
                values = parameters.get(name)
                if name not in vector_lists or not isinstance(values, list) or not values or len(values) % 3:
                    raise ValueError("Unresolved gradient vector list")
                rows = len(values) // 3
                row = list_indices[name] % rows if name in list_indices else iteration
                if not 0 <= row < rows:
                    raise ValueError("Gradient vector index out of bounds")
                return np.asarray(values[3 * row:3 * row + 3], dtype=float)[:, None]
            return indexed_parameter(node, parameters, dimensions, evaluate)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            return gradient_binary(node, evaluate)
        raise ValueError("Unresolved gradient expression")

    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            if vector_expression:
                value = np.atleast_1d(evaluate(nodes[0]))
                samples = np.broadcast_to(value, (3, value.shape[-1]))
            else:
                values = [np.atleast_1d(evaluate(node)) for node in nodes]
                samples = np.stack(np.broadcast_arrays(*values))
    except (FloatingPointError, IndexError, SyntaxError, ValueError, ZeroDivisionError):
        return None
    return (samples[0] if b0 else samples) if np.isfinite(samples).all() else None


def b0_waveforms(text, parameters, dimensions, indices, lists, pointers):
    shapes = [gradient_samples(text, parameters, dimensions=dimensions, iteration=index,
                               indexed_lists=lists, list_indices=pointers, b0=True) for index in indices]
    if any(shape is None for shape in shapes):
        return None
    if len(shapes) == 1:
        return shapes[0]
    try:
        return np.stack(np.broadcast_arrays(*shapes))
    except ValueError:
        return None


def gradient_matrix(parameters, list_indices, options):
    matrices = parameters.get("grad_matrix")
    options = set(options)
    # xyzb0 adds a B0 component to the active read/phase/slice frame.
    if not matrices or options & {"magnet_coord", "shims"}:
        return None
    index = (list_indices or {}).get("grad_matrix", 0) % len(matrices)
    matrix = np.asarray(matrices[index])
    gram = matrix.T @ matrix
    # A profile or trajectory prescan can mask the inactive columns.
    active = np.diag(gram) > .5
    if active.any() and np.allclose(gram, np.diag(active), atol=1e-5, rtol=0.):
        return matrix
    if parameters.get("PVM_EpiAdjustMode") == 3:
        # Trajectory calibration excites two slices along read and disables phase encoding.
        calibration = np.array(((1., 0., 1.), (0., 0., 0.), (1., 0., 1.)))
        if np.allclose(gram, calibration, atol=1e-5, rtol=0.):
            return matrix
    return None


def _select_fixed_polarity(event: dict) -> None:
    """Keep the initial plusminus entry on axes with a compiled polarity pair."""
    components = event["gradient_components"]
    if len(components) not in {3, 4}:
        return
    axes = [axis for axis, component in enumerate(components[:3]) if POLARITY_LIST.search(component)]
    targets = event.get("compiled_ramped_target")
    if targets is not None:
        event["compiled_ramped_target"] = tuple(
            values[:1] if axis in axes and values.size == 2 and values[0] == -values[1] else values
            for axis, values in enumerate(targets)
        )
    waveform = event.get("compiled_gradient_samples")
    if waveform is not None and waveform.ndim == 3 and waveform.shape[1] == 2:
        # The compiler emits both entries even when no active PPG instruction
        # advances the list. Other axes may independently sweep a list.
        fixed_axes = [axis for axis in axes if np.array_equal(waveform[axis, 0], -waveform[axis, 1])]
        if fixed_axes:
            selected = waveform.copy()
            selected[fixed_axes, 1] = selected[fixed_axes, 0]
            event["compiled_gradient_samples"] = (
                selected[:, 0] if np.array_equal(selected[:, 0], selected[:, 1]) else selected
            )

GRADIENT_CONTROL = re.compile(r"\bgc_control$", re.I)


def gradient_control_blocks(codes):
    """Match each instruction to its innermost parallel gradient controller."""
    owners = {}
    parents = []
    owner = pending = None
    for index, code in enumerate(codes):
        if code == "}" and parents:
            owner = parents.pop()
        if owner is not None:
            owners[index] = owner
        if not code:
            continue
        if code == "{":
            parents.append(owner)
            if pending is not None:
                owner = pending
        pending = index if GRADIENT_CONTROL.search(code) else None
    return owners


def _arguments(text):
    return tuple(part.strip() for part in text.split(",")) if text else ()


class GradientInstructions:
    """Bind the compiled gradient table to one complete or streamed execution window."""

    def __init__(self, records, codes, structure, omitted):
        self.targets = structure.get("ramped_gradient_targets", ())
        self.waveforms = structure.get("sampled_gradient_points", {})
        self.b0_points = structure.get("compiled_b0_points", {})
        self.control_blocks = gradient_control_blocks(codes)
        self.polarity_varies = any(re.search(r"\bplusminus\s*\.(?:inc|dec)\b", code, re.I) for code in codes)
        self.order = 0

        # A legacy grad_ramp can drive the shim controller instead of a gradient.
        parse_shim = lru_cache(maxsize=1024)(SHIM_RAMP.search)
        parse_gradient = lru_cache(maxsize=1024)(GRADIENT_COMMAND.search)
        self.shims = [parse_shim(code) for code in codes]
        self.commands = [None if shim and shim[1].casefold() == "grad_ramp" else parse_gradient(code)
                         for code, shim in zip(codes, self.shims)]

        # EPI commands must consume their table entries before collapsing the
        # readout. Repeated instructions share a point and groff has no entry.
        self.points = {}
        order = {}
        for index, command in enumerate(self.commands):
            if not command or index in omitted or not GRADIENT_POINT.search(codes[index]):
                continue
            if re.match(r"define\b", codes[index], re.I):
                continue
            original = records[index].get("original_record_index", index)
            self.points[index] = order.setdefault(original, len(order))
        if len(order) != len(self.targets):
            self.points.clear()

        self.saved = structure.get("saved_gradient_source", {})
        self.shim_context = self.saved or structure
        self.saved_delays = self.saved.get("compiled_delays", {})
        self.pointers = records
        if self.saved:
            names = set(self.saved["gradient_scalar_lists"]) | self.saved["shim_vector_widths"].keys()
            self.pointers = with_gradient_list_indices(records, self.saved["parameters"], names)

    def attach_shim(self, event, shim, resolve):
        ramp = gradient_duration_option(_arguments(shim[2]))
        duration = resolve(ramp) if ramp else None
        if ramp and duration is None:
            duration = self.saved_delays.get(ramp.casefold())
        expression = shim[3].strip()
        event.update(shim_ramp_token=ramp, shim_ramp_duration=duration, shim_source=expression, shim_vector=None)
        reference = re.fullmatch(r"(\w+)\s*\[\s*\]", expression)
        if not reference:
            return
        name = reference[1]
        width = self.shim_context.get("shim_vector_widths", {}).get(name)
        if not width:
            return
        values = self.shim_context["parameters"][name]
        pointers = event.get("loop_list_indices")
        if pointers is None:
            pointers = self.pointers[event["record_index"]].get("gradient_list_indices", {})
        index = pointers.get(name.casefold(), pointers.get(name, 0))
        row = index % (len(values) // width)
        event.update(shim_source=f"{name}[{row}]", shim_vector=values[row * width:(row + 1) * width])

    def attach_gradient(self, event, record, code, resolve):
        index = event["record_index"]
        command, options, body = self.commands[index].groups()
        command = command.casefold()
        options = _arguments(options)
        event.update(gradient_command=command, gradient_options=options,
                     gradient_components=_arguments(body), gradient_order=self.order)
        self.order += 1
        for key in ("gradient_list_indices", "runtime_gradient_registers"):
            if key in record:
                event[key] = record[key]
        if override := gradient_duration_option(options):
            key = "gradient_shape" if command == "grad_shape" else "gradient_ramp"
            event[f"{key}_token"] = override
            event[f"{key}_duration"] = resolve(override)
        if re.match(r"(?:\w+\s*,\s*)?grad_ramp\b", event["text"], re.I):
            event["duration"] = 0.0
        if original := record.get("topspin_rectangular_gradient"):
            event["text"] = original
        if record.get("topspin_shaped_gradient"):
            event["topspin_shaped_gradient"] = True
        if self.saved:
            event["saved_gradient_indices"] = self.pointers[index].get("gradient_list_indices")
        point = self.points.get(index)
        if point in self.b0_points and "xyzb0" in {option.casefold() for option in options}:
            event["b0_samples"] = self.b0_points[point]
        if point is None:
            return
        if self.targets[point] is not None:
            event["compiled_ramped_target"] = self.targets[point]
        if point in self.waveforms and "grad_shape" in record["text"].lower():
            event["compiled_gradient_samples"] = self.waveforms[point]
        if not self.polarity_varies and POLARITY_LIST.search(code):
            _select_fixed_polarity(event)


class ProgramGradientView:
    """Supply source-derived gradient samples to SimView's existing PPG renderer."""

    def ppg_gradient_tooltip(self, event, axis_index, component, targets, **options):
        text = super().ppg_gradient_tooltip(event, axis_index, component, targets, **options)
        if self.pulseProgramStructure.get("source_program") and event["gradient_command"] in ("grad_ramp", "grad_off"):
            source = (event.get("gradient_ramp_token") or self.pulseProgramStructure.get("gradient_ramp_time_source")
                      or "instruction duration")
            return f"{text}\nRamp model: linear interpolation · {source}"
        return text

    def build_full_ppg_schematic_events(self):
        return self.resolve_ppg_gradient_events(super().build_full_ppg_schematic_events())

    def resolve_ppg_gradient_events(self, events):
        if not self.pulseProgramStructure.get("source_program"):
            saved = self.pulseProgramStructure.get("saved_gradient_source", {})
            for event in events:
                options = {option.casefold() for option in event.get("gradient_options", ())}
                if "xyzb0" not in options or "b0_samples" in event:
                    continue
                command = event["gradient_command"]
                if command == "grad_off":
                    event["b0_samples"] = np.zeros(1)
                elif saved and command in ("grad_shape", "grad_ramp"):
                    samples = b0_waveforms(
                        event["text"], saved["parameters"], saved["parameter_dimensions"],
                        event.get("phase_encode_indices", [0]), event.get("indexed_gradient_lists", ()),
                        event.get("saved_gradient_indices") or event.get("gradient_list_indices"),
                    )
                    event["b0_samples"] = samples.ravel() if command == "grad_ramp" and samples is not None else samples
            return events
        parameters = self.pulseProgramStructure["parameters"]
        dimensions = self.pulseProgramStructure.get("parameter_dimensions")
        vector_lists = self.pulseProgramStructure.get("gradient_vector_lists", ())
        matrices = {}
        matrix_count = len(parameters.get("grad_matrix") or ())
        for event in events:
            if track := event.get("parallel_gradient"):
                registers = track.get("runtime_gradient_registers")
                track["compiled_gradient_samples"] = gradient_samples(
                    track["gradient_instruction"], ChainMap(registers, parameters) if registers else parameters,
                    dimensions=self.pulseProgramStructure.get("parameter_dimensions"),
                    list_indices=track.get("gradient_list_indices"), vector_lists=vector_lists,
                )
            command = event.get("gradient_command")
            if command in ("grad_ramp", "grad_off", "groff") and BARE_TRANSITION.match(event["text"]):
                event.update(duration=0.0, duration_token=None)
            qualifiers = {option.casefold() for option in event.get("gradient_options", ())}
            has_b0 = "xyzb0" in qualifiers
            if command == "grad_off" and has_b0:
                event["b0_samples"] = np.zeros(1)
            if command not in ("grad_ramp", "grad_shape"):
                continue
            indices = event.get("phase_encode_indices", [0])
            lists = event.get("indexed_gradient_lists", ())
            pointers = event.get("gradient_list_indices")
            registers = event.get("runtime_gradient_registers")
            event_parameters = ChainMap(registers, parameters) if registers else parameters
            matrix = mask = None
            if matrix_count and not qualifiers & {"magnet_coord", "shims"}:
                matrix_pointers = event.get("loop_list_indices", pointers)
                index = (matrix_pointers or {}).get("grad_matrix", 0) % matrix_count
                if index not in matrices:
                    matrix = gradient_matrix(parameters, {"grad_matrix": index}, ())
                    matrices[index] = matrix, None if matrix is None else np.abs(matrix) > 1e-12
                matrix, mask = matrices[index]
            if command == "grad_ramp":
                components = event["gradient_components"]
                if has_b0 and len(components) == 4:
                    event["b0_samples"] = np.asarray([
                        self.resolve_ppg_gradient_component(components[3], 0, index, indexed_lists=lists,
                                                            list_indices=pointers, registers=registers) for index in indices
                    ], dtype=float)
                    components = components[:3]
                components = components * 3 if len(components) == 1 else components
                if (matrix is not None or registers or "magnet_coord" in qualifiers) and len(components) == 3:
                    logical = np.asarray([
                        [self.resolve_ppg_gradient_component(component, axis, index, indexed_lists=lists,
                                                             list_indices=pointers, registers=registers) for index in indices]
                        for axis, component in enumerate(components)
                    ], dtype=float)
                    if matrix is not None:
                        # Preserve unresolved components only on the physical axes they affect.
                        if np.isfinite(logical).all():
                            logical = matrix @ logical
                        else:
                            known = matrix @ np.nan_to_num(logical)
                            logical = np.where(mask @ np.isnan(logical), np.nan, known)
                    event["programmed_gradient_targets"] = logical
                continue
            if has_b0:
                event["b0_samples"] = b0_waveforms(event["text"], event_parameters, dimensions, indices, lists, pointers)
            if "compiled_gradient_samples" in event:
                continue
            waveforms = [
                gradient_samples(event["text"], event_parameters, dimensions=dimensions,
                                 iteration=index, indexed_lists=lists,
                                 list_indices=pointers, vector_lists=vector_lists)
                for index in indices
            ]
            if all(waveform is not None for waveform in waveforms):
                if len(waveforms) > 1:
                    try:
                        waveform = np.stack(np.broadcast_arrays(*waveforms), axis=1)
                    except ValueError:
                        continue
                else:
                    waveform = waveforms[0]
                components = event["gradient_components"]
                active = ([bool(np.any(axis)) for axis in waveform] if len(components) == 1 else
                          [component not in {"0", "0.", "0.0"} for component in components[:3]])
                if matrix is not None:
                    waveform = np.einsum("ab,b...->a...", matrix, waveform)
                    active = mask @ active
                event["compiled_gradient_samples"] = waveform
                event["programmed_gradient"] = True
                event["programmed_gradient_axes"] = tuple(active)
        return events

    def render_recorded_ppg_gradient(self, plot, event, left, right, profile, previous, colors, lanes,
                                     *, origin="recorded", sample_positions=None):
        if event.get("programmed_gradient"):
            origin = "programmed"
        return super().render_recorded_ppg_gradient(
            plot, event, left, right, profile, previous, colors, lanes,
            origin=origin, sample_positions=sample_positions,
        )

    def build_ppg_epi_readout(self, records, start_index, job, delay_aliases, loop_aliases):
        result = super().build_ppg_epi_readout(records, start_index, job, delay_aliases, loop_aliases)
        if result is None or result[1] is not None or not self.pulseProgramStructure.get("source_program"):
            return result
        from .ppg_loops import resolve_loop_count
        from utils.simUtilsBrkr import build_compiled_epi_waveform

        end_index, _ = result
        block = records[start_index:end_index + 1]
        parameters = self.pulseProgramStructure["parameters"]
        codes = [record["text"].partition(";")[0] for record in block]
        shaped = [(record, code) for record, code in zip(block, codes, strict=True) if SHAPED_GRADIENT.search(code)]
        symbols = set(re.findall(r"\b\w+\b", "\n".join(code for _, code in shaped)))
        advanced = set(re.findall(r"\b(\w+)\s*\.(?:inc|dec)\b", "\n".join(codes), re.I))
        # SimView's combined readout repeats one sample block. Use individual
        # events when the program advances a varying waveform factor.
        if any(isinstance(values := parameters.get(name), list) and len(set(values)) > 1
               for name in advanced & symbols):
            return result
        waveforms = []
        b0 = []
        for record, code in shaped:
            if record.get("runtime_gradient_registers"):
                return result
            pointers = record.get("gradient_list_indices")
            waveform = gradient_samples(
                code, parameters, dimensions=self.pulseProgramStructure.get("parameter_dimensions"),
                list_indices=pointers, vector_lists=self.pulseProgramStructure.get("gradient_vector_lists", ()),
            )
            if waveform is None:
                return result
            qualifiers = (SHAPED_GRADIENT.search(code)[1] or "").split(",")
            matrix = gradient_matrix(parameters, record.get("loop_list_indices", pointers),
                                     (qualifier.strip().casefold() for qualifier in qualifiers))
            waveforms.append(waveform if matrix is None else matrix @ waveform)
            b0.append(gradient_samples(
                code, parameters, dimensions=self.pulseProgramStructure.get("parameter_dimensions"),
                list_indices=pointers, b0=True,
            ))
        if not waveforms:
            return result
        if all(samples is not None and samples.size in (1, xyz.shape[-1]) for samples, xyz in zip(b0, waveforms, strict=True)):
            waveforms = [
                np.vstack((xyz, np.broadcast_to(samples, (xyz.shape[-1],))))
                for xyz, samples in zip(waveforms, b0, strict=True)
            ]
        structure = {**self.pulseProgramStructure, "gradient_vectors": waveforms}
        waveform = build_compiled_epi_waveform(structure, block)
        if waveform is None:
            return result
        loop = next((match[1] for item in block
                     if (match := re.fullmatch(r"loop\s+(\w+)", item["text"].partition(";")[0].strip(), re.I))), None)
        record = records[start_index]
        return end_index, {
            **waveform, "kind": "epi_readout", "source": record["source"], "line": record["line"],
            "text": record["text"], "start": 0.0,
            "count": resolve_loop_count(loop, structure, loop_aliases) if loop else None,
        }
