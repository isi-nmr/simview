"""Read transmit phase programs and follow their pointers in an executed PPG."""

import math
import re

from .ppg_acquisition import (
    ADC_SETUP_PHASE, TOPSPIN_DIRECT_PHASE, TOPSPIN_PHASE_EXPRESSION, TOPSPIN_PHASE_TERM, TOPSPIN_PULSE_PHASE,
    receiver_reference_symbol, topspin_receiver_channel,
)
from .ppg_timed_lists import SCALAR_EXPRESSION, timed_list_tokens

PHASE_PROGRAM = re.compile(r"(ph\d+)\s*=\s*(.*)", re.I)
PHASE_CONTINUATION = re.compile(r"[\s\d.+\-eE{}*^]+")
PHASE_LIST = re.compile(r"define\s+list\s*<\s*phase\s*>\s+(\w+)\s*=\s*\{([^}]*)\}", re.I)
PHASE_LIST_FILE = re.compile(r"define\s+list\s*<\s*phase\s*>\s+(\w+)\s*=\s*<\s*([^<>]+?)\s*>", re.I)
PHASE_GROUP = re.compile(rf"\(\s*([^\s():]+)(?::sp\w+)?\s+({TOPSPIN_PULSE_PHASE})(:r)?\s*\)\s*:\s*f([1-8])\b", re.I)
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
PHASE_TOKEN = re.compile(rf"{NUMBER}|[{{}}*^]")
MAX_PHASE_ENTRIES = 1_000_000
POINTER_OPERATION = re.compile(
    r"\b(?:(?P<legacy>[idr])pp(?P<register>\d+|all)\b"
    r"|(?P<name>\w+)\s*\.\s*(?P<operation>inc|dec|res|store|restore)\b"
    r"|(?P<caret>\w+)\s*\^)", re.I,
)


def phase_program_degrees(text):
    """Expand TopSpin integer and floating point phase tables in degrees."""
    header = re.match(r"\(\s*(\d+|float\s*,\s*" + NUMBER + r")\s*\)\s*", text, re.I)
    divisor = 4
    if header:
        mode = header[1]
        divisor = 360 if "," in mode else int(mode)
        text = text[header.end():]
    if not 1 <= divisor <= 65536:
        raise ValueError("Invalid phase divisor")
    tokens = PHASE_TOKEN.findall(text)
    if "".join(tokens) != re.sub(r"\s+", "", text):
        raise ValueError("Unsupported phase program expression")

    position = 0

    def append(target, values, copies=1, shift=0.0):
        if copies < 0 or len(target) + len(values) * copies > MAX_PHASE_ENTRIES:
            raise ValueError("Invalid phase table repetition")
        target.extend([(value + shift) % divisor for value in values] * copies)

    def parse_group(nested=False):
        nonlocal position
        result = []
        while position < len(tokens):
            token = tokens[position]
            position += 1
            if token == "}" and nested:
                return result
            if token == "{":
                group = parse_group(nested=True)
                if not group:
                    raise ValueError("Empty phase group")
                append(result, group)
                while position < len(tokens) and tokens[position] in ("*", "^"):
                    operation = tokens[position]
                    position += 1
                    if position == len(tokens):
                        raise ValueError("Expected phase group multiplier")
                    amount = int(tokens[position])
                    position += 1
                    if operation == "*":
                        append(result, group, copies=amount - 1)
                    else:
                        append(result, group, shift=amount % divisor)
            else:
                value = float(token)
                if not math.isfinite(value):
                    raise ValueError("Nonfinite phase value")
                append(result, [value])
        if nested:
            raise ValueError("Unclosed phase group")
        return result

    return [phase * (360.0 / divisor) for phase in parse_group()]


def phase_tables(records, parameters, raw=None, list_roots=()):
    """Read legacy phase registers and phase lists bound to method arrays."""
    tables = {}
    pending = None

    def save(name, lines):
        try:
            if phases := phase_program_degrees(" ".join(lines)):
                tables[(name.casefold(), 0)] = phases
        except (ValueError, RecursionError):
            pass

    for record in records:
        code = record["text"].partition(";")[0].strip()
        if not code:
            continue
        if pending:
            if PHASE_CONTINUATION.fullmatch(code):
                pending[1].append(code)
                continue
            save(*pending)
            pending = None
        if definition := PHASE_PROGRAM.fullmatch(code):
            pending = definition[1], [definition[2]]
        elif definition := PHASE_LIST.fullmatch(code):
            body = definition[2].strip()
            reference = re.fullmatch(r"\$(\w+)(?:\[(\d+)\])?", body)
            if reference:
                values = parameters.get(reference[1])
                if isinstance(values, list) and reference[2] is not None:
                    index = int(reference[2])
                    values = values[index:index + 1]
            else:
                try:
                    values = [float(value) for value in body.replace(",", " ").split()]
                except ValueError:
                    continue
            if isinstance(values, list) and values and all(math.isfinite(value) for value in values):
                tables[(definition[1].casefold(), 0)] = [value % 360.0 for value in values]
        elif definition := PHASE_LIST_FILE.fullmatch(code):
            try:
                values = [float(token) for token in timed_list_tokens("phase", definition[2], raw or {}, list_roots)]
            except ValueError:
                continue
            if values and all(map(math.isfinite, values)):
                tables[(definition[1].casefold(), 0)] = [value % 360 for value in values]
    if pending:
        save(*pending)
    return tables


def phase_pointer_changes(code, legacy_registers):
    for token in POINTER_OPERATION.finditer(code.casefold()):
        operation = token["operation"]
        names = (token["name"],)
        if token["legacy"]:
            operation = {"i": "inc", "d": "dec", "r": "res"}[token["legacy"]]
            names = legacy_registers if token["register"] == "all" else (f"ph{token['register']}",)
        elif token["caret"]:
            operation, names = "inc", (token["caret"],)
        for name in names:
            yield name, operation


PHASE_EXPRESSION = re.compile(TOPSPIN_PHASE_EXPRESSION, re.I)
PHASE_OFFSET = re.compile(rf"([+-])\s*({TOPSPIN_PHASE_TERM})", re.I)
DIRECT_PHASE = re.compile(rf"\b{TOPSPIN_DIRECT_PHASE}", re.I)
PHASE_ARITHMETIC = re.compile(rf"(?<!\S)([idr])p(\d+)(?:\s*\*\s*(\d+)|\s*([+-])\s*({SCALAR_EXPRESSION}))?(?=\s|$)", re.I)


def phase_program_increments(codes):
    increments = {}
    for code in codes:
        if named := PHASE_LIST.fullmatch(code) or PHASE_LIST_FILE.fullmatch(code):
            increments[named[1].casefold()] = 360 / 65536
            continue
        if not (definition := PHASE_PROGRAM.fullmatch(code)):
            continue
        if base := re.match(r"\(\s*(\d+)\s*\)", definition[2]):
            divisor = int(base[1])
            if divisor > 0:
                increments[definition[1].casefold()] = 360 / divisor
        elif floating := re.match(rf"\(\s*float\s*,\s*({NUMBER})\s*\)", definition[2], re.I):
            step = float(floating[1])
            if math.isfinite(step):
                increments[definition[1].casefold()] = step
    return increments


def direct_phase_key(expression):
    return re.sub(r"\s+", "", expression).casefold()


def apply_phase_pointer_change(name, operation, reset_offset, cursors, saved):
    if operation == "inc":
        cursors[name] += 1
    elif operation == "dec":
        cursors[name] -= 1
    elif operation == "res":
        cursors[name] = reset_offset
    elif operation == "store":
        saved[name] = cursors[name]
    else:
        cursors[name] = saved[name]


def phase_tables_by_name(tables):
    phases = {}
    for (name, channel), values in tables.items():
        if len(values):
            phases.setdefault(name, {})[channel] = values
    return phases


class PhaseProgramState:
    """The phase pointers, offsets and direct overrides of one controller."""

    def __init__(self, names):
        self.cursors = dict.fromkeys(names, 0)
        self.saved = self.cursors.copy()
        self.calculated_offsets = {}
        self.increments = {}
        self.overrides = {}
        self._snapshot = None

    def snapshot(self):
        if self._snapshot is None:
            offsets = {**self.calculated_offsets, **{name: (self.calculated_offsets.get(name, 0) + step) % 360
                                                     for name, step in self.increments.items()}}
            self._snapshot = self.cursors.copy(), offsets, self.overrides.copy()
        return self._snapshot

    def calculate(self, name, offset):
        self.calculated_offsets[name] = offset
        self.overrides.pop(name, None)
        self._snapshot = None

    def shift(self, name, step, *, replace=False, clear_calculated=False):
        if clear_calculated:
            self.calculated_offsets.pop(name, None)
        if step is not None:
            self.increments[name] = (step if replace else self.increments.get(name, 0) + step) % 360
        self.overrides.pop(name, None)
        self._snapshot = None

    def override(self, name, degrees):
        self.overrides[name] = degrees
        self._snapshot = None

    def move(self, name, operation, reset_offset):
        apply_phase_pointer_change(name, operation, reset_offset, self.cursors, self.saved)
        self.overrides.pop(name, None)
        self._snapshot = None


def current_phase_entry(symbol, channel, phases, cursors, offsets, overrides, *, aliases=None, direct_values=None):
    def entry(symbol):
        name = aliases.get(symbol, symbol) if aliases else symbol
        candidates = phases.get(name)
        if not candidates:
            return None
        table = candidates.get(channel, candidates.get(0))
        if table is None and len(candidates) == 1:
            table = next(iter(candidates.values()))
        if table is None:
            return None
        position = cursors.get(name, 0) % len(table)
        phase = overrides.get(name, (table[position] + offsets.get(name, 0)) % 360)
        return phase, position + 1, len(table)

    if not symbol:
        return None
    symbol = symbol.casefold().strip().removesuffix("^").rstrip()
    if direct := DIRECT_PHASE.fullmatch(symbol):
        phase = (direct_values or {}).get(direct_phase_key(direct[1]))
        return (phase, 1, 1) if phase is not None else None
    if not PHASE_EXPRESSION.fullmatch(symbol):
        return entry(symbol)
    first = re.match(r"ph\d+", symbol)[0]
    initial = entry(first)
    if initial is None:
        return None
    degrees, position, size = initial
    for sign, target in PHASE_OFFSET.findall(symbol[len(first):]):
        if target.startswith("ph"):
            component = entry(target)
            if component is None:
                return None
            offset = component[0]
        else:
            offset = float(target)
            if not math.isfinite(offset):
                return None
        degrees += offset if sign == "+" else -offset
    return degrees % 360, position, size


def phase_offset(parameters, name):
    value = parameters.get(name)
    return value if isinstance(value, (int, float)) and math.isfinite(value) else 0.0


def phase_correction(symbol, parameters, *, default=0.0):
    register = re.fullmatch(r"ph(\d+):r", symbol or "")
    return phase_offset(parameters, f"phcor{register[1]}") if register else default


def assign_rf_phases(events, records, tables, *, aliases, parameters, resolve_pulses, continuation=None):
    """Track phase pointers on the displayed instruction stream."""
    phases = phase_tables_by_name(tables)
    cursors = dict.fromkeys(phases, 0)
    if not cursors and not any(record.get("runtime_direct_phases") for record in records):
        return
    saved_cursors = cursors.copy()
    if continuation is not None:
        cursors = continuation.setdefault("cursors", cursors)
        saved_cursors = continuation.setdefault("saved_cursors", saved_cursors)
    legacy_registers = [name for name in cursors if re.fullmatch(r"ph\d+", name)]
    by_record = {event["record_index"]: event for event in events}
    for event in events:
        if event["kind"] not in {"acquisition", "gradient", "epi_readout"}:
            continue
        code = event["text"].partition(";")[0]
        if receiver := ADC_SETUP_PHASE.search(code):
            event["adc_phase_symbol"] = receiver[1].casefold()
            if reference := receiver_reference_symbol(code):
                event["adc_synth_reference_symbol"] = reference

    markers = []
    packed_end = -1
    for index, record in enumerate(records):
        offsets = record.get("runtime_phase_offsets", {})
        overrides = record.get("runtime_phase_overrides", {})
        channel_programs = record.get("runtime_channel_phase_programs", {})
        if (positions := record.get("loop_list_indices")) is not None:
            for name in cursors:
                cursors[name] = positions.get(name, cursors[name])
            saved_cursors.update(record.get("saved_phase_indices", {}))
        event = by_record.get(index)
        if event and event["kind"] == "epi_readout":
            packed_end = event["end_record_index"]
        if resolve_pulses and event and event["kind"] == "rf":
            for pulse in event.get("rf_pulses", (event,)):
                symbol = pulse.get("rf_phase")
                channel = pulse["rf_channel"]
                inputs = channel_programs.get(channel, (cursors, offsets, overrides))
                entry = current_phase_entry(symbol.removesuffix(":r") if symbol else None,
                                            channel, phases, *inputs, aliases=aliases,
                                            direct_values=record.get("runtime_direct_phases"))
                if not symbol and (inherited := record.get("runtime_channel_phases", {}).get(channel)):
                    pulse["rf_phase"], entry = inherited
                if entry is not None:
                    degrees, position, size = entry
                    correction = phase_correction(symbol, parameters)
                    pulse["programmed_phase_entry"] = ((degrees + correction) % 360, position, size)
        if event and (latched_phase := record.get("runtime_receiver_cycle_phase")):
            event["adc_cycle_phase"] = event["adc_setup_phase"] = latched_phase
        elif event:
            if reference := event.get("adc_synth_reference_symbol"):
                entry = current_phase_entry(reference, 0, phases, cursors, offsets, overrides, aliases=aliases)
                event["adc_synth_reference"] = reference, entry[0] if entry is not None else None
            go_phases = record.get("topspin_go_phases", ())
            receiver_phases = go_phases
            if not receiver_phases and (symbol := event.get("adc_phase_symbol")):
                receiver_phases = (symbol,)
            if receiver_phases:
                channel = topspin_receiver_channel(event["topspin_receiver"]) if channel_programs and event.get("topspin_receiver") else 0
                inputs = channel_programs.get(channel, (cursors, offsets, overrides))
                entries = [current_phase_entry(symbol.removesuffix(":r"), channel, phases, *inputs,
                                               aliases=aliases) for symbol in receiver_phases]
                if all(entry is not None for entry in entries):
                    if event.get("topspin_explicit_adc"):
                        event["adc_cycle_phase"] = receiver_phases[0], entries[0][0]
                    # In the standard go form PH_ref applies when there is no
                    # separate corrected reference program. ph31:r uses PHCOR31.
                    offset = 0.0
                    if go_phases:
                        offset = (phase_correction(go_phases[-1], parameters)
                                  if len(go_phases) == 2 or go_phases[0] == "ph31:r"
                                  else phase_offset(parameters, "PH_ref"))
                    elif reference := record.get("topspin_adc_reference"):
                        if reference_entry := current_phase_entry(reference, channel, phases, *inputs,
                                                                 aliases=aliases):
                            corrected = f"{reference}:r"
                            correction = phase_correction(corrected, parameters, default=phase_offset(parameters, "PH_ref"))
                            offset = reference_entry[0] + correction
                            receiver_phases = (*receiver_phases, corrected)
                    event["adc_setup_phase"] = (" ".join(receiver_phases),
                                                (sum(entry[0] for entry in entries) + offset) % 360)
        code = record["text"].partition(";")[0]
        changes = []
        for symbol, operation in phase_pointer_changes(code, legacy_registers):
            name = aliases.get(symbol, symbol)
            if name not in cursors:
                continue
            previous = cursors[name]
            apply_phase_pointer_change(name, operation, record.get("phase_reset_offset", 0), cursors, saved_cursors)
            # The live diagram labels the phase where it is applied to an
            # RF pulse or receiver gate. Pointer updates only affect state.
            if resolve_pulses:
                continue
            for channel, table in phases[name].items():
                before, after = table[previous % len(table)], table[cursors[name] % len(table)]
                if before != after:
                    label = f"{symbol} (NCO {channel})" if len(phases[name]) > 1 else symbol
                    changes.append((label, before, after))
        if not changes or index <= packed_end:
            continue
        if event is None:
            event = {**record, "kind": "phase", "record_index": index, "duration": 0.}
            markers.append(event)
        event["phase_changes"] = changes
    if markers:
        events.extend(markers)
        events.sort(key=lambda event: event["record_index"])


class ProgramPhaseView:
    """Provide per-pulse phase offsets to SimView's existing waveform renderer."""

    def render_ppg_rf_pulse(self, plot, event, left, right, caption, recorded, placeholder_pen, **lanes):
        entry = event.get("programmed_phase_entry")
        if entry is None:
            return super().render_ppg_rf_pulse(plot, event, left, right, caption, recorded, placeholder_pen, **lanes)
        degrees, position, size = entry
        structure = self.pulseProgramStructure
        tables = structure["rf_phase_lists"]
        name = event["rf_phase"]
        canonical = structure.get("rf_phase_aliases", {}).get(name, name)
        structure["rf_phase_lists"] = {(canonical, 0): [degrees]}
        if DIRECT_PHASE.fullmatch(name):
            self.phase_entry_description = "programmed phase"
        else:
            self.phase_entry_description = ("combined phase-cycle entries" if PHASE_OFFSET.search(name)
                                            else f"phase-cycle entry {position} of {size}")
        try:
            return super().render_ppg_rf_pulse(plot, event, left, right, caption, recorded, placeholder_pen, **lanes)
        finally:
            structure["rf_phase_lists"] = tables
            self.phase_entry_description = None

    def phase_tooltip(self, tooltip):
        if tooltip.startswith("RF phase ·") and (description := self.__dict__.get("phase_entry_description")):
            return tooltip.replace("first phase-cycle entry", description).replace(
                "First phase-cycle entry only.", f"{description.capitalize()} only.")
        return tooltip

    def render_schematic_rf_phase(self, plot, x, phase, amplitude, tooltip, pen, **lane):
        super().render_schematic_rf_phase(plot, x, phase, amplitude, self.phase_tooltip(tooltip), pen, **lane)

    def add_schematic_hover_region(self, plot, left, right, bottom, top, tooltip, **options):
        super().add_schematic_hover_region(plot, left, right, bottom, top, self.phase_tooltip(tooltip), **options)
