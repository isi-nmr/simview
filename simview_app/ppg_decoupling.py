"""Continuous-wave and composite decoupling state for pulse-program previews."""

from bisect import bisect_left
from dataclasses import dataclass, replace
import math
from pathlib import Path
import re

from .ppg_jcamp import INDEXED_ARRAY_HEADER, parameter_text
from .ppg_loops import integer_value
from .ppg_timed_lists import DELAY, DELAY_UNITS, NUMBER


COMMAND = r"(?:cpd(?:ngs|ng|hd|s)?\d+|cw|hd|do)"
DIRECT_CONTROL = re.compile(rf"(?<![\w:])({COMMAND})\s*:\s*f([1-8])\b", re.I)
GROUPED_CONTROL = re.compile(rf"\(\s*(?:(\S+)\s+)?({COMMAND})(?:\s+[^()]*)?\)\s*:\s*f([1-8])\b", re.I)
DWELL_CLOCK_COMMAND = r"(?:DWELL_GEN[1-4]?|cpdngs?\d+)(?:\s*:\s*f[1-8])?"
DWELL_CLOCK_ALIAS = re.compile(r"\bDWELL_GEN([1-4])?\b(?:\s*\)?\s*:\s*f([1-8])\b)?", re.I)
DEFAULT_DWELL_CLOCK = re.compile(r"\bcpdngs17\b(?!\s*[:)])", re.I)
CPD_ASSET_DIRS = ("cpd", "cpd.dexam", "cpd.hwt", "cpd.isolids")
CPD_TIME = re.compile(
    rf"(pcpd\d*|[pd]\d+|{NUMBER}(?:[nmu]s?|s)p?)"
    rf"(?:\s*\*\s*({NUMBER}))?(?:\s*:\s*(sp\d+))?(?:\s*:\s*({NUMBER}))?", re.I,
)
CPD_LABEL = re.compile(r"^(?:(\d+)\s+|(\w+)\s*,\s*)")
CPD_LOOP = re.compile(r"lo\s+to\s+(\w+)\s+times\s+(\w+)", re.I)
CPD_JUMP = re.compile(r"jump\s+to\s+(\w+)", re.I)
CPD_BRANCH = re.compile(r"go\s+to\s+(\w+)", re.I)
CPD_BILEVEL = re.compile(r'bilev\s+"\s*(l\d+)\s*=\s*(.+)"', re.I)
CPD_SETTING = re.compile(r"(?<!\S)(pl|fq)\s*=\s*(\S+)", re.I)
CPD_POWER = re.compile(rf"({NUMBER})(?:\[w(?:att)?\])?", re.I)


@dataclass(frozen=True)
class RfControl:
    channel: int
    command: str
    program: str | None
    activation: int = 0
    bilevel_register: tuple[str, int] | None = None

    @property
    def automatic_gate(self):
        return not self.command.startswith("cpdng")


@dataclass(frozen=True)
class CpdPulse:
    duration: float
    phase: float | None
    shape: str | None
    power_watts: float | None = None
    frequency_offset_hz: float | None = None


@dataclass(frozen=True)
class CpdCycle:
    prefix: tuple[CpdPulse, ...]
    repeat: tuple[CpdPulse, ...]


def rf_control_actions(code):
    if '"' in code or code.startswith("#"):
        return ()
    commands = [(match.start(), match[1], match[2]) for match in DIRECT_CONTROL.finditer(code)]
    commands.extend((match.start(), match[2], match[3]) for match in GROUPED_CONTROL.finditer(code))
    commands.extend((match.start(), f"cpdngs{16 + int(match[1] or '1')}", match[2] or match[1] or "1")
                    for match in DWELL_CLOCK_ALIAS.finditer(code))
    commands.extend((match.start(), "cpdngs17", "1") for match in DEFAULT_DWELL_CLOCK.finditer(code))
    return tuple((command.casefold(), int(channel)) for _, command, channel in sorted(commands))


def rf_control_delay(code):
    match = GROUPED_CONTROL.match(re.sub(r"^\w+\s*,\s*", "", code))
    return match[1] if match else None


def cpd_program_names(raw):
    return cpd_named_slots(raw, "CPDPRG", range(1, 33))


def cpd_shape_names(raw):
    return {f"sp{index}": name for index, name in cpd_named_slots(raw, "SPNAM", range(64)).items()}


def cpd_named_slots(raw, field, slots):
    values = raw.get(field, "")
    header = INDEXED_ARRAY_HEADER.match(values)
    start = int(header[1]) if header else 0
    names = {index: name for index, name in enumerate(re.findall(r"<([^<>]*)>", values), start) if name}
    for index in slots:
        if name := parameter_text(raw.get(f"{field}{index}", "")):
            names[index] = name
    return names


def cpd_program_sources(names, roots):
    sources = {}
    for name in set(names):
        if not name or name in {".", ".."} or Path(name).name != name:
            continue
        candidates = (path for root in roots for path in
                      (*(root / kind / name for kind in CPD_ASSET_DIRS), root / name))
        for path in candidates:
            try:
                if path.is_file() and path.stat().st_size <= 256 * 1024:
                    sources[name] = path.read_text(encoding="latin-1")
                    break
            except OSError:
                continue
    return sources


def cpd_timed_instruction(code, parameters, channel):
    match = CPD_TIME.fullmatch(code)
    if not match:
        return None
    token, factor, shape, phase = match.groups()
    token = token.casefold()
    register = re.fullmatch(r"pcpd\d*|[pd]\d+", token)
    if register:
        name = f"pcpd{channel}" if token == "pcpd" else token
        pulse = name.startswith("p")
        duration = parameters.get(name)
    else:
        pulse = token.endswith("p")
        fixed = DELAY.fullmatch(token.removesuffix("p"))
        duration = float(fixed[1]) * DELAY_UNITS[fixed[2][0]]
    if not isinstance(duration, (int, float)):
        return None
    duration *= float(factor) if factor else 1.0
    degrees = float(phase or 0) if pulse else None
    if (not math.isfinite(duration) or duration < 0
            or (degrees is not None and not math.isfinite(degrees))
            or (not pulse and (phase or shape))):
        return None
    return CpdPulse(duration, degrees % 360 if pulse else None, shape.casefold() if shape else None)


def cpd_line_settings(code, parameters, channel, frequency_lists, list_positions):
    settings = {}
    first = len(code)
    previous_end = None
    for match in CPD_SETTING.finditer(code):
        if previous_end is not None and code[previous_end:match.start()].strip():
            return None
        first = min(first, match.start())
        previous_end = match.end()
        key, value = match.groups()
        if key == "pl":
            if re.fullmatch(r"(?:pl|sp)\d+", value):
                watts = parameters.get(f"{value[:2]}w{value[2:]}")
            elif literal := CPD_POWER.fullmatch(value):
                watts = float(literal[1])
            else:
                return None
            settings["power_watts"] = watts if isinstance(watts, (int, float)) and 0 <= watts < math.inf else None
        else:
            if re.fullmatch(r"fq[1-8]", value):
                index = list_positions.get(value, 0)
                list_positions[value] = index + 1
                table = frequency_lists.get(value)
                offset = table.offset_hz(table.values[index], channel, parameters) if table and index < len(table.values) else None
            elif re.fullmatch(r"cnst\d+", value):
                offset = parameters.get(value)
            elif re.fullmatch(NUMBER, value):
                offset = float(value)
            else:
                return None
            settings["frequency_offset_hz"] = offset if isinstance(offset, (int, float)) and math.isfinite(offset) else None
    if previous_end is not None and code[previous_end:].strip():
        return None
    return code[:first].rstrip(), settings


def cpd_code(source):
    for line in source.splitlines():
        if code := line.partition(";")[0].strip().casefold():
            yield code


def cpd_bilevel_relation(source):
    match = CPD_BILEVEL.fullmatch(next(cpd_code(source), ""))
    return match.groups() if match else None


def resolve_cpd_cycle(source, parameters, channel, *, frequency_lists=None, bilevel_register=None):
    """Resolve the timed instructions of a CPD program for one activation."""
    labels = {}
    instructions = []
    list_positions = {}
    for line_number, code in enumerate(cpd_code(source)):
        if line_number == 0 and (bilevel := CPD_BILEVEL.fullmatch(code)):
            if bilevel_register is None or bilevel_register[0] != bilevel[1]:
                return None
            parameters = {**parameters, bilevel_register[0]: bilevel_register[1]}
            continue
        if label := CPD_LABEL.match(code):
            labels[label[1] or label[2]] = len(instructions)
            code = code[label.end():].strip()
        if code:
            instruction = cpd_line_settings(code, parameters, channel, frequency_lists or {}, list_positions)
            if instruction is None:
                return None
            instructions.append(instruction)

    pulses = []
    seen = {}
    remaining = {}
    transmitter = {"power_watts": None, "frequency_offset_hz": None}
    index = 0
    for _ in range(10_000):
        if index == len(instructions):
            return CpdCycle(tuple(pulses), ()) if any(p.duration for p in pulses) else None
        code, settings = instructions[index]
        transmitter.update(settings)
        state = index, tuple(sorted(remaining.items())), tuple(transmitter.values())
        if state in seen:
            first = seen[state]
            if not any(p.duration for p in pulses[first:]):
                return None
            return CpdCycle(tuple(pulses[:first]), tuple(pulses[first:]))
        seen[state] = len(pulses)
        if loop := CPD_LOOP.fullmatch(code):
            count = parameters.get(loop[2])
            if loop[2].isdecimal():
                count = int(loop[2])
            target = labels.get(loop[1])
            if (target is None or target >= index or not isinstance(count, (int, float))
                    or not math.isfinite(count) or count < 1 or int(count) != count):
                return None
            repeats = remaining.setdefault(index, int(count) - 1)
            if repeats:
                remaining[index] -= 1
                index = target
                continue
            del remaining[index]
        elif jump := CPD_JUMP.fullmatch(code):
            if jump[1] not in labels:
                return None
            index = labels[jump[1]]
            continue
        elif branch := CPD_BRANCH.fullmatch(code):
            number = integer_value(branch[1], parameters, {}, {})
            target = labels.get(str(number))
            if target is None or target <= index:
                return None
            index = target
            continue
        elif (pulse := cpd_timed_instruction(code, parameters, channel)) is not None:
            if pulse.duration:
                pulses.append(replace(pulse, **transmitter) if pulse.phase is not None else pulse)
        elif code:
            return None
        index += 1
    return None


def cpd_pulse_spans(cycle, duration, *, elapsed=0.0, limit=512):
    """Yield the visible portion of each pulse in seconds from the interval start."""
    prefix_duration = sum(pulse.duration for pulse in cycle.prefix)
    if elapsed < prefix_duration:
        groups = (cycle.prefix, cycle.repeat)
        offset = -elapsed
    elif cycle.repeat:
        period = sum(pulse.duration for pulse in cycle.repeat)
        groups = (cycle.repeat,)
        offset = -((elapsed - prefix_duration) % period)
    else:
        return
    while groups and offset < duration and limit:
        for pulse in groups[0]:
            end = offset + pulse.duration
            if pulse.phase is not None and end > 0 and offset < duration:
                yield max(offset, 0.0), min(end, duration), pulse
                limit -= 1
                if not limit:
                    return
            offset = end
            if offset >= duration:
                return
        # A delay-only cycle cannot contribute any more pulses.
        groups = (groups[1:] if len(groups) > 1
                  else (cycle.repeat,) if any(pulse.phase is not None for pulse in cycle.repeat) else ())


def resumed_cpd_cycle(cycle, elapsed):
    """Keep the interrupted timed line and its remaining loop iterations."""
    prefix_duration = sum(pulse.duration for pulse in cycle.prefix)
    if elapsed < prefix_duration - 1e-12:
        group = cycle.prefix
    elif cycle.repeat:
        group = cycle.repeat
        period = sum(pulse.duration for pulse in group)
        elapsed = max(0.0, elapsed - prefix_duration) % period
    else:
        return CpdCycle((), ())
    edge = 0.0
    for index, pulse in enumerate(group):
        edge += pulse.duration
        if elapsed < edge - min(1e-12, pulse.duration * 1e-6):
            return CpdCycle(group[index:], cycle.repeat)
    return CpdCycle((), cycle.repeat)


def apply_rf_controls(active, commands, programs, activation=0, bilevel=None):
    if not commands:
        return active
    active = active.copy()
    for command, channel in commands:
        if command == "do":
            active.pop(channel, None)
            continue
        slot = re.search(r"\d+$", command)
        program = programs.get(int(slot[0])) if slot else None
        selection = bilevel(program) if bilevel and program else None
        active[channel] = RfControl(channel, command, program, activation, selection)
    return active


def rf_control_state(active, activation=None):
    state = {}
    for channel in sorted(active):
        control = active[channel]
        lane = "rf_active" if control.automatic_gate else "cpd_clock"
        state.setdefault(lane, []).append(control)
        if control.activation == activation and control.command.startswith("cpd"):
            state.setdefault("rf_started", []).append(control)
    return {key: tuple(controls) for key, controls in state.items()}


def rf_control_intervals(scheduled):
    """Merge touching intervals for each transmitter and CPD clock command."""
    intervals = {}
    for event, start, end in scheduled:
        if end <= start:
            continue
        for control in (*event.get("rf_active", ()), *event.get("cpd_clock", ())):
            spans = intervals.setdefault(control, [])
            if spans and start <= spans[-1][1] + 1e-12:
                spans[-1] = spans[-1][0], max(end, spans[-1][1])
            else:
                spans.append((start, end))
    return [(control, start, end) for control, spans in intervals.items() for start, end in spans]


def cpd_preview_windows(scheduled):
    """Find visible activations and stop their detailed timing at omitted loop work."""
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
    windows = {}
    end = math.inf
    section = len(cuts)
    for index in range(len(timeline) - 1, -1, -1):
        event, start, _ = timeline[index]
        for control in event.get("rf_started", ()):
            windows[control] = start, end, section
        if index in cuts:
            end = min(start, end)
            section -= 1
    return windows
