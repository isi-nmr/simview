"""Continuous-wave and composite decoupling state for pulse-program previews."""

from dataclasses import dataclass
import re

from .ppg_jcamp import INDEXED_ARRAY_HEADER, parameter_text


COMMAND = r"(?:cpd(?:ngs|ng|hd|s)?\d+|cw|hd|do)"
DIRECT_CONTROL = re.compile(rf"(?<![\w:])({COMMAND})\s*:\s*f([1-8])\b", re.I)
GROUPED_CONTROL = re.compile(rf"\(\s*(?:(\S+)\s+)?({COMMAND})(?:\s+[^()]*)?\)\s*:\s*f([1-8])\b", re.I)


@dataclass(frozen=True)
class RfControl:
    channel: int
    command: str
    program: str | None


def rf_control_actions(code):
    if '"' in code or code.startswith("#"):
        return ()
    commands = [(match.start(), match[1], match[2]) for match in DIRECT_CONTROL.finditer(code)]
    commands.extend((match.start(), match[2], match[3]) for match in GROUPED_CONTROL.finditer(code))
    return tuple((command.casefold(), int(channel)) for _, command, channel in sorted(commands))


def rf_control_delay(code):
    match = GROUPED_CONTROL.match(re.sub(r"^\w+\s*,\s*", "", code))
    return match[1] if match else None


def cpd_program_names(raw):
    values = raw.get("CPDPRG", "")
    header = INDEXED_ARRAY_HEADER.match(values)
    start = int(header[1]) if header else 0
    names = {index: name for index, name in enumerate(re.findall(r"<([^<>]*)>", values), start) if name}
    for index in range(1, 33):
        if name := parameter_text(raw.get(f"CPDPRG{index}", "")):
            names[index] = name
    return names


def apply_rf_controls(active, commands, programs):
    if not commands:
        return active
    active = active.copy()
    for command, channel in commands:
        if command == "do" or command.startswith("cpdng"):
            active.pop(channel, None)
            continue
        program = re.search(r"\d+$", command)
        active[channel] = RfControl(channel, command, programs.get(int(program[0])) if program else None)
    return active


def rf_control_intervals(scheduled):
    """Merge touching intervals for each active transmitter and command."""
    intervals = {}
    for event, start, end in scheduled:
        if end <= start:
            continue
        for control in event.get("rf_active", ()):
            spans = intervals.setdefault(control, [])
            if spans and start <= spans[-1][1] + 1e-12:
                spans[-1] = spans[-1][0], max(end, spans[-1][1])
            else:
                spans.append((start, end))
    return [(control, start, end) for control, spans in intervals.items() for start, end in spans]
