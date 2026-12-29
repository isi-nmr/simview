"""Parse and schedule groups of sequential or parallel RF instructions."""

import math
import re

from .ppg_acquisition import PARALLEL_ADC, TOPSPIN_PULSE_PHASE
from .ppg_loops import DURATION_MULTIPLIER, DURATION_REGISTER, duration_base
from .ppg_timed_lists import NUMBER


ALIGNMENTS = {"lalign": 0.0, "center": 0.5, "ralign": 1.0, "refalign": 0.0}
CURRENT_POWER = r"\(\s*currentpower\s*\)"
RF_GROUP = re.compile(rf"(?:(lalign|center|ralign|refalign)\s+)?\(((?:[^()]|{CURRENT_POWER})*)\)"
                      r"(?:\s*:\s*f([1-8])\b)?", re.I)
GLOBAL_ALIGNMENT = re.compile(r"(?:\w+\s*,\s*)?\(\s*(lalign|center|ralign)\b", re.I)
GROUP_START = re.compile(r"(?:\w+\s*,\s*)?\(")
FIXED_PULSE = re.compile(rf"({NUMBER})([ums])p", re.I)
ITEM = re.compile(rf"({DURATION_REGISTER}|{NUMBER}[ums]p|{NUMBER}(?:ns?|us?|ms?|s){DURATION_MULTIPLIER})"
                  r"\^?(?=[:\s]|$)", re.I)
PULSE_LIST_STEP = re.compile(r"(\w+)\s*\.\s*(?:inc|dec|res|store|restore)\b", re.I)
CURRENT_POWER_MODIFIER = re.compile(rf"\s*{CURRENT_POWER}", re.I)
DIRECT_TRANSMITTER = re.compile(r"(.+?)\s*:\s*f([1-8])\b(?:\s+(.+))?", re.I)
SHAPE = re.compile(r"(?:\s*:\s*(\w+)|\s+(sp\w*)\b)", re.I)
PHASE = re.compile(TOPSPIN_PULSE_PHASE + r"(?=\s|:r\b|$)", re.I)
POWER_REGISTER = re.compile(r"\b(pl\d+)(?=[:\s]|$)", re.I)
POWER_VALUE_REGISTER = re.compile(r"(?:plw|spw)\d+", re.I)
POWER_ACTION = re.compile(r"(?<![\w.:])(\w+)(?:\[\s*([+-]?\d+)\s*\])?\^?(?:\s*:\s*f([1-8]))?(?![\w.:\[])", re.I)
DIRECT_POWER_ACTION = re.compile(
    rf"\bpl\s*=\s*(?:({NUMBER}|\w+)\s*\[\s*(Watt|dB)\s*\]|(sp\d+)\b)(?:\s*:\s*f([1-8])\b)?", re.I,
)


def rf_power_commands(code, lists):
    if '"' in code or code.lstrip().startswith("#") or re.match(r"\s*define\b", code, re.I):
        return ()
    if not lists and not (POWER_REGISTER.search(code) or DIRECT_POWER_ACTION.search(code)):
        return ()
    ungrouped = re.sub(r"^\s*\w+\s*,\s*", "", RF_GROUP.sub(" ", code))
    actions = []
    for match in DIRECT_POWER_ACTION.finditer(ungrouped):
        value, unit, register, channel = match.groups()
        actions.append((match.start(), register.casefold() if register else value, int(channel or 1), None,
                        {"watt": "W", "db": "dB"}.get(unit.casefold()) if unit else None))
    # Keep command order while excluding operands of direct assignments from the list scan.
    remaining = DIRECT_POWER_ACTION.sub(lambda match: " " * len(match[0]), ungrouped)
    for match in POWER_ACTION.finditer(remaining):
        selector, index, channel = match.groups()
        name = selector.casefold()
        if name in lists or re.fullmatch(r"pl\d+", name):
            actions.append((match.start(), name, int(channel or 1), int(index) if index else None, None))
    return tuple(action[1:] for action in sorted(actions))


def rf_inline_power_commands(code):
    if '"' in code or "pl" not in code.casefold():
        return ()
    return tuple((register.casefold(), int(channel or 1))
                 for _, body, channel in RF_GROUP.findall(code) for register in POWER_REGISTER.findall(body))


def watts_power(value):
    return (value, "W") if isinstance(value, (int, float)) and 0 <= value < math.inf else None


def combine_rf_groups(records):
    remaining = iter(records)
    for record in remaining:
        code = record["text"].partition(";")[0].strip()
        depth = code.count("(") - code.count(")")
        if depth <= 0 or not GROUP_START.match(code):
            yield record
            continue
        parts = [code]
        for line in remaining:
            code = line["text"].partition(";")[0].strip()
            parts.append(code)
            depth += code.count("(") - code.count(")")
            if depth <= 0:
                break
        yield {**record, "text": " ".join(parts)}


def is_rf_duration(duration, pulse_names):
    base = duration_base(duration).casefold()
    return bool(base in pulse_names or re.fullmatch(r"p\d+", base) or FIXED_PULSE.fullmatch(base))


def rf_trains(code, pulse_names, is_delay, pulse_lists=(), power_lists=()):
    """Read RF instructions, preserving serial delays and per-pulse modifiers."""
    code = PARALLEL_ADC.sub(" ", code)
    groups = []
    global_alignment = GLOBAL_ALIGNMENT.match(code)
    body = re.sub(r"^\w+\s*,\s*", "", code.strip())
    first = ITEM.match(body)
    if first and is_rf_duration(first[1], pulse_names):
        if transmitter := DIRECT_TRANSMITTER.fullmatch(body):
            pulse_body, channel, phase = transmitter.groups()
            instructions = [(None, f"{pulse_body} {phase}" if phase else pulse_body, channel)]
        else:
            instructions = [(None, body, None)]
    else:
        instructions = (match.groups() for match in RF_GROUP.finditer(code))
    for alignment, body, channel in instructions:
        channel = int(channel or 1)
        if alignment is None and global_alignment:
            alignment = global_alignment[1]
        segments = []
        body = body.strip()
        while body:
            if (step := PULSE_LIST_STEP.match(body)) and step[1].casefold() in pulse_lists:
                body = body[step.end():].lstrip()
                continue
            item = ITEM.match(body)
            if not item:
                return []
            duration = item[1]
            base = duration_base(duration).casefold()
            body = body[item.end():]
            shape = SHAPE.match(body)
            if (shape is None and (power_list := re.match(r"\s+(\w+)\b", body))
                    and power_list[1].casefold() in power_lists):
                shape = power_list
            pulse = bool(is_rf_duration(duration, pulse_names) or shape)
            if not pulse and not is_delay(base):
                return []
            symbol = power = None
            current_power = False
            if pulse:
                if shape:
                    body = body[shape.end():]
                    if modifier := CURRENT_POWER_MODIFIER.match(body):
                        current_power = True
                        body = body[modifier.end():]
                candidate = body.lstrip()
                if register := POWER_REGISTER.match(candidate):
                    power = register[1].casefold()
                    body = candidate = candidate[register.end():].lstrip()
                if phase := PHASE.match(candidate):
                    name = phase[0].strip()
                    if not re.fullmatch(r"p\d+", name, re.I) and name.casefold() not in pulse_names and not is_delay(name):
                        symbol = name.casefold().removesuffix("^").rstrip()
                        body = candidate[phase.end():]
                        if body[:2].casefold() == ":r":
                            symbol += ":r"
                            body = body[2:]
                candidate = body.lstrip()
                if power is None and (register := POWER_REGISTER.match(candidate)):
                    power = register[1].casefold()
                    body = candidate[register.end():]
            elif (phase := PHASE.match(candidate := body.lstrip())) and candidate[phase.end():].casefold() == ":r":
                symbol = phase[0].casefold().strip().removesuffix("^").rstrip() + ":r"
                body = ""
            segments.append((pulse, duration, (shape[1] or shape[2]).casefold() if shape else None,
                             symbol, power, current_power))
            body = body.strip()
        if segments:
            groups.append((channel, (alignment or "lalign").casefold(), segments))
    return groups if any(segment[0] for _, _, segments in groups for segment in segments) else []


def schedule_rf_trains(trains):
    lengths = [sum(segment.get("duration") or 0 for segment in segments) for _, segments in trains]
    reference = next((length for (alignment, _), length in zip(trains, lengths) if alignment == "refalign"), max(lengths))
    origins = [ALIGNMENTS[alignment] * (reference - length) for (alignment, _), length in zip(trains, lengths)]
    start = min(origins)
    for (_, segments), origin in zip(trains, origins):
        offset = origin - start
        for segment in segments:
            if "rf_channel" in segment:
                segment["rf_start_offset"] = offset
            elif "gradient_instruction" in segment:
                segment["gradient_start_offset"] = offset
            offset += segment.get("duration") or 0
            if "phase_setting_channel" in segment:
                segment["phase_setting_end"] = offset if segment.get("duration") is not None else None
    return max(origin + length for origin, length in zip(origins, lengths)) - start or None


def _pulse(event, token, duration, shape, channel, phase, positions):
    return {**event, "duration_token": token, "duration": duration,
            "rf_shape": shape, "rf_channel": channel, "rf_phase": phase,
            "rf_shape_index": positions.get(shape, 0)}


def _scheduled_tracks(event, record, trains, positions, resolve):
    """Preserve the relative timing of pulses, delays and parallel gradients."""
    pulses, tracks = [], []
    for channel, alignment, segments in trains:
        track = []
        for is_pulse, token, shape, phase, power, current in segments:
            duration = resolve(token)
            if not is_pulse:
                delay = {"duration": duration}
                if phase:
                    delay["phase_setting_channel"] = channel
                track.append(delay)
                continue
            pulse = _pulse(event, token, duration, shape, channel, phase, positions)
            if power:
                pulse["rf_power_register"] = power
            if current:
                pulse["rf_uses_current_power"] = True
            track.append(pulse)
            pulses.append(pulse)
        tracks.append((alignment, track))

    event.update(pulses[0])
    if parallel := record.get("parallel_gradient_track"):
        alignment, token, instruction = parallel
        gradient = {
            "duration_token": token, "duration": resolve(token), "gradient_instruction": instruction,
            "source": event["source"], "line": event["line"], "text": str(record.get("text", "")).strip(),
            "gradient_list_indices": record.get("gradient_list_indices"),
            "runtime_gradient_registers": record.get("runtime_gradient_registers"),
        }
        tracks.append((alignment, [gradient]))
        event["parallel_gradient"] = gradient

    if len(tracks) == 1 and len(tracks[0][1]) == 1:
        return event["duration_token"]
    event.update(rf_pulses=pulses, rf_trains=tracks, rf_alignment=tracks[0][0], duration=schedule_rf_trains(tracks))
    return None


def attach_rf_pulses(event, record, code, trains, positions, resolve, duration_token):
    """Attach the RF schedule and return any remaining single duration token."""
    if trains:
        return _scheduled_tracks(event, record, trains, positions, resolve)
    # Bare channel groups can use a method-defined pulse token.
    pulses = []
    for body, channel in re.findall(r"\(([^()]*)\)\s*:f(\d+)\b", code, re.I):
        fields = re.match(rf"\s*(\w+)\s*(?::\s*(\w+)\s*|(sp\w*)\s+)?({TOPSPIN_PULSE_PHASE}|\w+)?", body, re.I)
        if not fields:
            continue
        token, shape, shape_list, phase = fields.groups()
        shape = shape or shape_list
        pulses.append(_pulse(event, token, resolve(token), shape.casefold() if shape else None, int(channel),
                             phase.casefold().strip().removesuffix("^").rstrip() if phase else None, positions))
    if not pulses:
        return duration_token
    event.update(pulses[0])
    if len(pulses) == 1:
        return event["duration_token"]
    alignment = GLOBAL_ALIGNMENT.search(code)
    event.update(rf_pulses=pulses, rf_alignment=alignment[1].casefold() if alignment else "lalign")
    event["duration"] = max(pulse["duration"] or 0. for pulse in pulses) or None
    return None


def apply_programmed_power(event, record, parameters, power_lists):
    registers = record.get("runtime_power_registers", parameters)
    channel_power = dict(record.get("runtime_rf_power", {}))
    for pulse in event.get("rf_pulses", (event,)):
        channel = pulse.get("rf_channel")
        if channel is None:
            continue
        if selector := pulse.get("rf_power_register"):
            channel_power[channel] = watts_power(registers.get(f"plw{selector[2:]}"))
        shape = pulse.get("rf_shape")
        if shape in power_lists:
            unit, levels = power_lists[shape]
            position = pulse["rf_shape_index"]
            pulse["rf_shape"] = None
            power = (levels[position % len(levels)], unit) if levels else None
        elif shape and not pulse.get("rf_uses_current_power"):
            power = watts_power(registers.get(f"spw{shape[2:]}")) if re.fullmatch(r"sp\d+", shape) else None
        else:
            initial = watts_power(parameters.get(f"plw{channel}"))
            power = channel_power.get(channel, initial)
        if power is not None:
            pulse["rf_programmed_power"] = power
