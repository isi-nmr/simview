"""Parse and schedule groups of sequential or parallel RF instructions."""

import math
import re

from .ppg_acquisition import TOPSPIN_PULSE_PHASE
from .ppg_loops import DURATION_MULTIPLIER, DURATION_REGISTER, duration_base
from .ppg_timed_lists import NUMBER


ALIGNMENTS = {"lalign": 0.0, "center": 0.5, "ralign": 1.0, "refalign": 0.0}
RF_GROUP = re.compile(r"(?:(lalign|center|ralign|refalign)\s+)?\(([^()]*)\)(?:\s*:\s*f([1-8])\b)?", re.I)
GLOBAL_ALIGNMENT = re.compile(r"(?:\w+\s*,\s*)?\(\s*(lalign|center|ralign)\b", re.I)
GROUP_START = re.compile(r"(?:\w+\s*,\s*)?\(")
ITEM = re.compile(rf"({DURATION_REGISTER}|{NUMBER}(?:ns?|us?|ms?|s){DURATION_MULTIPLIER})\^?(?=[:\s]|$)", re.I)
PULSE_LIST_STEP = re.compile(r"(\w+)\s*\.\s*(?:inc|dec|res|store|restore)\b", re.I)
CURRENT_POWER = re.compile(r"\(\s*currentpower\s*\)\s*:\s*f[1-8]\b", re.I)
LIST_TRANSMITTER = re.compile(r"(.+?)(?:\s*\(\s*currentpower\s*\))?\s*:\s*f([1-8])\b", re.I)
SHAPE = re.compile(r"(?:\s*:\s*(\w+)|\s+(sp\w*)\b)", re.I)
PHASE = re.compile(TOPSPIN_PULSE_PHASE + r"(?=\s|:r\b|$)", re.I)
POWER_REGISTER = re.compile(r"\b(pl\d+)(?=[:\s]|$)", re.I)
POWER_VALUE_REGISTER = re.compile(r"(?:plw|spw)\d+", re.I)
POWER_ACTION = re.compile(r"(?<![\w.:])(\w+)(?:\[\s*([+-]?\d+)\s*\])?\^?(?:\s*:\s*f([1-8]))?(?![\w.:\[])", re.I)


def rf_power_commands(code, lists):
    if '"' in code or code.lstrip().startswith("#") or re.match(r"\s*define\b", code, re.I):
        return ()
    if not lists and not POWER_REGISTER.search(code):
        return ()
    ungrouped = re.sub(r"^\s*\w+\s*,\s*", "", RF_GROUP.sub(" ", code))
    return tuple((name, int(channel or 1), int(index) if index else None)
                 for selector, index, channel in POWER_ACTION.findall(ungrouped)
                 if (name := selector.casefold()) in lists or re.fullmatch(r"pl\d+", name))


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


def rf_trains(code, pulse_names, is_delay, pulse_lists=()):
    """Read each parenthesized train, preserving its serial delay and pulse segments."""
    groups = []
    global_alignment = GLOBAL_ALIGNMENT.match(code)
    body = re.sub(r"^\w+\s*,\s*", "", code.strip())
    first = ITEM.match(body) if pulse_lists else None
    if first and duration_base(first[1]).casefold() in pulse_lists:
        transmitter = LIST_TRANSMITTER.fullmatch(body)
        instructions = [(None, transmitter[1], transmitter[2]) if transmitter else (None, body, None)]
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
            pulse = bool(re.fullmatch(r"p\d+", base) or base in pulse_names or shape)
            if not pulse and not is_delay(base):
                return []
            symbol = power = None
            if pulse:
                if shape:
                    body = body[shape.end():]
                candidate = body.lstrip()
                if register := POWER_REGISTER.match(candidate):
                    power = register[1].casefold()
                    body = candidate = candidate[register.end():].lstrip()
                if phase := PHASE.match(candidate):
                    name = phase[0].strip()
                    if not re.fullmatch(r"p\d+", name, re.I) and name.casefold() not in pulse_names and not is_delay(name):
                        symbol = name.casefold().removesuffix("^").rstrip()
                        body = candidate[phase.end():].removeprefix(":r")
                candidate = body.lstrip()
                if power is None and (register := POWER_REGISTER.match(candidate)):
                    power = register[1].casefold()
                    body = candidate[register.end():]
            segments.append((pulse, duration, (shape[1] or shape[2]).casefold() if shape else None, symbol, power))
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
            offset += segment.get("duration") or 0
    return max(origin + length for origin, length in zip(origins, lengths)) - start or None
