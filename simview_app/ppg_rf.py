"""Parse and schedule groups of sequential or parallel RF instructions."""

import re

from .ppg_acquisition import TOPSPIN_PULSE_PHASE
from .ppg_timed_lists import NUMBER


ALIGNMENTS = {"lalign": 0.0, "center": 0.5, "ralign": 1.0, "refalign": 0.0}
RF_GROUP = re.compile(r"(?:(lalign|center|ralign|refalign)\s+)?\(([^()]*)\)(?:\s*:\s*f([1-8])\b)?", re.I)
GLOBAL_ALIGNMENT = re.compile(r"(?:\w+\s*,\s*)?\(\s*(lalign|center|ralign)\b", re.I)
GROUP_START = re.compile(r"(?:\w+\s*,\s*)?\(")
ITEM = re.compile(rf"((?:[A-Za-z_]\w*|{NUMBER}(?:ns?|us?|ms?|s))(?:\s*\*\s*(?:{NUMBER}|\w+))?)(?=[:\s]|$)", re.I)
SHAPE = re.compile(r"(?:\s*:\s*(\w+)|\s+(sp\w*)\b)", re.I)
PHASE = re.compile(TOPSPIN_PULSE_PHASE + r"(?=\s|:r\b|$)", re.I)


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


def rf_trains(code, pulse_names, is_delay):
    """Read each parenthesized train, preserving its serial delay and pulse segments."""
    groups = []
    global_alignment = GLOBAL_ALIGNMENT.match(code)
    for match in RF_GROUP.finditer(code):
        alignment, body, channel = match.groups()
        channel = int(channel or 1)
        if alignment is None and global_alignment:
            alignment = global_alignment[1]
        segments = []
        body = body.strip()
        while body:
            item = ITEM.match(body)
            if not item:
                return []
            duration = item[1]
            base = duration.partition("*")[0].strip().casefold()
            body = body[item.end():]
            shape = SHAPE.match(body)
            pulse = bool(re.fullmatch(r"p\d+", base) or base in pulse_names or shape)
            if not pulse and not is_delay(base):
                return []
            symbol = None
            if pulse:
                if shape:
                    body = body[shape.end():]
                candidate = body.lstrip()
                if phase := PHASE.match(candidate):
                    name = phase[0].strip()
                    if not re.fullmatch(r"p\d+", name, re.I) and name.casefold() not in pulse_names and not is_delay(name):
                        symbol = name.casefold().removesuffix("^").rstrip()
                        body = candidate[phase.end():].removeprefix(":r")
            segments.append((pulse, duration, (shape[1] or shape[2]).casefold() if shape else None, symbol))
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
