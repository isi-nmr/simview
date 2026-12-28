"""JCAMP-DX values used by Bruker pulse-program snapshots."""

import math
import re

ARRAY_HEADER = re.compile(r"^\(\s*(\d+(?:\s*,\s*\d+)*)\s*\)\s*\n")
INDEXED_ARRAY_HEADER = re.compile(r"^\(\s*(\d+)\s*\.\.\s*(\d+)\s*\)\s*\n")


def read_parameters(path):
    with path.open(encoding="latin-1") as source:
        return parse_parameters(source)


def parse_parameters(lines):
    records = {}
    name = None
    for line in lines:
        if line.startswith("##"):
            key, separator, value = line.partition("=")
            name = key[3:] if key.startswith("##$") and separator else None
            if name:
                records[name] = [value.strip()]
        elif name and not line.startswith("$$"):
            records[name].append(line.strip())
    return {name: "\n".join(lines).strip() for name, lines in records.items()}


def parameter_text(value):
    header = ARRAY_HEADER.match(value) or INDEXED_ARRAY_HEADER.match(value)
    value = value[header.end():].strip() if header else value
    return value[1:-1] if re.fullmatch(r"<[^<>]*>", value, re.S) else value


def topspin_receiver_times(parameters):
    """Resolve the receiver timings in seconds from a saved acquisition."""
    def positive(name):
        try:
            value = float(parameters.get(name, 0))
        except (TypeError, ValueError, OverflowError):
            return None
        return value if math.isfinite(value) and value > 0 else None

    dwell = positive("dw")
    if dwell is None:
        if saved := positive("DW"):
            dwell = saved * 1e-6
        elif bandwidth := positive("SW_h"):
            dwell = 0.5 / bandwidth
    oversampled_dwell = positive("dwov")
    if oversampled_dwell is None:
        if saved := positive("DWOV"):
            oversampled_dwell = saved * 1e-6
        elif dwell is not None and (decimation := positive("decim") or positive("DECIM")):
            oversampled_dwell = dwell / decimation
    samples = positive("td") or positive("TD")
    acquisition = dwell * samples if dwell is not None and samples is not None and samples.is_integer() else None
    return {"dw": dwell, "dwov": oversampled_dwell, "aq": acquisition}


def read_topspin_acquisition(directory):
    raw = read_parameters(directory / "acqus")
    for axis in range(1, 9):
        path = directory / f"acqu{axis + 1}s"
        if not path.is_file():
            continue
        indirect = read_parameters(path)
        if "TD" in indirect:
            raw[f"TD{axis}"] = indirect["TD"]
        if "NusTD" in indirect:
            raw[f"NusTD{axis}"] = indirect["NusTD"]
        if "FnMODE" in indirect:
            raw[f"FnMODE{axis}"] = indirect["FnMODE"]
        if "ProjAngle" in indirect:
            raw[f"ProjAngle{axis}"] = indirect["ProjAngle"]
        try:
            bandwidth = float(indirect.get("SW_h", ""))
        except ValueError:
            continue
        if 0 < bandwidth < float("inf"):
            raw[f"inf{axis}"] = str(1 / bandwidth)
    try:
        experiment_numbers = numeric_values(raw.get("MULEXPNO", ""), int, 128)
    except ValueError:
        experiment_numbers = []
    for channel, expno in enumerate(experiment_numbers[1:8], 2):
        if expno <= 0:
            continue
        try:
            receiver = read_parameters(directory.parent / str(expno) / "acqus")
        except OSError:
            receiver = {}
        for name, value in topspin_receiver_times(receiver).items():
            raw[f"{name}{channel}"] = str(value) if value is not None else "unavailable"
        if "NBL" in receiver:
            raw[f"NBL{channel}"] = receiver["NBL"]
    return raw


def numeric_values(value, convert, limit):
    values = []
    value = parameter_text(value)
    pattern = r"@(\d+)\*\(\s*([^()\s]+)\s*\)|([^\s]+)"
    for match in re.finditer(pattern, value):
        count, repeated, single = match.groups()
        count = int(count) if count else 1
        if count > limit - len(values):
            raise ValueError("Too many values")
        values.extend([convert(repeated or single)] * count)
    return values
