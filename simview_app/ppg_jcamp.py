"""JCAMP-DX values used by ParaVision pulse-program snapshots."""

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
        name = f"aq{channel}"
        raw[name] = "unavailable"
        try:
            receiver = read_parameters(directory.parent / str(expno) / "acqus")
            width = float(receiver["SW_h"])
            samples = int(receiver["TD"])
        except (OSError, KeyError, ValueError):
            continue
        if 0 < width < float("inf") and samples > 0:
            raw[name] = str(samples * (0.5 / width))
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
