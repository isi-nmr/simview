"""Read TopSpin timing and frequency lists for the pulse-program preview."""

from dataclasses import dataclass
import math
from pathlib import Path
import re

from .ppg_jcamp import parameter_text


TIMED_LIST_FILE = re.compile(r"define\s+list\s*<\s*(delay|pulse|power|frequency)\s*>\s+(\w+)\s*=\s*<\s*([^<>]+?)\s*>", re.I)
TIMED_LIST_INITIALIZER = re.compile(
    r"(define\s+list\s*<\s*(delay|pulse|power|frequency|phase|receiverGain)\s*>\s+(\w+)\s*=\s*)\{", re.I,
)
GRADIENT_LIST_INITIALIZER = re.compile(r"define\s+list\s*<\s*(?:gradient|grad_scalar|grad_shape|grad_vector)\s*>\s+\w+\s*=\s*\{", re.I)
FREQUENCY_LIST_USE = re.compile(
    r"\b(\w+)(?:\s*\[\s*([+-]?\d+)\s*\])?\s*\^?\s*(\(\s*receive\s*\))?\s*:\s*f(\d+)\b", re.I,
)
UNSIGNED_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
NUMBER = rf"[+-]?{UNSIGNED_NUMBER}"
SCALAR_EXPRESSION = r"[+-]?\s*[\w.]+(?:\s*[+*/-]\s*[+-]?\s*[\w.]+)*"
DIRECT_FREQUENCY = re.compile(
    rf"\bfq\s*=\s*({SCALAR_EXPRESSION})\s*(?:\(\s*([^()]*)\))?\s*:\s*f([1-8])\b", re.I,
)
DELAY = re.compile(rf"({NUMBER})(ns?|us?|ms?|s)?", re.I)
DELAY_UNITS = {"n": 1e-9, "u": 1e-6, "m": 1e-3, "s": 1.0}


@dataclass(frozen=True)
class FrequencyList:
    values: tuple
    reference: str
    unit: str
    fixed_mhz: float | None = None

    def offset_hz(self, value, channel, parameters):
        return frequency_offset_hz(value, channel, parameters, self.reference, self.unit, self.fixed_mhz)


def frequency_offset_hz(value, channel, parameters, reference="sfo", unit="hz", fixed_mhz=None):
    if reference == "sfo" and unit == "hz":
        return float(value)
    default = parameters.get(f"sfo{channel}")
    base = default if reference == "sfo" else fixed_mhz if reference == "fixed" else parameters.get(f"bf{channel}")
    if not all(isinstance(item, (int, float)) and math.isfinite(item) for item in (base, default)):
        return None
    return (base - default) * 1e6 + value * (base if unit == "ppm" else 1)


def advance_pointer(cursors, saved, name, operation, *, reset=0, amount=None):
    """Update an unwrapped list pointer. Explicit frequency increments are already signed."""
    if operation in ("inc", "dec"):
        cursors[name] += amount if amount is not None else (1 if operation == "inc" else -1)
    elif operation == "res":
        cursors[name] = reset
    elif operation == "set":
        cursors[name] = amount
    elif operation == "store":
        saved[name] = cursors[name]
    else:
        cursors[name] = saved[name]


def combine_list_initializers(records):
    remaining = iter(records)
    for record in remaining:
        code = record["text"].partition(";")[0]
        if "}" in code or not (TIMED_LIST_INITIALIZER.match(code) or GRADIENT_LIST_INITIALIZER.match(code)):
            yield record
            continue
        parts = [code.strip()]
        for line in remaining:
            continuation = line["text"].partition(";")[0].strip()
            parts.append(continuation)
            if "}" in continuation:
                break
        yield {**record, "text": " ".join(parts)}


def timed_list_tokens(kind, filename, raw, roots):
    channel = re.fullmatch(r"\$FQ([1-8])LIST", filename, re.I)
    if filename.startswith("$"):
        filename = parameter_text(raw.get(filename[1:], ""))
    if not filename or filename in {".", ".."} or Path(filename).name != filename:
        return ()
    families = {"delay": ("vd",), "pulse": ("vp",), "power": ("va",), "phase": ("phase",)}.get(kind)
    if families is None:
        families = (f"f{channel[1]}",) if channel else tuple(f"f{i}" for i in range(1, 9))
    for root in roots:
        for path in (*(root / family / filename for family in families), root / filename):
            if path.is_file():
                try:
                    return list_tokens(path.read_text(encoding="latin-1"))
                except OSError:
                    return ()
    return ()


def list_tokens(text):
    return " ".join(line.partition(";")[0] for line in text.splitlines()
                    if not line.lstrip().startswith(("$$", "#"))).replace(",", " ").split()


def timed_list_definition(code, raw, roots):
    """Resolve file and inline list tokens. Phase declarations use the phase parser."""
    if match := TIMED_LIST_FILE.fullmatch(code):
        kind, name, filename = match.groups()
        kind = kind.casefold()
        return kind, name, timed_list_tokens(kind, filename, raw, roots)
    if code.endswith("}") and (match := TIMED_LIST_INITIALIZER.match(code)):
        kind = match[2].casefold()
        if kind != "phase":
            return kind, match[3], list_tokens(code[match.end():-1])
    return None


def delay_values(tokens, default_unit="s"):
    values = []
    for token in tokens:
        match = DELAY.fullmatch(token)
        if not match:
            return []
        seconds = float(match[1]) * DELAY_UNITS[(match[2] or default_unit)[0].casefold()]
        if not math.isfinite(seconds) or seconds < 0:
            return []
        values.append(seconds)
    return values


def power_values(tokens):
    head, *entries = tokens or ("",)
    unit = {"watt": "W", "db": "dB", "dbo": "dBo"}.get(head.casefold())
    try:
        values = tuple(map(float, entries))
    except ValueError:
        values = ()
    if not unit or not all(math.isfinite(value) and (unit != "W" or value >= 0) for value in values):
        return "", ()
    return unit, values


def frequency_values(tokens):
    tokens = iter(tokens)
    head = next(tokens, "")
    reference, unit, fixed = "sfo", "hz", None
    if head.casefold() in {"bf", "sfo"}:
        reference = head.casefold()
        head = next(tokens, "")
    if head.casefold() in {"hz", "ppm"}:
        unit = head.casefold()
        head = next(tokens, "")
    elif head in {"p", "P"}:
        reference, unit = ("bf" if head == "P" else "sfo"), "ppm"
        head = next(tokens, "")
    elif head == "O":
        reference = "fixed"
        try:
            fixed = float(next(tokens, ""))
        except ValueError:
            return None
        head = next(tokens, "")
    try:
        values = (float(head), *(float(token) for token in tokens))
    except ValueError:
        return None
    if not all(map(math.isfinite, values)) or (fixed is not None and not math.isfinite(fixed)):
        return None
    return FrequencyList(values, reference, unit, fixed)


def relation_frequency_lists(records, lists, parameters):
    """Resolve unambiguous frequency-list relations in the native MHz unit."""
    channels = {name.casefold(): set() for name in lists}
    for record in records:
        for symbol, _, _, channel in FREQUENCY_LIST_USE.findall(record["text"].partition(";")[0]):
            if symbol.casefold() in channels:
                channels[symbol.casefold()].add(channel)
    result = {}
    for name, table in lists.items():
        uses = channels[name.casefold()]
        if table.reference == "sfo" and table.unit == "hz":
            result[name] = tuple(value * 1e-6 for value in table.values)
        elif len(uses) == 1:
            channel, = uses
            offsets = [table.offset_hz(value, channel, parameters) for value in table.values]
            result[name] = tuple(offset * 1e-6 if offset is not None else None for offset in offsets)
        else:
            result[name] = (None,) * len(table.values)
    return result
