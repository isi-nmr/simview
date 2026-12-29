"""Resolve PPG acquisition windows using the receiver jobs selected by the method."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import chain
import math
import re

from .ppg_jcamp import ARRAY_HEADER, parameter_text
from .ppg_decoupling import DWELL_CLOCK_COMMAND, rf_control_actions
from .ppg_loops import CARRIER_DURATION, DURATION_MULTIPLIER, TIMING_DECLARATION, duration_base, scheduled_loop_cuts
from .ppg_signals import realtime_bits
from .ppg_timed_lists import NUMBER, SCALAR_EXPRESSION

JOB_RECORD = re.compile(r"\(([^()<>]*),\s*<([^<>]*)>\s*\)")
FILTER_INFO_RECORD = re.compile(r"\(([^()]+)\)")
JOB_FIELDS = ("scanSize", "transactionBlocks", "dummyScans", "nTotalScans", "receiverGain", "swh", "nStoredScans", "chanNum")
FILTER_INFO_FIELDS = ("groupDelay", "compensatedGrpDelay", "waitTime", "dynamicRange", "dataRange")
ADC_SETUP = re.compile(r"\badc_(?:init_\s*\(\s*)?(\w+)\b", re.I)
ADC_RINGDOWN = re.compile(r"\badc_init_\s*\(|\(\s*rde1\s+de1\s+adc_\w+", re.I)
ADC_GATE = re.compile(r"\b(?:dwgen_|adc_start_\s*\(\s*)(\w+)\b", re.I)
ACQUIRE = re.compile(r"\baq_(?:\s*\(\s*)?(\w+)\b", re.I)
# A receiver carrier can run alongside RF in a parenthesized channel group.
PARALLEL_ADC = re.compile(
    r"\(\s*aq_(\w+)\s+(?:start_next_scan(?:_f[1-8])?|setrtp[1-8]\s*\|\s*0)\s*\)"
    r"\s*:\s*f[1-8]\b", re.I,
)
ADC_END = re.compile(r"\b(?:eoscnpzbwrif_|adc_end_\s*\(\s*)(\w+)\b", re.I)
ADC_TAG_END = re.compile(rf"((?:\w+\s*,\s*)?)adc_end_infotag_?\s*\(\s*(\w+)\s*,\s*({CARRIER_DURATION})\s*\)", re.I)
SCAN_TAG_MODULE = re.compile(r";\s*exec_(begin|end)\s+AdcEnd_InfoTag\b", re.I)
SCAN_TAG_LATCH = re.compile(r"\brcen\s*$", re.I)
SCAN_TAG_COUNTERS = ("info0", "info1", "info2", "info3")
ADC_SWITCH = re.compile(r"\bswitch_(?!realtime_tables\b)(?:\s*\(\s*)?(\w+)\b", re.I)
RECEIVER_GAIN_USE = re.compile(r"\b(\w+)(?:\s*\[\s*([+-]?\d+)\s*\])?\s*:\s*f([1-8])\b", re.I)
ADC_SETUP_PHASE = re.compile(r"\badc_(?:init_\s*\(\s*)?\w+(?:\s*,\s*|\s+)(\w+)\b", re.I)
ADC_INIT_REFERENCE = re.compile(r"\badc_init_\s*\(\s*\w+\s*,\s*\w+\s*,\s*(\w+)\s*\)", re.I)
ADC_EXPANDED_REFERENCE = re.compile(r"\b(\w+)\s*:\s*r\s*\)\s*:\s*f_(\w+)\b", re.I)
TOPSPIN_GO = re.compile(r"(?:(\w+)\s*,\s*)?(?:(go|gonp)([1-8])?\s*=\s*(\w+)|(gosc|goscnp)([1-8])?\b)(.*)", re.I)
TOPSPIN_GO_PHASES = re.compile(r"\s*(ph\d+(?::r)?)(?:\s+(ph\d+:r))?(?=\s|$)", re.I)
TOPSPIN_RECPH = re.compile(r"\brecph([1-8])?\s+(ph\d+)\b(?!\s*:)", re.I)
TOPSPIN_ADC = re.compile(
    rf"(?:(\w+)\s*,\s*)?(?:\(\s*)?(?:(?!(?:goto|lo|subr|define)\b)({CARRIER_DURATION})\s+)?adc([1-8])?\b(.*)", re.I,
)
TOPSPIN_ACQ_START = re.compile(r"ACQ_START([1-8])?\s*\(\s*([A-Za-z_]\w*)\s*,\s*(ph\d+)\s*\)", re.I)
TOPSPIN_ADC_REFERENCE = re.compile(
    rf"\(\s*(?:(?:d\d+|{NUMBER}(?:ns?|us?|ms?|s))\s+)+([A-Za-z_]\w*):r\s*\)\s*:\s*f([1-8])\b", re.I,
)
TOPSPIN_AQ_CLOCKS = rf"(?:\s+{DWELL_CLOCK_COMMAND})*"
TOPSPIN_PARALLEL_AQ = re.compile(rf"(?:(\w+)\s*,\s*)?((?:\(\s*aq[1-8]{TOPSPIN_AQ_CLOCKS}\s*\)\s*)+)", re.I)
TOPSPIN_SINGLE_AQ = re.compile(rf"(?:(\w+)\s*,\s*)?aq([1-8]){TOPSPIN_AQ_CLOCKS}", re.I)
TOPSPIN_AQ_TOKEN = "__simview_aq_"
TOPSPIN_LABEL = re.compile(r"(\w+)\s*,\s*")
TOPSPIN_SCAN_CYCLE = re.compile(
    r"(?:(\w+)\s*,\s*)?(?:(\S+)\s+)?"
    r"(?:(rcyc|rcycnp)(?P<loop_receiver>[1-8])?\s*=\s*(?P<target>\w+)"
    r"|(eosc|eoscnp)(?P<single_receiver>[1-8])?\b)(?:\s+.*)?", re.I,
)
TOPSPIN_PREPARE = re.compile(rf"(?:(\w+)\s*,\s*)?(?:({CARRIER_DURATION})\s+)?(ze|zd)([1-8])?", re.I)
TOPSPIN_INLINE_PREPARE = re.compile(r"(?<!\S)(ze|zd)([1-8])?(?!\S)", re.I)
DWELL_OPERATIONS = {(0, True): "start", (1, True): "hold", (1, False): "release"}
TOPSPIN_PHASE_TERM = r"ph\d+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
TOPSPIN_PHASE_EXPRESSION = rf"ph\d+(?:\s*[+-]\s*(?:{TOPSPIN_PHASE_TERM}))*"
TOPSPIN_DIRECT_PHASE = rf"ph\s*=\s*({SCALAR_EXPRESSION})"
TOPSPIN_PULSE_PHASE = rf"(?:ph\s*=\s*(?:{SCALAR_EXPRESSION})|(?:{TOPSPIN_PHASE_EXPRESSION}|[A-Za-z_]\w*)\s*\^?)"
TOPSPIN_PULSE = re.compile(
    rf"(?:(\w+)\s*,\s*)?([A-Za-z_]\w*{DURATION_MULTIPLIER}(?::sp\d+)?)(?:\s+({TOPSPIN_PULSE_PHASE}))?"
    rf"(?:\s*:\s*f(\d+)(?:\s+({TOPSPIN_PULSE_PHASE}))?)?", re.I,
)
TOPSPIN_PAREN_PULSE = re.compile(r"(?:(\w+)\s*,\s*)?\(\s*(p\d+[^()]*)\)\s*(?::\s*f(\d+))?", re.I)
TOPSPIN_DUMMY_COUNTS = {receiver: f"__simview_topspin_dummy_scans_{receiver}" for receiver in range(1, 9)}
TOPSPIN_SCAN_END_DELAY = "1.4u"
TOPSPIN_PRESCAN_ACTIONS = {
    "de1": "LO switch",
    "depa": "Preamplifier observe",
    "derx": "Receiver gate open",
    "deadc": "Digitizer enable",
}
TOPSPIN_BUFFER_ACTION = re.compile(r"(?<!\S)st(0)?([1-8])?(?!\S)", re.I)
TOPSPIN_FILE_ACTION = re.compile(
    r"(?<!\S)(?:(?P<reset>rf)\s+(?P<reset_target>#\d+|##)(?:\s+(?P<position>[+-]?\d+|l\d+)\b)?"
    r"|(?P<operation>wr|if|df)(?:(?P<attached>[1-8])|\s+(?P<separate>[1-8]))?\s+(?P<target>#\d+|##)"
    r"|(?P<dataset>ifp|dfp|rfp))(?!\S)", re.I,
)


@dataclass(frozen=True)
class TopSpinFileWrite:
    slot: int
    expno: int | None
    first_fid: int
    fid_count: int
    receiver: int


class TopSpinOutputFiles:
    """Track the SER file position in FIDs for each output dataset."""

    def __init__(self, parameters, block_sizes):
        self.block_sizes = block_sizes
        experiments = parameters.get("MULEXPNO", ())
        if not isinstance(experiments, (list, tuple)):
            experiments = ()
        self.experiments = {slot: int(expno) for slot, expno in enumerate(experiments)
                            if math.isfinite(expno) and expno > 0}
        self.slots = tuple(sorted({0, *self.experiments}))
        self.current = 0
        self.positions = {}

    def apply(self, actions, resolve_position):
        writes = []
        for operation, target, argument, receiver in actions:
            if target is None:
                if operation == "rfp":
                    self.current = 0
                else:
                    self.current = (self.current + (1 if operation == "ifp" else -1)) % len(self.slots)
                continue
            slot = self.slots[self.current] if target == "##" else int(target[1:])
            position = self.positions.get(slot, 0)
            block_size = self.block_sizes[receiver]
            if operation == "wr":
                if position < 0:
                    raise ValueError(f"Negative file position for dataset #{slot}")
                writes.append(TopSpinFileWrite(slot, self.experiments.get(slot), position, block_size, receiver))
            elif operation == "rf":
                self.positions[slot] = resolve_position(argument) * block_size if argument else 0
            else:
                self.positions[slot] = position + (block_size if operation == "if" else -block_size)
        return tuple(writes)


def topspin_file_actions(code):
    if '"' in code or code.startswith("#"):
        return ()
    actions = []
    for action in TOPSPIN_FILE_ACTION.finditer(code.casefold()):
        receiver = int(action["attached"] or action["separate"] or "1")
        actions.append((action["reset"] or action["operation"] or action["dataset"],
                        action["reset_target"] or action["target"], action["position"], receiver))
    return tuple(actions)


def topspin_buffer_count(parameters, receiver=1):
    size = parameters.get("nbl" if receiver == 1 else f"nbl{receiver}", 1)
    if isinstance(size, (int, float)) and math.isfinite(size) and size >= 1:
        return int(size)
    return 1


class TopSpinBuffers:
    """Track dummy scans and FID positions as each receiver switches memory buffers."""

    def __init__(self, parameters, runtime, *, track_scans):
        self.runtime = runtime
        self.sizes = {r: topspin_buffer_count(parameters, r) for r in TOPSPIN_DUMMY_COUNTS}
        self.positions = dict.fromkeys(self.sizes, 0)
        self.defaults = dict.fromkeys(self.sizes, 0)
        self.dummies = {r: {} for r in self.sizes}
        self.fids = {}
        self.scans = {}
        self.track_scans = track_scans
        if track_scans:
            runtime["nsdone"] = 0

    def annotate(self, record, state):
        acquisition = record.get("topspin_acquisition")
        receiver = (topspin_receiver_channel(record["topspin_receiver"]) if acquisition
                    else record.get("topspin_prescan_receiver"))
        if not receiver:
            return
        if acquisition and self.sizes[receiver] > 1:
            state["adc_memory_buffer"] = self.positions[receiver] + 1
        if self.runtime.get(TOPSPIN_DUMMY_COUNTS[receiver], 0) > 0:
            state["topspin_dummy"] = True
        elif acquisition and (group := record.get("topspin_mc_fid_group")) is not None:
            state["adc_fid_index"] = self.fids.get(group, 0)

    def advance(self, record, iteration):
        """Return the repeat candidate only when its counter changes are replayable."""
        finished = record.get("topspin_scan_finish")
        if finished:
            register = TOPSPIN_DUMMY_COUNTS[finished]
            if remaining := self.runtime.get(register, 0):
                self.runtime[register] = self.dummies[finished][self.positions[finished]] = remaining - 1
                iteration = None
        if self.track_scans and finished == 1:
            self.runtime["nsdone"] += 1
            if self.sizes[1] > 1:
                self.scans[self.positions[1]] = self.runtime["nsdone"]
                iteration = None
            elif iteration:
                iteration.increment("nsdone", 1)
        if preparation := record.get("topspin_scan_prepare"):
            receiver, count = preparation
            self.defaults[receiver] = self.runtime[TOPSPIN_DUMMY_COUNTS[receiver]] = count
            self.dummies[receiver].clear()
            if self.track_scans and receiver == 1:
                self.scans.clear()
                self.runtime["nsdone"] = -count
            iteration = None
        for receiver, advance in record.get("topspin_buffer_steps", ()):
            if self.sizes[receiver] == 1:
                continue
            position = (self.positions[receiver] + 1) % self.sizes[receiver] if advance else 0
            self.positions[receiver] = position
            initial = self.defaults[receiver]
            self.runtime[TOPSPIN_DUMMY_COUNTS[receiver]] = self.dummies[receiver].get(position, initial)
            if self.track_scans and receiver == 1:
                self.runtime["nsdone"] = self.scans.get(position, -initial)
        if (group := record.get("topspin_mc_fid_write")) is not None:
            self.fids[group] = self.fids.get(group, 0) + 1
            return None
        return iteration


def topspin_buffer_record(record, code):
    if '"' not in code and not code.startswith("#") and (steps := TOPSPIN_BUFFER_ACTION.findall(code)):
        return {**record, "topspin_buffer_steps": tuple((int(receiver or "1"), not reset) for reset, receiver in steps)}
    return record


def topspin_receiver_phase(actions):
    phase = re.search(r"\bph\d+\b(?!\s*:)", actions.partition(")")[0], re.I)
    return phase[0].casefold() if phase else None


def topspin_adc_actions(code):
    label = TOPSPIN_LABEL.match(code)
    body = code[label.end():] if label else code
    name = label[1] if label else None
    macros = list(TOPSPIN_ACQ_START.finditer(body))
    if macros and not TOPSPIN_ACQ_START.sub("", body).strip():
        return name, [("de", receiver, phase.casefold(), reference.casefold())
                      for receiver, reference, phase in (match.groups() for match in macros)]
    if body.startswith("("):
        parts = re.findall(r"\(([^()]*)\)", body)
        matches = [match for part in parts if (match := TOPSPIN_ADC.fullmatch(part.strip()))]
    else:
        matches = [match] if (match := TOPSPIN_ADC.fullmatch(body)) else []
    if matches:
        references = {channel: symbol.casefold() for symbol, channel in TOPSPIN_ADC_REFERENCE.findall(body)}
        return name, [(match[2], match[3], topspin_receiver_phase(match[4]), references.get(match[3] or "1"))
                      for match in matches]
    return None


def topspin_aq_duration(parameters, receiver):
    return parameters.get(f"aq{receiver}", parameters.get("aq"))


def topspin_dwell_controls(code):
    return tuple((str(channel), action) for channel, bit, enabled in realtime_bits(code)
                 if channel and (action := DWELL_OPERATIONS.get((bit, enabled))))


def topspin_dwell_setups(codes, adc_actions, controls):
    """Associate each externally started receiver with its preceding setup."""
    starts = set()
    setups = {}
    for index in range(len(codes) - 1, -1, -1):
        if cycle := TOPSPIN_SCAN_CYCLE.fullmatch(codes[index]):
            starts.discard(cycle["loop_receiver"] or cycle["single_receiver"] or "1")
        elif go := TOPSPIN_GO.fullmatch(codes[index]):
            starts.discard(go[3] or go[6] or "1")
        starts.update(channel for channel, action in controls[index] if action == "start")
        if adc_actions[index]:
            matched = {channel or "1" for _, channel, _, _ in adc_actions[index][1]} & starts
            if matched:
                setups[index] = matched
                starts.difference_update(matched)
    return setups


def topspin_scan_closer(record, target, group, receiver):
    return {**record, "text": f"lo to {target} times ns + {TOPSPIN_DUMMY_COUNTS[receiver]}",
            "source_text": record["text"], "loop_label": "Scans", "topspin_scan_end": group}


def topspin_scan_preparation(record, carrier, command, receiver, dummies):
    count = dummies if command.casefold() == "ze" else 0
    return {**record, "text": f"{carrier} rppall", "phase_reset_offset": -count,
            "topspin_scan_prepare": (int(receiver or "1"), count)}


def topspin_pulse(code, declared_pulses):
    if parenthesized := TOPSPIN_PAREN_PULSE.fullmatch(code):
        label, pulse, channel = parenthesized.groups()
        prefix = f"{label}, " if label else ""
        code = f"{prefix}{pulse.strip()}:f{channel or '1'}"
    if match := TOPSPIN_PULSE.fullmatch(code):
        name = duration_base(match[2].partition(":")[0]).casefold()
        if name in declared_pulses or re.fullmatch(r"p\d+", name):
            return match
    return None


def expand_topspin_acquisition(records, parameters):
    codes = [record["text"].partition(";")[0].strip() for record in records]
    adc_actions = [topspin_adc_actions(code) for code in codes]
    if not (any(adc_actions) or any(TOPSPIN_GO.fullmatch(code) for code in codes)):
        return records
    dwell_controls = [topspin_dwell_controls(code) for code in codes]
    dwell_setups = topspin_dwell_setups(codes, adc_actions, dwell_controls)
    dwell_receivers = set().union(*dwell_setups.values())
    declared_pulses = {match[1].casefold() for code in codes
                       if re.match(r"define\s+pulse\b", code, re.I) and (match := TIMING_DECLARATION.match(code))}
    labels = {}
    cycles = []
    for index, code in enumerate(codes):
        if label := re.match(r"(\w+)\s*,", code):
            labels[label[1]] = index
        if (cycle := TOPSPIN_SCAN_CYCLE.fullmatch(code)) and cycle["target"] in labels:
            cycles.append((labels[cycle["target"]], index))
    prepared = []
    dummies = parameters.get("ds", 0)
    dummies = int(dummies) if isinstance(dummies, (int, float)) and math.isfinite(dummies) and dummies >= 0 else 0
    for index, (record, code) in enumerate(zip(records, codes)):
        if actions := tuple((channel, action) for channel, action in dwell_controls[index] if channel in dwell_receivers):
            record = {**record, "topspin_dwell_actions": actions}
        if '"' not in code and not code.startswith("#") and (commands := TOPSPIN_RECPH.findall(code)):
            record = {**record, "topspin_receiver_phase_commands":
                      tuple((int(channel or "1"), symbol.casefold()) for channel, symbol in commands)}
        if match := TOPSPIN_PREPARE.fullmatch(code):
            label, delay, command, receiver = match.groups()
            prefix = f"{label}, " if label else ""
            prepared.append(topspin_scan_preparation(record, prefix + (delay or "3m"), command, receiver, dummies))
        elif match := TOPSPIN_GO.fullmatch(code):
            label, looped, loop_receiver, target, single, single_receiver, actions = match.groups()
            receiver = loop_receiver or single_receiver
            prefix = f"{label}, " if label else ""
            main, *finally_parts = re.split(r"\bfinally\b", actions, maxsplit=1, flags=re.I)
            scan_controls = rf_control_actions(main)
            final_controls = rf_control_actions(finally_parts[0]) if finally_parts else ()
            final_channels = {channel for _, channel in final_controls}
            tail_controls = tuple((command, channel) for command, channel in scan_controls
                                  if command not in {"do", "hd"} and not command.startswith("cpdhd")
                                  and channel not in final_channels)
            if phase := TOPSPIN_GO_PHASES.match(main):
                phases = tuple(symbol.casefold() for symbol in phase.groups() if symbol)
            else:
                phases = (phase,) if (phase := topspin_receiver_phase(main)) else ()
            channel = int(receiver or "1")
            prepared.append({**record, "text": f"{prefix}de", "topspin_prescan_receiver": channel})
            prepared.append({**record, "text": "aq_topspin", "topspin_acquisition": True,
                             "topspin_scan_group": index if looped else None,
                             "topspin_receiver": f"rx{receiver}" if receiver else "job0",
                             "topspin_go_phases": phases,
                             "rf_scan_controls": scan_controls, "rf_scan_start": True})
            advance_phase = (looped or single).casefold() in {"go", "gosc"}
            phase_step = " ippall" if advance_phase else ""
            prepared.append({**record, "text": TOPSPIN_SCAN_END_DELAY + phase_step, "topspin_scan_finish": channel,
                             "topspin_receiver_end": channel,
                             "rf_scan_controls": tail_controls, "rf_final_controls": final_controls})
            if looped:
                prepared.append(topspin_scan_closer(record, target, index, channel))
        elif actions := adc_actions[index]:
            label, receivers = actions
            prefix = f"{label}, " if label else ""
            delays = tuple(dict.fromkeys(delay for delay, _, _, _ in receivers))
            parallel = len(delays) > 1
            if carrier := next((delay for delay in delays if delay is not None), None):
                setup = {**record, "text": f"{prefix}{carrier}"}
                if parallel:
                    setup.update(topspin_adc_delay_group=(index, delays), source_text=record["text"])
                prepared.append(setup)
                prefix = ""
            group = next((end for start, end in cycles if start <= index < end), None)
            for delay, receiver, phase, reference in receivers:
                acquisition = {**record, "text": f"{prefix}aq_topspin", "topspin_acquisition": True,
                               "topspin_explicit_adc": True, "topspin_scan_group": group,
                               "topspin_dwell_setup": (receiver or "1") in dwell_setups.get(index, ()),
                               "topspin_receiver": f"rx{receiver}" if receiver else "job0",
                               "topspin_receiver_phase": phase, "topspin_adc_reference": reference}
                if parallel:
                    acquisition["topspin_adc_delay"] = (index, delay)
                prepared.append(acquisition)
                prefix = ""
        elif match := TOPSPIN_SCAN_CYCLE.fullmatch(code):
            label, delay, looped, loop_receiver, target, single, single_receiver = match.groups()
            receiver = loop_receiver or single_receiver or "1"
            prefix = f"{label}, " if label else ""
            phase_step = " ippall" if (looped or single).casefold() in {"rcyc", "eosc"} else ""
            prepared.append({**record, "text": f"{prefix}{delay or TOPSPIN_SCAN_END_DELAY}{phase_step}",
                             "topspin_scan_finish": int(receiver),
                             "topspin_receiver_end": int(receiver),
                             "topspin_dwell_end": receiver if receiver in dwell_receivers else None})
            if looped:
                prepared.append(topspin_scan_closer(record, target, index, int(receiver)))
        elif (wait := TOPSPIN_SINGLE_AQ.fullmatch(code)) or (parallel := TOPSPIN_PARALLEL_AQ.fullmatch(code)):
            label = (wait or parallel)[1]
            receivers = [wait[2]] if wait else re.findall(r"\baq([1-8])\b", parallel[2], re.I)
            duration = [topspin_aq_duration(parameters, receiver) for receiver in receivers]
            token = TOPSPIN_AQ_TOKEN + "_".join(receivers)
            parameters[token] = (max(duration)
                                 if all(isinstance(value, (int, float)) and math.isfinite(value) for value in duration)
                                 else None)
            prefix = f"{label}, " if label else ""
            prepared.append({**record, "text": prefix + token, "source_text": record["text"],
                             "rf_wait_controls": rf_control_actions(code),
                             "topspin_wait_label": ", ".join(f"aq{receiver}" for receiver in receivers)})
        elif actions := topspin_file_actions(code):
            prepared.append(topspin_buffer_record({**record, "topspin_file_actions": actions}, code))
            for command, receiver in TOPSPIN_INLINE_PREPARE.findall(code):
                prepared.append(topspin_scan_preparation(record, "0u", command, receiver, dummies))
        elif match := topspin_pulse(code, declared_pulses):
            label, pulse, phase, channel, channel_phase = match.groups()
            prefix = f"{label}, " if label else ""
            phase = phase or channel_phase
            pulse = f"{pulse} {phase}" if phase else pulse
            prepared.append({**record, "text": f"{prefix}({pulse}):f{channel or '1'}"})
        else:
            prepared.append(topspin_buffer_record(record, code))
    parameters.update(dict.fromkeys(TOPSPIN_DUMMY_COUNTS.values(), 0))
    parameters.setdefault("nsdone", 0)
    return prepared


@dataclass(frozen=True)
class ReceiverJob:
    index: int
    title: str
    complex_samples: int
    sweep_width_hz: float
    logical_channel: int
    receiver_gain: float | None = None

    @property
    def duration(self):
        return self.complex_samples / self.sweep_width_hz


def scan_tag_commands(records, raw):
    """Recognize the scan-tag macro and the receiver commands it expands to."""
    enabled = parameter_text(raw.get("ACQ_ScanTagsEnabled", "")).strip().casefold() not in {"no", "false", "0"}
    in_tag_module = False
    latched = False
    for record in records:
        text = record["text"]
        code, separator, comment = text.partition(";")
        if marker := SCAN_TAG_MODULE.match(text.lstrip()):
            in_tag_module = marker[1].casefold() == "begin"
            latched = False
        job = None
        if macro := ADC_TAG_END.fullmatch(code.strip()):
            label, job, delay = macro.groups()
            # The tag write and receiver completion share this delay.
            record = {**record, "text": f"{label}{delay} ADC_END_({job}){separator}{comment}", "source_text": text}
        elif in_tag_module:
            if SCAN_TAG_LATCH.search(code):
                latched = True
            elif latched and (end := ADC_END.search(code)):
                job = end[1]
                latched = False
        yield {**record, "scan_tag_job": job} if job and enabled else record


def receiver_rows(encoded, pattern):
    header = ARRAY_HEADER.match(encoded)
    if not header or not header[1].isdigit():
        return []
    rows = pattern.findall(encoded[header.end():])
    return rows if len(rows) == int(header[1]) else []


def receiver_job_rows(raw):
    rows = receiver_rows(raw.get("ACQ_jobs", ""), JOB_RECORD)
    declared = parameter_text(raw.get("ACQ_jobs_size", str(len(rows)))).strip()
    if not re.fullmatch(r"[0-9]+", declared):
        return []
    count = int(declared)
    return rows[:count] if count <= len(rows) else []


def receiver_numeric_fields(raw):
    """Expose the numeric columns of PV360 receiver records to PPG expressions."""
    jobs = receiver_job_rows(raw)
    filters = receiver_rows(raw.get("ACQ_RxFilterInfo", ""), FILTER_INFO_RECORD)
    if "ACQ_jobs" in raw or "ACQ_jobs_size" in raw:
        filters = filters[:len(jobs)]
    columns = {}
    for table, rows, fields in (
        ("ACQ_jobs", (row for row, _ in jobs), JOB_FIELDS),
        ("ACQ_RxFilterInfo", filters, FILTER_INFO_FIELDS),
    ):
        entries = [row.split(",") for row in rows]
        if not entries or any(len(row) != len(fields) for row in entries):
            continue
        for field, column in zip(fields, zip(*entries), strict=True):
            values = []
            for value in column:
                try:
                    number = float(value)
                except ValueError:
                    number = math.nan
                values.append(number if math.isfinite(number) else None)
            columns[f"{table}.{field}"] = values
    for field, target in (("ACQ_jobs.size", "ACQ_jobs.scanSize"),
                          ("ACQ_RxFilterInfo.minTime", "ACQ_RxFilterInfo.waitTime")):
        if target in columns:
            columns[field] = columns[target]
    return columns


def receiver_jobs(raw):
    """Resolve active PV360 receiver jobs by title, retaining their hardware indices."""
    jobs = {}
    aliases = {}
    for index, (numbers, title) in enumerate(receiver_job_rows(raw)):
        fields = numbers.split(",")
        if len(fields) != 8:
            continue
        try:
            scan_size = int(fields[0])
            width = float(fields[5])
            channel = int(fields[7])
        except ValueError:
            continue
        if channel <= 0 or scan_size < 2 or scan_size % 2 or not math.isfinite(width) or width <= 0:
            continue
        try:
            gain = float(fields[4])
        except ValueError:
            gain = None
        job = ReceiverJob(index, title, scan_size // 2, width, channel,
                          gain if gain is not None and math.isfinite(gain) and gain > 0 else None)
        if not math.isfinite(job.duration):
            continue
        jobs[f"job{index}"] = job
        if alias := title.casefold():
            aliases.setdefault(alias, []).append(job)
    for title, entries in aliases.items():
        if len(entries) == 1:
            jobs[title] = entries[0]
        else:
            jobs.pop(title, None)
    return jobs


def receiver_gain_values(tokens):
    if not all(re.fullmatch(NUMBER, token) for token in tokens):
        return ()
    values = tuple(map(float, tokens))
    return values if all(math.isfinite(value) and value > 0 for value in values) else ()


def receiver_gain_changes(code, lists, positions):
    for symbol, index, channel in RECEIVER_GAIN_USE.findall(code):
        name = symbol.casefold()
        if name in lists:
            values = lists[name]
            position = int(index) if index else positions.get(name, 0)
            yield channel, symbol, values[position % len(values)] if values else None


def receiver_reference_symbol(code):
    if source := ADC_INIT_REFERENCE.search(code):
        return source[1].casefold()
    if setup := ADC_SETUP.search(code):
        job = setup[1].casefold()
        return next((symbol.casefold() for symbol, target in ADC_EXPANDED_REFERENCE.findall(code)
                     if target.casefold() == job), None)
    return None


def attach_receiver_instructions(event, record, structure, switch, gain_changes):
    """Bind job switches, receiver settings and file writes to their actual execution point."""
    for key in ("topspin_dwell_actions", "topspin_dwell_end", "topspin_file_writes"):
        if value := record.get(key):
            event[key] = value
    if phase := record.get("runtime_receiver_phase_setups"):
        event["receiver_phase_setups"] = phase
    if gain_changes:
        event["receiver_gain_changes"] = gain_changes
    jobs = structure.get("receiver_jobs", {})
    if switch:
        name = switch[1]
        job = jobs.get(name.casefold())
        event["receiver_switch"] = (job.title or name) if job else name
        if job:
            event["pv_receiver_action"] = "switch", job
            if job.receiver_gain is not None:
                event["receiver_job_gain"] = job.receiver_gain
    if name := record.get("scan_tag_job"):
        job = jobs.get(name.casefold())
        tags = record.get("runtime_scan_tags", (None,) * len(SCAN_TAG_COUNTERS))
        event["scan_tags"] = ((job.title or name) if job else name, tags)
    if not record.get("topspin_acquisition"):
        return
    event.update(topspin_acquisition=True, topspin_dummy=record.get("topspin_dummy", False),
                 topspin_explicit_adc=record.get("topspin_explicit_adc", False),
                 topspin_dwell_setup=record.get("topspin_dwell_setup", False),
                 topspin_receiver=record.get("topspin_receiver", "job0"),
                 adc_phase_symbol=record.get("topspin_receiver_phase"))
    if parallel_delay := record.get("topspin_adc_delay"):
        event["topspin_adc_delay"] = parallel_delay
    for key in ("adc_fid_index", "adc_memory_buffer"):
        if key in record:
            event[key] = record[key]


def attach_receiver_timing(event, record, parameters, resolve):
    """Account for parallel ADC setup delays and events scheduled before the first sample."""
    if wait := record.get("topspin_wait_label"):
        event.update(duration_token=wait, text=record["source_text"])
    if setup := record.get("topspin_adc_delay_group"):
        group, delays = setup
        resolved = {delay: 0.0 if delay is None else resolve(delay) for delay in delays}
        known = [duration for duration in resolved.values() if duration is not None]
        event.update(duration=max(known, default=None), duration_token="ADC setup", text=record["source_text"],
                     topspin_adc_setup=(group, resolved), adc_setup_time_unavailable=len(known) != len(resolved))
    channel = record.get("topspin_prescan_receiver")
    if not channel or event.get("duration") is None:
        return
    timing = record.get("runtime_timing", {})
    actions = []
    for delay in TOPSPIN_PRESCAN_ACTIONS:
        if delay == "deadc" and record.get("topspin_dummy"):
            continue
        remaining = timing.get(delay, parameters.get(delay))
        if isinstance(remaining, (int, float)) and 0 <= remaining <= event["duration"]:
            actions.append((delay, remaining))
    if actions:
        event["topspin_prescan"] = channel, actions


def attach_receiver_gates(events, structure, *, continuation=None):
    """Attach the selected receiver gate to each active acquisition instruction."""
    jobs = structure.get("receiver_jobs", {})
    multiple_jobs = len({job.index for job in jobs.values()}) > 1
    parameters = structure.get("parameters", {})
    nominal_ms = parameters.get("PVM_SpecAcquisitionTime", parameters.get("PVM_AcquisitionTime"))
    nominal_duration = (nominal_ms * 1e-3 if not structure.get("receiver_job_table_present")
                        and isinstance(nominal_ms, (int, float))
                        and math.isfinite(nominal_ms) and nominal_ms > 0 else None)

    def job_key(token):
        name = token.casefold()
        return jobs[name].index if name in jobs else name

    def job_duration(token):
        if job := jobs.get(token.casefold()):
            return job.duration
        return nominal_duration if job_key(token) == "job0" else None

    instructions = [(event, event["text"].partition(";")[0])
                    for event in events if event["kind"] in ("acquisition", "gradient", "epi_readout", "rf")]
    instructions = [(event, code) for event, code in instructions
                    if event["kind"] != "rf" or PARALLEL_ADC.search(code)]
    gated_jobs = {job_key(gate[1]) for _, code in instructions if (gate := ADC_GATE.search(code) or PARALLEL_ADC.search(code))}
    pending = {} if continuation is None else continuation.setdefault("pending", {})
    if continuation is not None:
        gated_jobs.update(continuation["gated_jobs"])
    for event, code in instructions:
        if event["kind"] == "epi_readout":
            setup = ADC_SETUP.search(code)
            windows = event["acquisition_windows"]
            if setup and len(windows) == 1 and (job := jobs.get(setup[1].casefold())) is not None:
                start, end = windows[0]
                event.update(adc_start=setup[1], adc_gate=end - start, adc_gate_offset=start - event["start"],
                             adc_phase=event.get("adc_setup_phase"), pv_receiver_action=("start", job))
            continue
        if event.get("topspin_acquisition"):
            receiver = event.get("topspin_receiver", "job0")
            duration = topspin_aq_duration(parameters, receiver.removeprefix("rx") if receiver.startswith("rx") else "1")
            if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
                duration = None
            explicit = event.get("topspin_explicit_adc")
            event["duration"] = 0.0 if explicit else duration or 0.0
            if explicit:
                event.pop("duration_token", None)
            if event.get("topspin_dwell_setup"):
                event["adc_phase"] = event.get("adc_setup_phase")
                continue
            if event.get("topspin_dummy"):
                event["kind"] = "delay"
                if not explicit:
                    event["duration_token"] = "aq"
            else:
                event.update(adc_start=receiver, adc_gate=duration)
                if phase := event.get("adc_setup_phase"):
                    event["adc_phase"] = phase
            continue
        acquisition = ACQUIRE.search(code)
        parallel_gate = PARALLEL_ADC.search(code)
        gate = ADC_GATE.search(code) or parallel_gate
        start = gate or acquisition
        if start:
            token = start[1]
            key = job_key(token)
            recorded_duration = event.get("adc_gate")
            duration = recorded_duration or job_duration(token)
            if not recorded_duration and token.casefold() not in jobs and duration is not None:
                event["adc_nominal_duration"] = True
            # When the program gates this job explicitly, bare aq can
            # wait through an unacquired echo or alongside a running gate.
            if gate or key not in gated_jobs:
                event.update(adc_start=token, adc_gate=duration)
                if job := jobs.get(token.casefold()):
                    if multiple_jobs:
                        event["adc_job_title"] = job.title or token
                    if gate:
                        event["pv_receiver_action"] = "start", job
                if (setup := pending.pop(key, None)) is not None:
                    event["adc_phase"] = setup.get("adc_setup_phase")
                    if reference := setup.get("adc_synth_reference"):
                        event["adc_synth_reference"] = reference
            if parallel_gate and duration is not None:
                if "rf_pulses" not in event:
                    event["rf_pulses"] = [dict(event)]
                event["parallel_adc_duration"] = duration
                event["duration"] = max(event.get("duration") or 0., duration)
            elif acquisition:
                wait = duration if job_key(acquisition[1]) == key else job_duration(acquisition[1])
                if wait is not None:
                    event["duration"] = (max(event.get("duration") or 0., wait)
                                         if event["kind"] == "gradient" else wait)
                elif event.get("duration") is None:
                    event["duration"] = 0.0
            elif gate and (not (delay := event.get("duration_token")) or ADC_GATE.fullmatch(delay)):
                event.pop("duration_token", None)
                event.setdefault("duration", 0.0)
        elif (end := ADC_END.search(code)):
            pending.pop(job_key(end[1]), None)
            if not (delay := event.get("duration_token")) or ADC_END.fullmatch(delay):
                event.pop("duration_token", None)
                event.setdefault("duration", 0.0)
            if job := jobs.get(end[1].casefold()):
                event["pv_receiver_action"] = "end", job
        elif (setup_token := ADC_SETUP.search(code)):
            pending[job_key(setup_token[1])] = event
            event.setdefault("duration", 0.0)
            if job := jobs.get(setup_token[1].casefold()):
                event["pv_receiver_action"] = "setup", job
            if ADC_RINGDOWN.search(code):
                de = parameters.get("de")
                if isinstance(de, (int, float)) and math.isfinite(de) and de >= 0:
                    # The receiver and synthesizer setup groups run in parallel.
                    event["duration"] = max(event["duration"] or 0., de)
                    if de > 0:
                        event.setdefault("duration_token", "de")
                else:
                    event["adc_setup_time_unavailable"] = True


def receiver_timing_issues(scheduled, filter_waits_us):
    """Compare explicit PV360 receiver commands with the known scheduled intervals."""
    starts = {}
    stops = {}
    issues = {}
    for index, (event, time, _) in enumerate(scheduled):
        if receiver := event.get("pv_receiver_action"):
            command, job = receiver
            channel = job.logical_channel
            if command == "end":
                if (start := starts.pop(job.index, None)) is not None:
                    elapsed = time - start
                    if elapsed + 1e-12 < job.duration:
                        issues[index] = "sampling", job, elapsed, job.duration
                if job.index < len(filter_waits_us):
                    wait = filter_waits_us[job.index]
                    if isinstance(wait, (int, float)) and math.isfinite(wait) and wait > 0:
                        stops[channel] = time, wait * 1e-6, job
            else:
                if stop := stops.pop(channel, None):
                    stopped, wait, previous = stop
                    elapsed = time - stopped
                    if elapsed + 1e-12 < wait:
                        issues[index] = "filter", previous, elapsed, wait
                if command == "start":
                    starts[job.index] = time
        if ((event.get("duration") is None and (event.get("duration_token")
                or event["kind"] in {"rf", "acquisition", "gradient"}))
                or event.get("adc_setup_time_unavailable") or event.get("trigger")
                or event.get("execution_control", (None, None, False))[2]
                or (event["kind"] == "loop" and not event.get("expanded") and event.get("count") != 1)):
            starts.clear()
            stops.clear()
    return issues


@dataclass
class TopSpinDwellReceiver:
    setup: dict | None = None
    held: bool | None = False
    remaining: float | None = 0.0
    opened: float | None = None
    first_window: bool = True


def topspin_receiver_channel(receiver):
    return int(receiver[2:]) if receiver.startswith("rx") else 1


def topspin_receiver_phase_segments(scheduled, windows):
    """Split display windows where the reference phase changes, preserving dwell quotas."""
    setups = {}
    changes = {}
    for event, start, end in scheduled:
        if event.get("topspin_explicit_adc"):
            setups[topspin_receiver_channel(event["topspin_receiver"])] = event
        for channel, symbol, degrees, delay in event.get("adc_reference_updates", ()):
            setup = setups.get(channel)
            if setup and (cycle := setup.get("adc_cycle_phase")):
                time = start + delay if delay is not None else end
                phase = (f"{cycle[0]} {symbol}", (cycle[1] + degrees) % 360)
                changes.setdefault(setup["record_index"], []).append((time, phase))

    segments = []
    for event, start, end in chain(scheduled, windows):
        updates = changes.get(event["record_index"])
        if not (updates and event.get("topspin_explicit_adc") and (duration := event.get("adc_gate"))):
            segments.append((event, start, end))
            continue
        limit = start + duration
        index = bisect_right(updates, start + 1e-12, key=lambda update: update[0])
        stop = bisect_right(updates, limit - 1e-12, key=lambda update: update[0])
        phase = updates[index - 1][1] if index else event.get("adc_phase")
        left = start
        for boundary, next_phase in updates[index:stop]:
            if boundary > left + 1e-12:
                segments.append(({**event, "adc_gate": boundary - left, "adc_phase": phase}, left, left))
            left, phase = boundary, next_phase
        segments.append(({**event, "adc_gate": limit - left, "adc_phase": phase}, left, end if left == start else left))
    return segments


def topspin_dwell_windows(scheduled, parameters):
    """Schedule digitally gated acquisition time without consuming time during a hold."""
    if not any(event.get("topspin_dwell_setup") for event, _, _ in scheduled):
        return []
    windows = []
    timeline, cuts = scheduled_loop_cuts(scheduled)

    def add_window(state, left, duration):
        event = state.setup
        receiver = event["topspin_receiver"]
        window = {**event, "kind": "acquisition", "duration": 0.0, "adc_start": receiver, "adc_gate": duration,
                  "adc_phase": event.get("adc_phase") if state.first_window else None}
        windows.append((window, left, left))
        state.first_window = False

    def close(state, time):
        if state.opened is None:
            return
        duration = min(max(0.0, time - state.opened), state.remaining)
        if duration > 1e-12:
            add_window(state, state.opened, duration)
            state.remaining -= duration
        state.opened = None

    def open_gate(state, time):
        if state.held is not False or state.opened is not None:
            return
        if state.remaining is None:
            add_window(state, time, None)
            state.remaining = 0.0
        elif state.remaining > 1e-12:
            state.opened = time

    def apply_event(event, start, receivers, initial_hold):
        if event.get("topspin_dwell_setup"):
            receiver = event["topspin_receiver"].removeprefix("rx") if event["topspin_receiver"] != "job0" else "1"
            state = receivers.setdefault(receiver, TopSpinDwellReceiver(held=initial_hold))
            close(state, start)
            state.setup = event
            state.remaining = 0.0
        if (receiver := event.get("topspin_dwell_end")) and receiver in receivers:
            state = receivers[receiver]
            close(state, start)
            state.setup = None
            state.remaining = 0.0
        for receiver, action in event.get("topspin_dwell_actions", ()):
            state = receivers.setdefault(receiver, TopSpinDwellReceiver(held=initial_hold))
            if action == "hold":
                close(state, start)
                state.held = True
            elif action == "release":
                state.held = False
                open_gate(state, start)
            elif state.setup and not state.setup.get("topspin_dummy"):
                close(state, start)
                duration = topspin_aq_duration(parameters, receiver)
                state.remaining = duration if isinstance(duration, (int, float)) and 0 < duration < math.inf else None
                state.first_window = True
                open_gate(state, start)
    boundaries = [0, *cuts, len(timeline)]
    for section, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
        receivers = {}
        boundary_time = timeline[right][1] if right < len(timeline) else math.inf
        for event, start, _ in sorted(timeline[left:right], key=lambda row: row[1]):
            apply_event(event, start, receivers, False if section == 0 else None)
        for state in receivers.values():
            close(state, boundary_time)
    return windows
