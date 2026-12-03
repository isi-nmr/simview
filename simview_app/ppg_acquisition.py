"""Resolve PPG acquisition windows using the receiver jobs selected by the method."""

from dataclasses import dataclass
import math
import re

from .ppg_jcamp import ARRAY_HEADER

JOB_RECORD = re.compile(r"\(([^()<>]*),\s*<([^<>]*)>\s*\)")
ADC_SETUP = re.compile(r"\badc_(?:init_\s*\(\s*)?(\w+)\b", re.I)
ADC_GATE = re.compile(r"\b(?:dwgen_|adc_start_\s*\(\s*)(\w+)\b", re.I)
ACQUIRE = re.compile(r"\baq_(?:\s*\(\s*)?(\w+)\b", re.I)
ADC_END = re.compile(r"\b(?:eoscnpzbwrif_|adc_end_\s*\(\s*)(\w+)\b", re.I)
ADC_SETUP_PHASE = re.compile(r"\badc_(?:init_\s*\(\s*)?\w+(?:\s*,\s*|\s+)(\w+)\b", re.I)


@dataclass(frozen=True)
class ReceiverJob:
    index: int
    title: str
    complex_samples: int
    sweep_width_hz: float

    @property
    def duration(self):
        return self.complex_samples / self.sweep_width_hz


def receiver_jobs(encoded):
    """Read the PV360 ACQ_jobs rows while retaining hardware job indices."""
    header = ARRAY_HEADER.match(encoded)
    if not header or not header[1].isdigit():
        return {}
    rows = JOB_RECORD.findall(encoded[header.end():])
    if len(rows) != int(header[1]):
        return {}

    jobs = {}
    aliases = {}
    for index, (numbers, title) in enumerate(rows):
        fields = numbers.split(",")
        if len(fields) != 8:
            continue
        try:
            scan_size = int(fields[0])
            width = float(fields[5])
        except ValueError:
            continue
        if scan_size < 2 or scan_size % 2 or not math.isfinite(width) or width <= 0:
            continue
        job = ReceiverJob(index, title, scan_size // 2, width)
        if not math.isfinite(job.duration):
            continue
        jobs[f"job{index}"] = job
        if alias := title.casefold():
            aliases.setdefault(alias, []).append(job)
    jobs.update({alias: entries[0] for alias, entries in aliases.items() if len(entries) == 1 and alias not in jobs})
    return jobs


def attach_receiver_gates(events, structure):
    """Attach the selected receiver gate to each active acquisition instruction."""
    jobs = structure.get("receiver_jobs", {})
    parameters = structure.get("parameters", {})
    nominal_ms = parameters.get("PVM_SpecAcquisitionTime", parameters.get("PVM_AcquisitionTime"))
    nominal_duration = (nominal_ms * 1e-3 if isinstance(nominal_ms, (int, float))
                        and math.isfinite(nominal_ms) and nominal_ms > 0 else None)

    def job_key(token):
        name = token.casefold()
        return jobs[name].index if name in jobs else name

    instructions = [(event, event["text"].partition(";")[0])
                    for event in events if event["kind"] in ("acquisition", "gradient")]
    gated_jobs = {job_key(gate[1]) for _, code in instructions if (gate := ADC_GATE.search(code))}
    pending = {}
    for event, code in instructions:
        acquisition = ACQUIRE.search(code)
        gate = ADC_GATE.search(code)
        start = gate or acquisition
        if start:
            token = start[1]
            key = job_key(token)
            job = jobs.get(token.casefold())
            duration = event.get("adc_gate") or (job.duration if job else None)
            if duration is None and key == "job0" and nominal_duration is not None:
                duration = nominal_duration
                event["adc_nominal_duration"] = True
            # When the program gates this job explicitly, bare aq can
            # wait through an unacquired echo or alongside a running gate.
            if gate or key not in gated_jobs:
                event.update(adc_start=token, adc_gate=duration)
                if (setup := pending.pop(key, None)) is not None:
                    event["adc_phase"] = setup.get("adc_setup_phase")
            if acquisition and duration is not None:
                event["duration"] = (max(event.get("duration") or 0., duration)
                                     if event["kind"] == "gradient" else duration)
            elif acquisition and event.get("duration") is None:
                event["duration"] = 0.0
        elif (end := ADC_END.search(code)):
            pending.pop(job_key(end[1]), None)
            event.setdefault("duration", 0.0)
        elif (setup_token := ADC_SETUP.search(code)):
            pending[job_key(setup_token[1])] = event
            event.setdefault("duration", 0.0)
