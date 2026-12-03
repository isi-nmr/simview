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


class ProgramAcquisitionView:
    """Attach the selected receiver gate to each active acquisition instruction."""

    def build_full_ppg_schematic_events(self):
        events = super().build_full_ppg_schematic_events()
        jobs = self.pulseProgramStructure.get("receiver_jobs", {})
        if not jobs:
            return events

        pending = {}
        for event in events:
            if event["kind"] not in ("acquisition", "gradient"):
                continue
            code = event["text"].partition(";")[0].strip()
            acquisition = ACQUIRE.search(code)
            gate = ADC_GATE.search(code)
            start = gate or acquisition
            if start and (job := jobs.get(start[1].casefold())) is not None:
                duration = event.get("adc_gate") or job.duration
                event["adc_gate"] = duration
                event["adc_job"] = job
                # The aq instruction blocks. A stand-alone dwgen only starts
                # the receiver, so the surrounding instruction keeps its time.
                if acquisition:
                    event["duration"] = (max(event.get("duration") or 0., duration)
                                         if event["kind"] == "gradient" else duration)
                if (setup := pending.pop(job.index, None)) is not None:
                    setup["paired_adc_gate"] = True
            elif (setup_token := ADC_SETUP.search(code)) and (job := jobs.get(setup_token[1].casefold())) is not None:
                pending[job.index] = event
                event["adc_setup"] = True
            if (end := ADC_END.search(code)) and (job := jobs.get(end[1].casefold())) is not None:
                pending.pop(job.index, None)
                event["adc_end"] = True
            if (event.get("adc_setup") or event.get("adc_end")) and event.get("duration") is None and not event.get("duration_token"):
                event["duration"] = 0.0
        return events
