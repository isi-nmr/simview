"""RF sample and phase handling for the sequence schematic."""

from collections.abc import Mapping

import numpy as np

from .pulse_program.ppg_rf import schedule_rf_trains


def schematic_rf_channels(channels: list[list[dict]]) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    signals: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for channel in channels:
        for line in channel:
            key = str(line.get("key", "")).lower()
            if str(line.get("type", "")).upper() != "NCO" or key not in {"am", "p0", "p1", "p2"}:
                continue
            times = np.asarray(line.get("t", []), dtype=float)
            values = np.asarray(line.get("data", []), dtype=float)
            if times.size and times.shape == values.shape:
                signals.setdefault(str(line.get("ind", "1")), {})[key] = (times, values)
    return signals


def recorded_rf_phase(signals: Mapping[str, tuple[np.ndarray, np.ndarray]], times: np.ndarray) -> np.ndarray | None:
    """Sample the recorded transmitter phase registers with a zero-order hold."""
    components = [signals[key] for key in ("p0", "p1", "p2") if key in signals]
    if not components:
        return None
    phase = np.zeros_like(times, dtype=float)
    for timestamps, values in components:
        indices = timestamps.searchsorted(times, side="right") - 1
        valid = indices >= 0
        phase[valid] += values[indices[valid]]
    return np.mod(phase, 360.0)


def compiled_rf_shape(event: dict, structure: dict) -> tuple[int, dict] | None:
    """Find a unique registered RF shape for a program instruction."""
    shape_name = event.get("rf_shape")
    channel = event.get("rf_channel")
    list_pointer = structure.get("rf_shape_list_instructions", {}).get(event.get("internal_line"))
    if list_pointer is None and (schedule := structure.get("rf_shape_schedules", {}).get(shape_name)):
        shape = schedule[event.get("rf_shape_index", 0) % len(schedule)]
        return (0, shape) if shape is not None else None
    candidates = [
        (nco, variant)
        for (name, nco), variants in structure.get("rf_shapes", {}).items()
        for variant in variants
        if (name == shape_name if list_pointer is None else variant.get("shape_list") == list_pointer)
        and variant.get("channel") in (None, channel)
    ]
    matching_channel = [(nco, shape) for nco, shape in candidates if shape.get("channel", nco) == channel]
    candidates = matching_channel or candidates
    if list_pointer is not None:
        first = [(nco, shape) for nco, shape in candidates if shape.get("shape_index") == 0]
        if len(first) != 1 or len({nco for nco, _ in candidates}) != 1:
            return None
        nco, shape = first[0]
        schedule = {**shape, "schedule_size": len(candidates)}
        powers = [entry["power_watts"] for _, entry in candidates if "power_watts" in entry]
        if len(powers) == len(candidates):
            schedule["power_range_watts"] = min(powers), max(powers)
        return nco, schedule
    # Named shape instructions address the single registry entry, even if a
    # separate schedule uses the same hardware shape name and duration.
    first_entries = [candidate for candidate in candidates if candidate[1].get("shape_index", 0) == 0]
    candidates = first_entries or candidates
    duration = event.get("duration")
    if len(candidates) > 1 and isinstance(duration, (int, float)):
        candidates = [
            (nco, shape) for nco, shape in candidates if np.isclose(duration, shape["duration"], atol=1e-7, rtol=1e-4)
        ]
    return candidates[0] if len(candidates) == 1 else None


def _refresh_train_timing(event):
    """Align the receiver reference with the end of each compiled phase segment."""
    trains = event["rf_trains"]
    event["duration"] = schedule_rf_trains(trains)
    phase_ends = {segment["phase_setting_channel"]: segment["phase_setting_end"]
                  for _, track in trains for segment in track if "phase_setting_channel" in segment}
    if not phase_ends:
        return
    for key in ("phase_setup", "adc_reference_updates"):
        if updates := event.get(key):
            event[key] = tuple((channel, symbol, degrees, phase_ends.get(channel, delay))
                               for channel, symbol, degrees, delay in updates)


def prepare_schematic_rf(events, structure, timeline=None, channels=()):
    """Fill compiled pulse durations before laying out trains and matching recorded envelopes."""
    candidates = []
    for event in events:
        if event["kind"] != "rf":
            continue
        for pulse in event.get("rf_pulses", (event,)):
            compiled = pulse["compiled_rf"] = compiled_rf_shape(pulse, structure)
            if compiled is not None and not pulse.get("duration"):
                pulse["duration"] = compiled[1]["duration"]
            if pulse is event and (compiled is None or compiled[1]["phase"] is None):
                candidates.append(pulse)
        if "rf_trains" in event:
            _refresh_train_timing(event)
        elif "rf_pulses" in event:
            event["duration"] = max(pulse.get("duration") or 0.0 for pulse in event["rf_pulses"]) or None
        if receiver_span := event.get("parallel_adc_duration"):
            event["duration"] = max(event.get("duration") or 0., receiver_span)
    if not candidates or timeline is None:
        return {}
    return recorded_rf_envelopes(candidates, timeline, schematic_rf_channels(channels))


def cpd_envelope(selector, channel, structure):
    """Resolve a CPD shape in the saved TopSpin table or the ParaVision RF registry."""
    if name := structure.get("cpd_shape_names", {}).get(selector):
        samples = structure.get("cpd_shapes", {}).get(name)
        return (name, *samples) if samples is not None else None
    compiled = compiled_rf_shape({"rf_shape": selector, "rf_channel": channel}, structure)
    if compiled:
        _, shape = compiled
        if shape.get("phase") is not None and len(shape["amplitude"]) == len(shape["phase"]) > 0:
            return shape.get("source_waveform", selector), shape["amplitude"], shape["phase"]
    return None


def cpd_waveform_samples(envelope, pulse, left, right, *, limit=128):
    """Clip the sampled waveform to the visible prefix of its programmed duration."""
    _, amplitude, phase = envelope
    dwell = pulse.duration / len(amplitude)
    count = min(len(amplitude), int(np.ceil((right - left) / dwell)))
    stride = max(1, (count + limit - 1) // limit)
    indices = np.arange(0, count, stride)
    starts = left + indices * dwell
    indices = indices[starts < right]
    return np.r_[left + indices * dwell, right], amplitude[indices], np.mod(phase[indices] + pulse.phase, 360)


def recorded_rf_envelopes(
    events: list[dict], timeline: tuple | None, signals: dict[str, dict],
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    """Find complete recorded RF profiles by their precompiled instruction number."""
    expected = {
        event["internal_line"]: event for event in events
        if event.get("internal_line") is not None and (event.get("duration") or 0) > 0
    }
    if not expected or not signals or timeline is None:
        return {}
    times, lines = map(np.asarray, timeline)
    if times.ndim != 1 or times.size < 2 or times.shape != lines.shape:
        return {}
    boundaries = np.r_[0, np.flatnonzero(lines[1:] != lines[:-1]) + 1, times.size - 1]
    envelopes = {}
    for first, last in zip(boundaries[:-1], boundaries[1:], strict=True):
        line = int(lines[first])
        if line not in expected or line in envelopes:
            continue
        event = expected[line]
        start = float(times[first])
        duration = float(event["duration"])
        if float(times[last]) - start < duration * 0.98:
            continue
        end = min(float(times[last]), start + duration)
        candidates = []
        for nco, channels in signals.items():
            if "am" not in channels:
                continue
            timestamps, amplitude = channels["am"]
            left, right = timestamps.searchsorted([start, end])
            samples = amplitude[left:right]
            if samples.size and (peak := np.max(np.abs(samples))) > 0:
                candidates.append((nco, timestamps[left:right], samples / peak))
        channel_matches = [candidate for candidate in candidates if candidate[0] == str(event.get("rf_channel"))]
        candidates = channel_matches or candidates
        if len(candidates) != 1:
            continue
        nco, timestamps, amplitude = candidates[0]
        sample_times = np.r_[start, timestamps, end]
        magnitude = np.r_[0.0, amplitude, amplitude[-1]]
        phase = recorded_rf_phase(signals[nco], sample_times)
        envelopes[line] = ((sample_times - start) / duration, magnitude, phase)
        if len(envelopes) == len(expected):
            break
    return envelopes
