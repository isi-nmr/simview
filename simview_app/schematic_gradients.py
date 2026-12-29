"""Carry gradient levels and incomplete ramps across pulse-program display intervals."""

from bisect import bisect_left

import numpy as np
import pyqtgraph as pg

from .schematic_cursor import cursor_samples

GRADIENTS = ("Gx", "Gy", "Gz")
GRADIENT_COLORS = ("#15803d", "#dc2626", "#2563eb")
LANE_HEIGHT = 0.42
UNRESOLVED_HEIGHT = 0.12


def _fraction(percent):
    return float(np.clip(percent / 100., -1., 1.)) if percent is not None and np.isfinite(percent) else None


def _height(value):
    return UNRESOLVED_HEIGHT if value is None else LANE_HEIGHT * value


def _targets(viewer, event, states, lanes):
    """Choose one source of targets per instruction, then skip unchanged zero axes."""
    options = {option.casefold() for option in event["gradient_options"]}
    components = event["gradient_components"]
    if "xyzb0" in options and len(components) == 4:
        components = components[:3]
    direct = len(components) == 3 and not options & {"magnet_coord", "rps_coord"}
    if len(components) == 1:
        components = components * 3
    off = event["gradient_command"] in {"grad_off", "groff"}
    shaped = event["gradient_command"] == "grad_shape"
    phase_indices = event.get("phase_encode_indices", [0])
    indexed_lists = event.get("indexed_gradient_lists", ())
    list_indices = event.get("gradient_list_indices")

    resolved = {}

    def resolve(axis, component, phase):
        key = axis, phase
        if key not in resolved:
            resolved[key] = viewer.resolve_ppg_gradient_component(
                component, axis, phase, indexed_lists=indexed_lists, list_indices=list_indices,
            )
        return resolved[key]

    compiled = None if off else event.get("compiled_ramped_target")
    # Source expressions can select loop variants absent from the capture.
    if (compiled is not None and not shaped and len(components) == 3
            and (indexed_lists or not viewer.pulseProgramStructure.get("output"))
            and all(resolve(i, c, k) is not None for i, c in enumerate(components) for k in phase_indices)):
        compiled = None

    values = None
    if (programmed := event.get("programmed_gradient_targets")) is not None:
        values = [[_fraction(value) for value in axis] for axis in programmed]
    elif compiled is not None:
        indices = {
            length: viewer.representative_gradient_indices([v for v in compiled if v.size == length], length)
            for length in {v.size for v in compiled}
        }
        values = [np.clip(v[indices[v.size]], -1., 1.).tolist() for v in compiled]

    for i, axis in enumerate(GRADIENTS):
        if axis not in lanes:
            continue
        component = components[i] if len(components) == 3 else "G"
        zero = component in {"0", "0.0"}
        active = any(level is None or abs(level) > 1e-12 for level in states[i])
        if off and not active:
            continue
        if values is not None:
            targets = values[i]
            if not active and not any(target is None or target for target in targets):
                continue
        elif not active and direct and zero:
            continue
        elif off or zero:
            targets = [0.0]
        else:
            targets = [_fraction(resolve(i, component, k)) for k in phase_indices]
        yield i, component, targets, compiled is not None, shaped and compiled is None


class GradientTraces:
    """Track physical timing separately from the compressed diagram coordinates."""

    def __init__(self, viewer, plot, lanes, physical_edges, display_time, placeholder_pen, event_times):
        self.viewer = viewer
        self.plot = plot
        self.lanes = lanes
        self.physical_edges = physical_edges
        self.display_time = display_time
        self.placeholder = placeholder_pen
        self.event_times = event_times
        self.states = [[0.0] for _ in GRADIENTS]
        self.ramp_ends = [0.0] * 3
        self.pens = [pg.mkPen(color, width=1.1) for color in GRADIENT_COLORS]

    def _hold_level(self, i, start, end, value, *, placeholder=False, tooltip=None):
        axis = GRADIENTS[i]
        pen = self.placeholder if placeholder or value is None else self.pens[i]
        hold = self.plot.plot([start, end], [self.lanes[axis] + _height(value)] * 2, pen=pen)
        hold.setProperty("ppgGradientAxis", axis)
        cursor_samples(hold, axis, [start, end], [100 * value] * 2 if value is not None else "Unresolved", "%")
        if tooltip is not None:
            hold.setToolTip(tooltip)
        elif value is None:
            hold.setToolTip("Gradient hold: amplitude unresolved. Dashed trace is a placeholder.")

    def hold(self, left, right):
        for i, levels in enumerate(self.states):
            start = max(left, self.ramp_ends[i])
            if GRADIENTS[i] not in self.lanes or start >= right:
                continue
            for value in dict.fromkeys(levels):
                if value is not None and abs(value) <= 1e-12:
                    continue
                self._hold_level(i, start, right, value)

    def _sampled(self, event, left, right, start, times, samples, origin):
        return self.viewer.render_recorded_ppg_gradient(
            self.plot, event, left, right, (times, samples), self.states, GRADIENT_COLORS, self.lanes,
            origin=origin, sample_positions=self.display_time(start + times),
        )

    def parallel(self, track, physical_start, physical_end):
        start = physical_start + track["gradient_start_offset"]
        length = track["duration"]
        end = start + length if length is not None else physical_end
        left, right = map(float, self.display_time((start, end)))
        self.event_times.update((start, end))
        samples = track.get("compiled_gradient_samples")
        if samples is not None and length and length > 0:
            times = np.arange(samples.shape[-1]) * length / samples.shape[-1]
            self._sampled(track, left, right, start, times, samples, "programmed")
        else:
            for axis in GRADIENTS:
                if axis not in self.lanes:
                    continue
                height = self.lanes[axis] + UNRESOLVED_HEIGHT
                curve = self.plot.plot([left, right], [height, height], pen=self.placeholder)
                curve.setToolTip(f"{axis} programmed gradient unavailable\n{track['source']}:{track['line']}")
                cursor_samples(curve, axis, [left, right], "Unresolved", "%")
        self.states = [[0.0] for _ in GRADIENTS]
        self.ramp_ends = [right] * 3

    def _waveform(self, event, left, right, start, next_time, samples, duration):
        explicit = "gradient_shape_duration" in event
        shape_right = right
        if samples.ndim == 3:
            sweeps = [axis[:, np.argmax(np.ptp(axis, axis=0))] for axis in samples]
            samples = samples[:, self.viewer.representative_gradient_indices(sweeps, samples.shape[1])]
        times = np.arange(samples.shape[-1]) * duration / samples.shape[-1]
        if explicit:
            end = min(start + duration, next_time)
            if end <= start:
                return False
            count = np.searchsorted(times, end - start, side="left")
            times, samples = times[:count], samples[..., :count]
            shape_right = float(self.display_time(end))
            event = {**event, "duration": duration}
            self.event_times.update((start, end))
        self.states = self._sampled(event, left, shape_right, start, times, samples, "compiled")
        self.ramp_ends = [shape_right] * 3
        if explicit:
            self.hold(shape_right, min(right, float(self.display_time(next_time))))
        return True

    def command(self, event, left, right, start, end, next_time):
        duration = event.get("duration")
        waveform = event.get("compiled_gradient_samples")
        shape_duration = event.get("gradient_shape_duration", duration)
        if waveform is not None and shape_duration is not None and shape_duration > 0:
            if not self._waveform(event, left, right, start, next_time, waveform, shape_duration):
                return
        else:
            profiles = self.viewer.pulseProgramStructure.get("recorded_gradient_profiles", {})
            profile = profiles.get(event.get("internal_line"))
            if (profile is not None and not event.get("phase_encode_indices")
                    and all(len(set(levels)) == 1 for levels in self.states)
                    and duration is not None and duration >= profile[0][-1] - 1e-12):
                self.states = self.viewer.render_recorded_ppg_gradient(
                    self.plot, event, left, right, profile, self.states, GRADIENT_COLORS, self.lanes,
                )
                return
            self._transitions(event, left, right, start, end, next_time)

        # TopSpin :gp shapes release the gradient at the end of their delay.
        if event.get("topspin_shaped_gradient") and end + 1e-12 < next_time:
            self.states = [[0.0] for _ in GRADIENTS]

    def _ramp(self, event, axis, start, end, next_time, unavailable):
        structure = self.viewer.pulseProgramStructure
        ramps = structure.get("gradient_ramps", ())
        ramp = np.asarray(ramps[axis], dtype=float) if axis < len(ramps) else np.asarray([])
        duration = event.get("gradient_ramp_duration")
        if duration == 0:
            return self.display_time([start, start]), np.array([0., 1.]), unavailable
        placeholder = ramp.size < 2 or unavailable or ("gradient_ramp_token" in event and duration is None)
        if placeholder:
            ramp = np.array([0., 1.])
        if duration is None:
            lengths = structure.get("gradient_ramp_durations", ())
            duration = float(lengths[axis]) if axis < len(lengths) else end - start
        stop = min(start + duration, next_time)
        if stop > start:
            self.event_times.update((start, stop))
        samples = np.linspace(start, start + duration, ramp.size)
        edges = self.physical_edges
        crossed = edges[bisect_left(edges, start):bisect_left(edges, stop)]
        times = np.append(np.union1d(samples[samples < stop], crossed), stop)
        return self.display_time(times), np.interp(times, samples, ramp), placeholder

    def _draw_ramps(self, i, starts, targets, x, ramp, placeholder, tooltip):
        axis = GRADIENTS[i]
        for start, target in dict.fromkeys(zip(starts, targets, strict=False)):
            known = start is not None and target is not None
            pen = self.pens[i] if known and not placeholder else self.placeholder
            height = _height(start)
            y = self.lanes[axis] + height + ramp * (_height(target) - height)
            curve = self.plot.plot(x, y, pen=pen)
            curve.setProperty("ppgGradientAxis", axis)
            values = 100 * (start + ramp * (target - start)) if known else "Unresolved"
            cursor_samples(curve, axis, x, values, "%", step=False)
            curve.setToolTip(tooltip)

    def _transitions(self, event, left, right, start, end, next_time):
        hovers = {}
        untimed = event.get("duration") is None
        for i, component, targets, compiled, unavailable in _targets(self.viewer, event, self.states, self.lanes):
            x, ramp, placeholder = self._ramp(event, i, start, end, next_time, unavailable)
            ramp_right = self.ramp_ends[i] = float(x[-1])
            starts = self.states[i]
            if len(starts) == 1 and len(targets) > 1:
                starts = starts * len(targets)
            elif len(targets) == 1 and len(starts) > 1:
                targets = targets * len(starts)
            tooltip = self.viewer.ppg_gradient_tooltip(
                event, i, component, targets, ramp_placeholder=placeholder,
                start_unresolved=None in starts, compiled_ramped=compiled,
            )
            self._draw_ramps(i, starts, targets, x, ramp, placeholder or untimed, tooltip)
            if ramp_right < right:
                for target in dict.fromkeys(targets):
                    self._hold_level(i, ramp_right, right, target, placeholder=untimed or unavailable, tooltip=tooltip)
            lane = self.lanes[GRADIENTS[i]]
            hovers.setdefault(lane, []).append((max(right, ramp_right), tooltip))
            fraction = float(ramp[-1])
            levels = targets if fraction == 1.0 else [
                a + fraction * (b - a) if a is not None and b is not None else None
                for a, b in zip(starts, targets, strict=False)
            ]
            # Variants that converge share one starting level for the next ramp.
            self.states[i] = levels[:1] if len(set(levels)) == 1 else levels
        for lane, tips in hovers.items():
            self.viewer.add_schematic_hover_region(
                self.plot, left, max(stop for stop, _ in tips), lane - .48, lane + .48,
                "\n\n".join(tooltip for _, tooltip in tips),
            )
