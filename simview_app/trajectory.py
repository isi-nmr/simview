"""Sample piecewise linear trajectory channels for residual and echo displays."""

import numpy as np


class Trajectory:
    def __init__(self, channel, flips, anchor):
        knots = [np.asarray(flips, dtype=float)]
        if anchor is not None:
            knots.append(np.asarray([anchor], dtype=float))
        self.sources = []
        for line in channel:
            time = np.asarray(line.get("t", []), dtype=float)
            samples = np.asarray(line.get("data", line.get("raw_data", [])), dtype=float)
            knots.append(time)
            if time.size and samples.size:
                self.sources.append((time, samples))
        self.time = np.unique(np.concatenate(knots))
        self.duration = np.diff(self.time)
        self.vectors = self._components(self.time)
        self.deltas = np.diff(self.vectors, axis=0)

    def _components(self, times):
        if not self.sources:
            return np.empty((len(times), 0))
        return np.column_stack([np.interp(times, clock, data) for clock, data in self.sources])

    def _interior(self, numerator, denominator):
        """Return interval indices, fractions and times, leaving endpoints to the knot test."""
        fractions = np.divide(numerator, denominator, out=np.zeros_like(denominator),
                              where=np.abs(denominator) > 1e-30)
        idx = np.flatnonzero((fractions > 1e-12) & (fractions < 1.0 - 1e-12) & (self.duration > 0))
        return idx, fractions[idx], self.time[idx] + fractions[idx] * self.duration[idx]

    def _closest(self):
        # Minimize |k + f dk|² analytically in each interval.
        return self._interior(-np.sum(self.vectors[:-1] * self.deltas, axis=1),
                              np.sum(self.deltas * self.deltas, axis=1))

    def residual(self):
        """Include vector minima and every individual component's zero crossing."""
        knots = [self._closest()[2]]
        for component, change in zip(self.vectors[:-1].T, self.deltas.T, strict=True):
            knots.append(self._interior(-component, change)[2])
        if not any(times.size for times in knots):
            return self.time, np.linalg.norm(self.vectors, axis=1)
        time = np.unique(np.concatenate([self.time, *knots]))
        return time, np.linalg.norm(self._components(time), axis=1)

    def echoes(self, after, relative_tolerance):
        if self.time.size < 2 or not self.sources:
            return []
        residual = np.linalg.norm(self.vectors, axis=1)
        tolerance = max(float(np.max(residual)) * relative_tolerance, 1e-12)
        idx, fractions, times = self._closest()
        moments = self.vectors[idx] + fractions[:, None] * self.deltas[idx]
        inside = (times > after) & (np.linalg.norm(moments, axis=1) <= tolerance)

        # A knot on a plateau must be strictly lower than at least one neighbour.
        left, center, right = residual[:-2], residual[1:-1], residual[2:]
        minima = (center <= left) & (center <= right) & ((center < left) | (center < right))
        knots = np.flatnonzero(minima & (self.time[1:-1] > after) & (center <= tolerance)) + 1
        found = [*zip(times[inside], moments[inside], strict=True),
                 *zip(self.time[knots], self.vectors[knots], strict=True)]

        candidates = []
        for time, moment in sorted(found, key=lambda item: item[0]):
            if candidates and abs(time - candidates[-1]["time"]) <= 1e-12:
                continue
            candidates.append({"time": float(time), "kx": float(moment[0]),
                               "ky": float(moment[1]) if moment.size > 1 else 0.0,
                               "kz": float(moment[2]) if moment.size > 2 else 0.0,
                               "residual": float(np.linalg.norm(moment))})
        return candidates
