"""Read engineering values on the schematic before display scaling."""

from html import escape
from math import isfinite

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QToolTip


def cursor_samples(curve, name, positions, values, units="", *, step=True):
    curve.cursor_samples = (name, np.asarray(positions), values, units, step)


def waveform_values_at(plot, x):
    values = {}
    for curve in plot.listDataItems():
        if (reading := getattr(curve, "cursor_samples", None)) is None:
            continue
        name, positions, samples, units, step = reading
        if not len(positions) or not positions[0] <= x <= positions[-1]:
            continue
        if isinstance(samples, str):
            text = samples
        else:
            if step:
                index = min(int(np.searchsorted(positions, x, side="right")) - 1, len(samples) - 1)
                value = samples[index]
            else:
                value = np.interp(x, positions, samples)
            if not isfinite(value):
                continue
            text = f"{value:.5g}{units}"
        values.setdefault(name, set()).add(text)
    return {name: " / ".join(sorted(samples)) for name, samples in values.items()}


class SchematicCursor(QObject):
    """Keep the rendered trace values and source details in one hover tooltip."""

    def __init__(self, plot, format_time):
        super().__init__(plot)
        self.plot = plot
        self.format_time = format_time
        self.proxy = pg.SignalProxy(plot.scene().sigMouseMoved, rateLimit=35, slot=self.show_at)
        plot.viewport().installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.ToolTip:
            return True
        if event.type() == QEvent.Type.Leave:
            QToolTip.hideText()
        return super().eventFilter(watched, event)

    def show_at(self, arguments):
        position = arguments[0]
        view = self.plot.getViewBox()
        transform = getattr(self.plot, "cursor_time_from_x", None)
        if transform is None or not view.sceneBoundingRect().contains(position):
            QToolTip.hideText()
            return
        point = view.mapSceneToView(position)
        elapsed = escape(self.format_time(float(transform(point.x()))))
        readings = waveform_values_at(self.plot, point.x())
        rows = "".join(f"<tr><td>{escape(name)}</td><td>{escape(value)}</td></tr>" for name, value in readings.items())
        details = next((item.toolTip() for item in self.plot.scene().items(position) if item.toolTip()), "")
        facts = "<br>".join(escape(line.strip()) for line in details.splitlines()[:5] if line.strip())
        prefix = "≈ " if getattr(self.plot, "cursor_time_is_estimated", False) else ""
        content = f"<b>{prefix}{elapsed}</b>"
        if rows:
            content += f'<table cellspacing="4">{rows}</table>'
        if facts:
            content += "<br>" + facts
        QToolTip.showText(QCursor.pos(), content, self.plot.viewport())
