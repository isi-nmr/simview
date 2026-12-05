"""Read engineering values on the schematic before display scaling."""

from html import escape
from math import isfinite

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import QLabel


def cursor_samples(curve, name, positions, values, units="", *, step=True, channel=None, additional=()):
    curve.cursor_channel = name if channel is None else channel
    curve.cursor_samples = (name, np.asarray(positions), values, units, step)
    if additional:
        curve.cursor_additional_samples = additional


def sample_at(x, positions, values, step):
    if step:
        index = min(int(np.searchsorted(positions, x, side="right")) - 1, len(values) - 1)
        return values[index]
    return np.interp(x, positions, values)


def cursor_channels_at(plot, y):
    if y < -.12:
        return ["Timing"]
    channels = []
    for channel, lane in getattr(plot, "cursor_lanes", {}).items():
        if channel == "ADC" or channel.startswith("ADC "):
            inside = lane - .12 <= y < lane + .5
        elif channel in ("RF", "RF phase"):
            inside = lane - .08 <= y < lane + .86
        else:
            inside = lane - .5 <= y < lane + .5
        if inside:
            channels.append(channel)
    return channels


def waveform_values_at(plot, x, y):
    channels = cursor_channels_at(plot, y)
    if not channels:
        return None, {}, ""
    combined = len(channels) > 1
    matches = {}
    distances = {}
    for curve in plot.listDataItems():
        reading = getattr(curve, "cursor_samples", None)
        channel = getattr(curve, "cursor_channel", None)
        if reading is None or channel not in channels:
            continue
        name, positions, samples, units, step = reading
        if not len(positions) or not positions[0] <= x <= positions[-1]:
            continue
        readings = []
        for field, values, unit in ((name, samples, units), *getattr(curve, "cursor_additional_samples", ())):
            if isinstance(values, str):
                readings.append((field, values, curve.toolTip()))
            elif isfinite(value := sample_at(x, positions, values, step)):
                readings.append((field, f"{value:.5g}{unit}", curve.toolTip()))
        if not readings:
            continue
        if combined:
            plotted_x, plotted_y = curve.getData()
            distance = abs(y - sample_at(x, plotted_x, plotted_y, step))
            distances[channel] = min(distances.get(channel, float("inf")), distance)
        matches.setdefault(channel, []).extend(readings)

    channel = min(distances, key=distances.get) if distances else channels[0]
    values = {}
    details = ""
    for name, text, tooltip in matches.get(channel, ()):
        values.setdefault(name, set()).add(text)
        details = details or tooltip
    return channel, {name: " / ".join(sorted(samples)) for name, samples in values.items()}, details


class SchematicCursor(QObject):
    """Show the time and values at the pointer without intercepting plot input."""

    def __init__(self, plot, format_time):
        super().__init__(plot)
        self.plot = plot
        self.format_time = format_time
        viewport = plot.viewport()
        self.tooltip = QLabel(viewport)
        self.tooltip.setTextFormat(Qt.TextFormat.RichText)
        self.tooltip.setWordWrap(True)
        self.tooltip.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.line = pg.InfiniteLine(angle=90, movable=False)
        self.line.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.line.setZValue(100)
        plot.getViewBox().addItem(self.line, ignoreBounds=True)
        self.set_theme(False)
        self.hide()
        self.proxy = pg.SignalProxy(plot.scene().sigMouseMoved, rateLimit=35, slot=self.show_at)
        viewport.installEventFilter(self)

    def set_theme(self, dark):
        background, text, border, marker = (
            ("#232d3a", "#e8edf2", "#49586b", "#9eb5d7") if dark else
            ("#f8fafc", "#222932", "#b9c3cf", "#64748b")
        )
        self.tooltip.setStyleSheet(
            f"background: {background}; color: {text}; border: 1px solid {border};"
            "border-radius: 6px; padding: 5px 8px;"
        )
        self.line.setPen(pg.mkPen(marker, width=1))

    def hide(self):
        self.tooltip.hide()
        self.line.hide()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.ToolTip:
            return True
        if event.type() in (QEvent.Type.Leave, QEvent.Type.Hide):
            self.hide()
        return super().eventFilter(watched, event)

    def show_at(self, arguments):
        position = arguments[0]
        view = self.plot.getViewBox()
        viewport = self.plot.viewport()
        transform = getattr(self.plot, "cursor_time_from_x", None)
        if not viewport.isVisible() or transform is None or not view.sceneBoundingRect().contains(position):
            self.hide()
            return
        point = view.mapSceneToView(position)
        channel, readings, details = waveform_values_at(self.plot, point.x(), point.y())
        details = next((item.toolTip() for item in self.plot.scene().items(position)
                        if getattr(item, "cursor_channel", None) == channel and item.toolTip()), details)
        elapsed = escape(self.format_time(float(transform(point.x()))))
        prefix = "≈ " if getattr(self.plot, "cursor_time_is_estimated", False) else ""
        rows = [f"<b>{prefix}{elapsed}</b>"]
        rows.extend(f"{escape(name)} <b>{escape(value)}</b>" for name, value in readings.items())
        rows.extend(escape(line.strip()) for line in details.splitlines()[:5] if line.strip())
        self.tooltip.setMaximumWidth(max(1, min(440, viewport.width() - 8)))
        self.tooltip.setText("<br>".join(rows))
        self.tooltip.adjustSize()

        cursor = self.plot.mapFromScene(position)
        width, height = self.tooltip.width(), self.tooltip.height()
        left = cursor.x() + 14 if cursor.x() + width + 18 <= viewport.width() else cursor.x() - width - 14
        top = cursor.y() + 16 if cursor.y() + height + 20 <= viewport.height() else cursor.y() - height - 12
        self.tooltip.move(max(4, min(left, viewport.width() - width - 4)),
                          max(4, min(top, viewport.height() - height - 4)))
        self.line.setValue(point.x())
        self.line.show()
        self.tooltip.raise_()
        self.tooltip.show()
