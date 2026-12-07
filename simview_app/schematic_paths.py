"""Batch dense schematic traces while retaining their per-event engineering values."""

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtGui, QtWidgets
from PyQt6.QtCore import Qt


# A single event can add multiple traces. Typical collapsed PPGs benefit
# before they reach the event counts produced by unfolded loops.
MIN_BATCHED_EVENTS = 32


class SchematicTrace:
    def __init__(self, x, y, **options):
        self.opts = options
        self.properties = {}
        self.tooltip = ""
        self.setData(x, y)

    def setData(self, x, y):
        self.x, self.y = np.asarray(x), np.asarray(y)

    def getData(self):
        return self.x, self.y

    def setProperty(self, name, value):
        self.properties[name] = value

    def property(self, name):
        return self.properties.get(name)

    def setToolTip(self, text):
        self.tooltip = text

    def toolTip(self):
        return self.tooltip

    def path(self, *, fill=False):
        x, y = self.getData()
        if self.opts.get("stepMode") == "right" and len(x):
            x = np.repeat(np.append(x, x[-1]), 2)[1:-1]
            y = np.repeat(y, 2)
        if fill and len(x):
            level = self.opts["fillLevel"]
            x = np.r_[x[0], x, x[-1]]
            y = np.r_[level, y, level]
        path = pg.arrayToQPath(x, y, connect=self.opts.get("connect", "finite"))
        if fill:
            path.closeSubpath()
        return path


class SchematicPath(QtWidgets.QGraphicsPathItem):
    """A paint item shared by all traces with the same pen or brush."""

    def boundingRect(self):
        # QGraphicsPathItem normally uses shape() for the bounds of a stroke.
        bounds = self.path().controlPointRect()
        pen = self.pen()
        if pen.style() != Qt.PenStyle.NoPen:
            margin = max(1.0, pen.widthF())
            bounds.adjust(-margin, -margin, margin, margin)
        return bounds

    def shape(self):
        # The cursor reads the individual traces, so this path needs no hit testing.
        return QtGui.QPainterPath()


def schematic_paths(traces):
    strokes = []
    fills = []

    def add_path(groups, style, path):
        for existing, group in groups:
            if style == existing:
                group.addPath(path)
                return
        groups.append((style, path))

    for trace in traces:
        if (brush := trace.opts.get("brush")) is not None and trace.opts.get("fillLevel") is not None:
            add_path(fills, brush, trace.path(fill=True))
        add_path(strokes, trace.opts["pen"], trace.path())
    for brush, path in fills:
        item = SchematicPath(path)
        item.setPen(QtGui.QPen(Qt.PenStyle.NoPen))
        item.setBrush(brush)
        yield item
    for pen, path in strokes:
        item = SchematicPath(path)
        item.setPen(pen)
        yield item
