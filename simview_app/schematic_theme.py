"""Colors and legend rendering for the pulse-sequence schematic."""

import pyqtgraph as pg
from PyQt6.QtGui import QColor, QPainter, QPixmap
from PyQt6.QtWidgets import QLabel, QWidget

from .schematic_paths import SchematicPath

def dark_diagram_color(color):
    hue, saturation, lightness, alpha = color.getHslF()
    return QColor.fromHslF(hue, saturation, max(lightness, 0.69), alpha)


def theme_plot(plot, dark):
    plot.schematic_dark = dark
    plot.setBackground("#151b23" if dark else "#f3f3f3")
    for location in ("left", "bottom"):
        axis = plot.getPlotItem().getAxis(location)
        axis.setPen("#8f9dad" if dark else "#565e68")
        axis.setTextPen("#e8edf2" if dark else "#222932")
    if (cursor := getattr(plot, "cursor_readout", None)) is not None:
        cursor.set_theme(dark)
    if not dark:
        return
    for item in plot.getPlotItem().items:
        if isinstance(item, pg.PlotDataItem) and (line := item.opts["pen"]) is not None:
            pen = pg.mkPen(line)
            pen.setColor(dark_diagram_color(pen.color()))
            item.setPen(pen)
        elif isinstance(item, pg.TextItem):
            item.setColor(dark_diagram_color(item.color))
        elif isinstance(item, pg.LinearRegionItem):
            item.setBrush(dark_diagram_color(item.brush.color()))
        elif isinstance(item, SchematicPath):
            pen = item.pen()
            pen.setColor(dark_diagram_color(pen.color()))
            item.setPen(pen)
            brush = item.brush()
            brush.setColor(dark_diagram_color(brush.color()))
            item.setBrush(brush)


def legend_swatches(dialog):
    legend = dialog.findChild(QWidget, "schematicLegend")
    return [(label, pixmap) for label in legend.findChildren(QLabel)
            if not (pixmap := label.pixmap()).isNull()]


def theme_swatches(swatches, dark):
    for label, original in swatches:
        if not dark:
            label.setPixmap(original)
            continue
        image = original.toImage()
        color = next((sample for y in range(image.height()) for x in range(image.width())
                      if (sample := image.pixelColor(x, y)).alpha()), None)
        if color is None:
            continue
        color.setAlpha(255)
        swatch = QPixmap(original)
        with QPainter(swatch) as painter:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            painter.fillRect(swatch.rect(), dark_diagram_color(color))
        label.setPixmap(swatch)
