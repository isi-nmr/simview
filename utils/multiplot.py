import numpy as np
import pyqtgraph as pg

from widgets.mulitPlotCursor import CursorPlot


def makePens() -> tuple[list, dict]:
    colors = [
        (240, 0, 0), (0, 240, 0), (0, 0, 240), (145, 125, 0), (0, 200, 200), (200, 0, 200),
        (255, 128, 0), (150, 0, 150), (0, 150, 120), (255, 105, 180), (128, 128, 128), (139, 69, 19),
    ]
    pens = [pg.mkPen(color=color, width=1.5) for color in colors]
    return pens, dict(zip("rgbycm", pens))


def addAnnotations(line: dict, currentPlot: CursorPlot) -> None:
    for annotation in line["annotations"]:
        texts = annotation.get("texts")
        color = str(annotation.get("color", "r")) if texts is not None else "r"
        for index, timestamp in enumerate(annotation["t"]):
            if texts is None:
                label = f"f = {annotation['vals'][index]:.2f} {annotation['units']}"
            else:
                label = str(texts[index] if index < len(texts) else texts[-1])
            currentPlot.add_annotation_marker(float(timestamp), label, color=color)


def convertToStep(line: dict, key: str) -> dict:
    values = line[key]
    if isinstance(values, np.ndarray):
        values = np.repeat(values, 2, -1)[:-1]
    return {"t": np.repeat(line["t"], 2)[1:], key: values}
