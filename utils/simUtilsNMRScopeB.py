import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import QMainWindow, QProgressDialog


def _extract_numeric_series(payload: object) -> np.ndarray:
    if isinstance(payload, Mapping):
        for key in ("val", "values", "data"):
            if key in payload:
                return np.asarray(payload[key], dtype=float)
        return np.asarray([], dtype=float)
    return np.asarray(payload, dtype=float)


def _extract_units(payload: object) -> str:
    if not isinstance(payload, Mapping):
        return ""
    for key in ("units", "unit"):
        if key in payload:
            return str(payload[key])
    return ""


def _extract_show(payload: object) -> bool:
    if not isinstance(payload, Mapping):
        return True
    show_value = payload.get("show", True)
    if isinstance(show_value, str):
        return show_value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(show_value)


def channel_file(folder: str | Path) -> Path | None:
    for name in ("pulse_seq.json", "pulse_seq_draw.json"):
        path = Path(folder) / name
        if path.is_file():
            return path
    return None


def readNMRScopeBChannels(path_data: str | Path | Mapping, progress: QProgressDialog, app: QMainWindow) -> list:
    """Load channel rows from a jMRUI folder, a drawing export, or in-memory data."""
    data = path_data
    if isinstance(path_data, (str, Path)):
        path = Path(path_data)
        if path.is_dir():
            path = channel_file(path) or path / "pulse_seq.json"
        with path.open(encoding="utf-8") as source:
            data = json.load(source)
        app.setWindowTitle(str(path.parent))
    if not isinstance(data, Mapping):
        raise TypeError("NMRScopeB payload must be a dictionary-like object")

    time = _extract_numeric_series(data.get("time", data.get("t", []))) * 1e-3
    # Keep the instrument's channel order, with gradients last in XYZ order.
    gradients = ("gx", "gy", "gz")
    names = [name for name in data if name not in ("t", "time") and name not in gradients]
    names.extend(name for name in gradients if name in data)
    channels = []
    for name in names:
        payload = data[name]
        values = _extract_numeric_series(payload)
        if values.size != time.size:
            print(f"Skipping {name}: found {values.size} samples for {time.size} time points.")
            continue

        units = _extract_units(payload)
        channels.append([{
            "chanLabel": f"{name} ({units or '-'})",
            "label": name,
            "type": "grads" if re.match(r"g\w", name) else "NCO",
            "ind": "0",
            "key": name,
            "plotType": "phase" if "phase" in name or "_p" in name else "mag",
            "units": units,
            "raw_units": units,
            "t": time,
            "data": values,
            "raw_data": values.copy(),
            "show": _extract_show(payload),
            "annotations": [],
        }])
    return channels
