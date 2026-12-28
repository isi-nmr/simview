"""Compatibility import for :mod:`simview_app.pulse_program.ppg_gradients`."""

import sys
from .pulse_program import ppg_gradients as _implementation

sys.modules[__name__] = _implementation
