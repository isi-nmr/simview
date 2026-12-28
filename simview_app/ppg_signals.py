"""Compatibility import for :mod:`simview_app.pulse_program.ppg_signals`."""

import sys
from .pulse_program import ppg_signals as _implementation

sys.modules[__name__] = _implementation
