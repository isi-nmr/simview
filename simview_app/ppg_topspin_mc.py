"""Compatibility import for :mod:`simview_app.pulse_program.ppg_topspin_mc`."""

import sys
from .pulse_program import ppg_topspin_mc as _implementation

sys.modules[__name__] = _implementation
