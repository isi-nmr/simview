"""Compatibility import for :mod:`simview_app.pulse_program.ppg_decoupling`."""

import sys
from .pulse_program import ppg_decoupling as _implementation

sys.modules[__name__] = _implementation
