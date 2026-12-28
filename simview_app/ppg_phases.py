"""Compatibility import for :mod:`simview_app.pulse_program.ppg_phases`."""

import sys
from .pulse_program import ppg_phases as _implementation

sys.modules[__name__] = _implementation
