"""Compatibility import for :mod:`simview_app.pulse_program.ppg_acquisition`."""

import sys
from .pulse_program import ppg_acquisition as _implementation

sys.modules[__name__] = _implementation
