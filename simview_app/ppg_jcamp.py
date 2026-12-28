"""Compatibility import for :mod:`simview_app.pulse_program.ppg_jcamp`."""

import sys
from .pulse_program import ppg_jcamp as _implementation

sys.modules[__name__] = _implementation
