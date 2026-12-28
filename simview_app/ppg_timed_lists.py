"""Compatibility import for :mod:`simview_app.pulse_program.ppg_timed_lists`."""

import sys
from .pulse_program import ppg_timed_lists as _implementation

sys.modules[__name__] = _implementation
