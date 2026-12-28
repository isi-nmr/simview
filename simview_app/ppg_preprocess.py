"""Compatibility import for :mod:`simview_app.pulse_program.ppg_preprocess`."""

import sys
from .pulse_program import ppg_preprocess as _implementation

sys.modules[__name__] = _implementation
