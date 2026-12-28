"""Compatibility import for :mod:`simview_app.pulse_program.ppg_relations`."""

import sys
from .pulse_program import ppg_relations as _implementation

sys.modules[__name__] = _implementation
