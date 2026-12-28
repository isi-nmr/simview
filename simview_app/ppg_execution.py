"""Compatibility import for :mod:`simview_app.pulse_program.ppg_execution`."""

import sys
from .pulse_program import ppg_execution as _implementation

from .schematic_execution import ProgramExecutionView

_implementation.ProgramExecutionView = ProgramExecutionView
sys.modules[__name__] = _implementation
