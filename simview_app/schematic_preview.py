"""Prepare live loop previews without touching the Qt widgets."""

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal


def loop_navigation(viewer):
    return (getattr(viewer, "expand_ppg_loops", True), dict(getattr(viewer, "ppg_loop_iterations", {})),
            dict(getattr(viewer, "ppg_expanded_loops", {})))


def plan_schematic_events(structure, navigation, acquisition_windows=()):
    from .interaction import InteractionMixin
    from .schematic_execution import ProgramExecutionView
    from .pulse_program.ppg_gradients import ProgramGradientView

    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    preview = Preview()
    preview.pulseProgramStructure = structure
    preview.acquisitionWindowDetails = acquisition_windows
    expand, iterations, expanded = navigation
    preview.expand_ppg_loops = expand
    preview.ppg_loop_iterations = iterations.copy()
    preview.ppg_expanded_loops = expanded.copy()
    events = preview.build_full_ppg_schematic_events()
    return events, preview.execution_status, preview.unresolved_condition, preview.ppg_expanded_loops


class PreviewSignals(QObject):
    finished = pyqtSignal(object, object, object)


class SchematicPreviewPlanner(QObject):
    finished = pyqtSignal(object, object, object, object)

    def __init__(self, parent):
        super().__init__(parent)
        self.pending = self.running = self.latest = None

    def submit(self, structure, navigation, acquisition_windows):
        self.latest = object()
        self.pending = self.latest, structure, navigation, acquisition_windows
        self.start_pending()

    def invalidate(self):
        self.pending = self.latest = None

    def start_pending(self):
        if self.running is not None or self.pending is None:
            return
        self.running, self.pending = self.pending, None
        key, structure, navigation, acquisition_windows = self.running
        signals = PreviewSignals()
        signals.finished.connect(self.completed)

        def prepare():
            try:
                plan = plan_schematic_events(structure, navigation, acquisition_windows)
            except Exception as error:
                signals.finished.emit(key, None, str(error))
            else:
                signals.finished.emit(key, plan, None)

        QThreadPool.globalInstance().start(QRunnable.create(prepare))

    def completed(self, key, plan, error):
        _, structure, navigation, _ = self.running
        self.running = None
        if key is self.latest:
            self.finished.emit(structure, navigation, plan, error)
        self.start_pending()
