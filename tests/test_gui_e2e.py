import os
import time
from pathlib import Path
from threading import Event

import numpy as np
import pyqtgraph as pg
import pytest
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets, sip
from PyQt6.QtCore import QSettings

from simView import GUIapp
from simview_app.interaction import SchematicPlotWidget, SchematicViewBox
from simview_app.pulse_program.ppg_source import evaluate_program, program_records
from simview_app.schematic_cursor import cursor_samples, waveform_values_at
from widgets.mulitPlotCursor import CursorPlot

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def schematic_test_window() -> GUIapp:
    """Initialize Qt while leaving the application's controls unbuilt."""
    window = GUIapp.__new__(GUIapp)
    QtWidgets.QMainWindow.__init__(window)
    return window


def test_cursor_plot_switching_modes_and_finishing_zoom_clears_overlays(qapp):
    plot = CursorPlot()
    plot.set_interaction_mode("measure")
    plot.ensure_measurement_overlay(1.)
    plot.set_interaction_mode("zoom")
    assert plot.temp_region is plot.temp_text is plot.start_x is None
    button = QtCore.Qt.MouseButton.LeftButton
    for mode in ("measure", "release"):
        plot.set_interaction_mode("zoom")
        plot.mousePressEvent(QtGui.QMouseEvent(QtCore.QEvent.Type.MouseButtonPress, QtCore.QPointF(5, 5),
                                               button, button, QtCore.Qt.KeyboardModifier.NoModifier))
        plot.zoom_region_temp.setRegion((4., 1.))
        if mode == "release":
            plot.mouseReleaseEvent(QtGui.QMouseEvent(QtCore.QEvent.Type.MouseButtonRelease, QtCore.QPointF(),
                                                     button, button, QtCore.Qt.KeyboardModifier.NoModifier))
            np.testing.assert_allclose(plot.viewRange()[0], [1., 4.])
        else:
            plot.set_interaction_mode(mode)
        assert plot.zoom_start_x is plot.zoom_region_temp is None
    plot.close()


def test_schematic_rebuild_batches_curve_bookkeeping(qapp, monkeypatch):
    plot = SchematicPlotWidget()
    updated = []
    monkeypatch.setattr(pg.PlotItem, "updateParamList", lambda _: updated.append(True))
    for _ in range(2):
        with plot.getPlotItem().rebuild():
            plot.clear()
            for index in range(10):
                plot.plot([0, 1], [index, index])
        assert len(plot.getPlotItem().itemMeta) == 10
    assert len(updated) == 2
    plot.close()


def test_schematic_rebuild_disposes_traces_in_place(qapp):
    gui = schematic_test_window()
    plot = SchematicPlotWidget()
    view = plot.getViewBox()
    # The cursor and measurement guides can live directly in the view.
    guide = pg.InfiniteLine()
    view.addItem(guide, ignoreBounds=True)
    trace = plot.plot([0, 1], [.25, .25])
    rect = QtWidgets.QGraphicsRectItem(0, 0, 1, 1)
    plot.addItem(rect)
    scene = plot.scene()
    scene.hoverItems[trace] = None
    scene.dragItem = trace

    gui.clear_schematic(plot)

    assert sip.isdeleted(trace) and sip.isdeleted(rect)
    assert not plot.listDataItems() and not view.addedItems
    assert not plot.getPlotItem().itemMeta
    assert scene.dragItem is None and not scene.hoverItems
    assert guide.scene() is scene and not sip.isdeleted(guide)
    plot.close()


def test_schematic_timeline_slider_tracks_zoom_and_pan(qapp, isolated_settings):
    gui = GUIapp()
    gui.pulseProgramStructure = evaluate_program(program_records("d1\nd2\n", Path("timing.ppg")),
                                                {"d1": ".001", "d2": ".004"}, "timing.ppg")
    gui.show_sequence_schematic()
    dialog = gui._sequenceSchematicDialog
    try:
        plot = dialog.findChild(pg.PlotWidget)
        slider = dialog.findChild(QtWidgets.QSlider, "schematicTimeline")
        status = dialog.findChild(QtWidgets.QLabel, "schematicTimeRange")
        view = plot.getViewBox()
        left, right = view.fit_range[0]
        assert not slider.isEnabled()
        assert "5 ms" in status.text()
        plot.setXRange(left, left + (right - left) / 4, padding=0)
        assert slider.isEnabled() and slider.value() == 0
        vertical = view.viewRange()[1]
        slider.setValue(slider.maximum())
        assert view.viewRange()[0] == pytest.approx((right - (right - left) / 4, right))
        assert view.viewRange()[1] == vertical
        plot.setXRange(left + (right - left) / 4, left + (right - left) / 2, padding=0)
        assert slider.value() == pytest.approx(slider.maximum() / 3, abs=1)
        plot.setXRange(left, right, padding=0)
        assert not slider.isEnabled()
    finally:
        dialog.close()
        gui.close()


@pytest.mark.parametrize("slices", [24, 160])
def test_schematic_batches_paths_and_keeps_individual_readings(qapp, slices):
    gui = schematic_test_window()
    program = "start, 10u grad_ramp{0,0,20}\n100u\nlo to start times NSlices\n"
    gui.pulseProgramStructure = evaluate_program(program_records(program, Path("dense.ppg")),
                                                {"NSlices": str(slices)}, "dense.ppg")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    gui.expand_ppg_loops = True
    plot = SchematicPlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        traces = plot.listDataItems()
        regions = [item for item in plot.getPlotItem().items if isinstance(item, QtWidgets.QGraphicsPathItem)]
        assert 0 < len(regions) < len(traces) / 10
        strokes = [item for item in regions if item.pen().style() != QtCore.Qt.PenStyle.NoPen]
        assert strokes and all(not item.boundingRect().isEmpty() for item in strokes)
        ramps = [trace for trace in traces if trace.toolTip().startswith("Gz PPG expression:")]
        assert len(ramps) == slices
        assert waveform_values_at(plot, ramps[-1].getData()[0][-1], 1.)[:2] == ("Gz", {"Gz": "20%"})
        assert plot.cursor_time_from_x(float("inf")) == pytest.approx(slices * .00011)
    finally:
        gui.clear_schematic(plot)
        plot.close()


def test_unfolded_schematic_yields_to_gui_and_keeps_zoom(qapp, isolated_settings, monkeypatch):
    from simview_app import schematic_preview
    from itertools import count

    # Advance only the renderer's time budget deterministically. On fast
    # hosts all 160 slices can otherwise fit in one 12 ms frame.
    clock = count()
    monkeypatch.setattr("simview_app.interaction.perf_counter", lambda: next(clock) * .00025)

    preparing, release = Event(), Event()
    plan = schematic_preview.plan_schematic_events

    def wait_then_plan(*args):
        preparing.set()
        if not release.wait(5):
            raise RuntimeError("The Qt event loop did not run during preview preparation")
        return plan(*args)

    monkeypatch.setattr(schematic_preview, "plan_schematic_events", wait_then_plan)
    gui = GUIapp()
    gui.expand_ppg_loops = False
    records = program_records("start, 10u grad_ramp{0,0,20}\n100u\nlo to start times NSlices\n",
                              Path("dense.ppg"))
    gui.pulseProgramStructure = evaluate_program(records, {"NSlices": "160"}, "dense.ppg")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    gui.show_sequence_schematic()
    dialog = gui._sequenceSchematicDialog
    plot = dialog.findChild(pg.PlotWidget)
    expand = next(box for box in dialog.findChildren(QtWidgets.QCheckBox) if box.text() == "Expand loops")
    try:
        plot.setXRange(0, .5, padding=0)
        old_count = len(plot.listDataItems())
        beats = []
        heartbeat = QtCore.QTimer(dialog)
        heartbeat.timeout.connect(lambda: beats.append(len(plot.listDataItems())))
        heartbeat.start(1)
        expand.click()
        deadline = time.monotonic() + 5
        while not preparing.is_set() or not beats:
            assert time.monotonic() < deadline
            QtTest.QTest.qWait(5)
        assert len(plot.listDataItems()) == old_count
        release.set()
        while plot.cursor_time_from_x is None or plot.cursor_time_from_x(float("inf")) < .017:
            assert time.monotonic() < deadline
            QtTest.QTest.qWait(5)
        # A cursor transform is installed before curves finish; wait for Qt to paint the final frame.
        while not plot.updatesEnabled():
            assert time.monotonic() < deadline
            QtTest.QTest.qWait(5)
        assert any(old_count < count < len(plot.listDataItems()) for count in beats)
        assert plot.viewRange()[0] == pytest.approx((0, .5))
        rendered = plot.getViewBox().schematicRendered
        collapsed = QtTest.QSignalSpy(rendered)
        expand.click()
        assert collapsed or collapsed.wait(5000)
        assert len(plot.listDataItems()) == old_count
        latest = QtTest.QSignalSpy(rendered)
        expand.click()
        expand.click()
        assert latest or latest.wait(5000)
        assert plot.updatesEnabled()
        assert len(plot.listDataItems()) == old_count
        assert plot.viewRange()[0] == pytest.approx((0, .5))

        preparing.clear()
        release.clear()
        expand.click()
        deadline = time.monotonic() + 5
        while not preparing.is_set():
            assert time.monotonic() < deadline
            QtTest.QTest.qWait(5)
        dialog.close()
        release.set()
        assert QtCore.QThreadPool.globalInstance().waitForDone(5000)
        qapp.processEvents()
    finally:
        release.set()
        if not sip.isdeleted(dialog):
            dialog.close()
        gui.close()


@pytest.fixture(scope="session")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    # The Windows offscreen plugin may have no fonts and use square
    # placeholders, which prevents timing labels fitting their brackets.
    if os.name == "nt" and not QtGui.QFontDatabase.families():
        QtGui.QFontDatabase.addApplicationFont(str(Path(os.environ["WINDIR"]) / "Fonts/segoeui.ttf"))
    return app


@pytest.fixture
def isolated_settings(tmp_path: Path) -> None:
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    settings = QSettings("MR_ISIBrno", "BrukerSimView")
    settings.clear()
    settings.sync()


def wait_for_bruker_load(gui: GUIapp, qapp: QtWidgets.QApplication, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    errors = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(QtWidgets.QMessageBox, "critical", lambda _parent, _title, message: errors.append(message))
        while time.monotonic() < deadline:
            qapp.processEvents()
            if errors:
                pytest.fail(errors[0])
            timeline = getattr(gui, "pulseProgramTimeline", None)
            plots = getattr(gui, "plots", [])
            if timeline is not None and plots:
                times, line_numbers = timeline
                if times is not None and line_numbers is not None and len(times) > 0 and len(line_numbers) > 0:
                    return
            time.sleep(0.01)
    pytest.fail("Timed out waiting for asynchronous Bruker load to finish.")


def test_full_ppg_hover_reads_engineering_values(qapp, isolated_settings):
    gui = GUIapp()
    gui.pulseProgramStructure = evaluate_program(
        program_records("1m grad_ramp{0,0,20}\n(p0 ph1):f1\nph1 = 1\n", Path("test.ppg")),
        {"P": "( 1 )\n400"}, "test.ppg", gradient_ramp_us=100,
    )
    gui.show_sequence_schematic()
    dialog = gui._sequenceSchematicDialog
    try:
        plot = dialog.findChild(pg.PlotWidget)
        qapp.processEvents()
        x = float(plot.cursor_x_from_time(0.0012))
        position = plot.getViewBox().mapViewToScene(QtCore.QPointF(x, 4.2))
        cursor = plot.cursor_readout
        cursor.show_at((position,))
        tooltip = cursor.tooltip.text()
        assert all(text in tooltip for text in ("1.2 ms", "RF phase", "90°"))
        assert "Gz" not in tooltip and "RF amplitude" not in tooltip
        assert cursor.tooltip.isVisible() and cursor.line.isVisible()
        assert cursor.line.value() == pytest.approx(x)
        assert "#f8fafc" in cursor.tooltip.styleSheet()
        gui.themeMode = "dark"
        gui.apply_theme_settings()
        assert plot.backgroundBrush().color().name() == "#151b23"
        position = plot.getViewBox().mapViewToScene(QtCore.QPointF(x, 1.07))
        cursor.show_at((position,))
        assert "20%" in cursor.tooltip.text() and "RF phase" not in cursor.tooltip.text()
        assert "#232d3a" in cursor.tooltip.styleSheet()
        assert cursor.line.scene() is plot.scene()
        qapp.sendEvent(plot.viewport(), QtCore.QEvent(QtCore.QEvent.Type.Leave))
        assert not cursor.tooltip.isVisible() and not cursor.line.isVisible()
    finally:
        dialog.close()
        gui.close()


def test_schematic_hover_picks_the_closest_combined_gradient(qapp):
    plot = pg.PlotWidget()
    plot.cursor_lanes = {"Gx": 1.0, "Gy": 1.0}
    for channel, height, amplitude in (("Gx", 1.2, 20.0), ("Gy", .8, -20.0)):
        trace = plot.plot([0, 1], [height, height])
        cursor_samples(trace, channel, [0, 1], [amplitude, amplitude], "%")
    assert waveform_values_at(plot, .5, 1.18)[:2] == ("Gx", {"Gx": "20%"})
    assert waveform_values_at(plot, .5, .82)[:2] == ("Gy", {"Gy": "-20%"})
    plot.close()


@pytest.mark.parametrize("view", ["full_ppg", "executed"])
def test_schematic_holds_gradient_until_next_sample(qapp: QtWidgets.QApplication, view: str) -> None:
    gui = schematic_test_window()
    gui.rfPulseCalibrations = []
    gui.channels = [[{
        "key": "Gx",
        "type": "grads",
        "t": np.array([0.0, 2.0, 5.0, 7.0, 9.0]),
        "raw_data": np.array([40.0, -30.0, 20.0, 100.0, 0.0]),
    }], [{
        "key": "Gy",
        "type": "grads",
        "t": np.array([0.0, 2.0, 5.0]),
        "raw_data": np.array([0.0, 5.0, 0.0]),
    }]]
    plot = pg.PlotWidget()
    if view == "full_ppg":
        gui.render_ppg_epi_readout(plot, {
            "start": 1.0, "duration": 6.0, "source": "epi.mod", "line": 16, "acquisition_windows": [],
        }, 0.0, 6.0)
        scale = 0.42 / 100.0
    else:
        gui.render_sequence_schematic(plot, {"start": 1.0, "end": 7.0, "modules": []})
        scale = 0.38 / 40.0

    gx, gy = plot.listDataItems()[-2:]
    assert np.max(gy.getData()[1]) > 2.0
    gradient_curve = gx.curve
    path = gradient_curve.getPath()
    vertices = np.array([(path.elementAt(i).x, path.elementAt(i).y) for i in range(path.elementCount())])
    segments = np.diff(vertices, axis=0)
    assert not np.any((segments[:, 0] != 0) & (segments[:, 1] != 0))
    horizontal = segments[:, 0] > 0
    np.testing.assert_allclose(vertices[:-1][horizontal, 0], [0.0, 1.0, 4.0])
    np.testing.assert_allclose(vertices[:-1][horizontal, 0] + segments[horizontal, 0], [1.0, 4.0, 6.0])
    np.testing.assert_allclose(vertices[:-1][horizontal, 1], 3.0 + scale * np.array([40.0, -30.0, 20.0]))


def test_schematic_has_zero_gradient_until_first_sample() -> None:
    time, values = GUIapp.clip_schematic_gradient(
        {"t": np.array([2.0, 5.0]), "raw_data": np.array([40.0, -30.0])}, 1.0, 4.0,
    )

    np.testing.assert_array_equal(time, [1.0, 2.0, 4.0])
    np.testing.assert_array_equal(values, [0.0, 40.0, 40.0])


def test_full_ppg_draws_nested_loop_counts_above_waveforms(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    program = ["start, 10u", "slice, 20u", "lo to slice times NSLICES", "lo to start times NR"]
    gui.pulseProgramStructure = {
        "records": [{"source": "demo.ppg", "line": index, "text": text} for index, text in enumerate(program)],
        "parameters": {"NSLICES": 1, "NR": 3},
    }
    plot = pg.PlotWidget()

    gui.render_full_ppg_schematic(plot)

    labels = {
        item.toPlainText(): item.pos().y() for item in plot.items() if isinstance(item, pg.TextItem)
    }
    assert 4.0 < labels["slices ×1"] < labels["Repetitions ×3"] < plot.viewRange()[1][1]
    assert labels["Repetitions ×3"] - labels["slices ×1"] >= 0.55


def test_live_ppg_opens_with_counted_loop_brackets(qapp, isolated_settings):
    gui = GUIapp()
    gui.expand_ppg_loops = False
    records = program_records("start, 10u\nloop Slices\n{\n20u\n}\nlo to start times Repetitions\n",
                              Path("demo.ppg"))
    gui.pulseProgramStructure = evaluate_program(records, {"Slices": "2", "Repetitions": "3"}, "demo.ppg")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    gui.show_sequence_schematic()
    dialog = gui._sequenceSchematicDialog
    try:
        expand = next(box for box in dialog.findChildren(QtWidgets.QCheckBox) if box.text() == "Expand loops")
        plot = dialog.findChild(pg.PlotWidget)
        assert not expand.isChecked()
        assert {"Slices 1/2", "Repetitions 1/3"} <= {
            label.text() for item in plot.items() if isinstance(item, QtWidgets.QGraphicsProxyWidget)
            for label in item.widget().findChildren(QtWidgets.QLabel)
        }
        assert [event["kind"] for event in gui.build_full_ppg_schematic_events()] == ["delay", "delay", "loop", "loop"]

        expand.click()
        events = gui.build_full_ppg_schematic_events()
        assert [round(event["duration"] * 1e6) for event in events] == [10, 20, 20] * 3
        assert gui.execution_status.startswith("Preview runs the counted loops")
        expand.click()
        assert sum(event["kind"] == "loop" for event in gui.build_full_ppg_schematic_events()) == 2
    finally:
        dialog.close()
        gui.close()


def test_ppg_loop_label_menu_expands_one_loop_and_warns_at_preview_limit(qapp, isolated_settings):
    gui = GUIapp()
    gui.expand_ppg_loops = False
    records = program_records(
        "start, 100u\nloop Slices\n{\n200u\n}\nlo to start times Repetitions\n",
        Path("selected-loops.ppg"),
    )
    gui.pulseProgramStructure = evaluate_program(records, {"Slices": "2", "Repetitions": "1000001"}, "selected-loops.ppg")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    gui.show_sequence_schematic()
    dialog = gui._sequenceSchematicDialog
    plot = dialog.findChild(pg.PlotWidget)

    def select_action(text, action, *, mouse=False):
        proxy, label = next((item, label) for item in plot.items() if isinstance(item, QtWidgets.QGraphicsProxyWidget)
                            for label in item.widget().findChildren(QtWidgets.QLabel) if label.text() == text)
        center = label.mapTo(proxy.widget(), label.rect().center())
        position = plot.mapFromScene(proxy.mapToScene(QtCore.QPointF(center)))
        viewport = plot.viewport()
        if mouse:
            QtTest.QTest.mouseClick(viewport, QtCore.Qt.MouseButton.RightButton, pos=position)
        else:
            context = QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Reason.Mouse, position, viewport.mapToGlobal(position))
            QtWidgets.QApplication.sendEvent(viewport, context)
        menu = plot.findChild(QtWidgets.QMenu, "loopMenu")
        assert menu is not None and menu.isVisible() and menu.graphicsProxyWidget() is None
        rendered = QtTest.QSignalSpy(plot.getViewBox().schematicRendered)
        next(item for item in menu.actions() if item.text() == action).trigger()
        menu.close()
        assert rendered or rendered.wait(5000)

    try:
        qapp.processEvents()
        initial = plot.viewRange()[0]
        intermediate_updates = []
        plot.getViewBox().sigXRangeChanged.connect(lambda *_: intermediate_updates.append(dialog.updatesEnabled()))
        assert plot.cursor_time_from_x(1e6) == pytest.approx(300e-6)
        select_action("Slices 1/2", "Expand this loop", mouse=True)
        assert plot.viewRange()[0] == pytest.approx(initial)
        assert intermediate_updates and not any(intermediate_updates)
        assert plot.cursor_time_from_x(1e6) == pytest.approx(500e-6)
        select_action("Repetitions 1/1000001", "Expand this loop")
        assert "preview limit" in dialog.ppg_execution_notice.text()
        assert plot.cursor_time_from_x(1e6) == pytest.approx(500e-6)
        select_action("Slices ×2", "Collapse this loop")
        assert plot.cursor_time_from_x(1e6) == pytest.approx(300e-6)
    finally:
        dialog.close()
        gui.close()


def test_live_ppg_loop_arrows_follow_nested_program_lists(qapp, isolated_settings):
    gui = GUIapp()
    gui.expand_ppg_loops = False
    records = program_records(
        "define list<grad_scalar> Scale = {10, 20, 30, 40}\n"
        "define list<delay> Wait = {$Delays}\n"
        "define list<frequency> Tx = {$Frequencies}\n"
        "outer, 0u\nloop Slices\n{\n"
        "Wait grad_ramp{0,0,Scale}\n1u Tx:f1\n(p0 ph1):f1\n"
        "0u Scale.inc Wait.inc Tx.inc ipp1\n}\n"
        "lo to outer times Repetitions\nph1 = 0 1 2 3\n",
        Path("indexed.ppg"),
    )
    gui.pulseProgramStructure = evaluate_program(records, {
        "Slices": "2", "Repetitions": "1000001", "P": "( 1 )\n10",
        "Delays": "( 4 )\n0.0001 0.0002 0.0003 0.0004", "Frequencies": "( 4 )\n100 200 300 400",
    }, "indexed.ppg")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    gui.show_sequence_schematic()
    dialog = gui._sequenceSchematicDialog
    plot = dialog.findChild(pg.PlotWidget)

    def values():
        events = gui.build_full_ppg_schematic_events()
        gradient = next(event for event in events if event["kind"] == "gradient")
        level = gui.resolve_ppg_gradient_component("Scale", 2, list_indices=gradient["gradient_list_indices"])
        frequency = next(event["frequency_offsets"][0][3:] for event in events if event.get("frequency_offsets"))
        phase = next(event["programmed_phase_entry"][0] for event in events if event["kind"] == "rf")
        return level, gradient["duration"], frequency, phase

    def arrow(label):
        return next((item, button) for item in plot.items() if isinstance(item, QtWidgets.QGraphicsProxyWidget)
                    for button in item.widget().findChildren(QtWidgets.QToolButton) if button.accessibleName() == label)

    try:
        assert values() == (10, 0.0001, (100, 100), 0)
        qapp.processEvents()
        before = plot.viewRange()[0]
        proxy, button = arrow("Next Repetitions iteration")
        center = proxy.deviceTransform(plot.viewportTransform()).map(QtCore.QPointF(button.geometry().center()))
        QtTest.QTest.mouseClick(plot.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=center.toPoint())
        qapp.processEvents()
        assert plot.viewRange()[0] == pytest.approx(before)
        assert values() == (30, 0.0003, (300, 300), 180)
        arrow("Next Slices iteration")[1].click()
        qapp.processEvents()
        assert values() == (40, 0.0004, (400, 400), 270)
        arrow("Next Slices iteration")[1].click()
        qapp.processEvents()
        assert values() == (30, 0.0003, (300, 300), 180)
        arrow("Previous Repetitions iteration")[1].click()
        qapp.processEvents()
        assert values() == (10, 0.0001, (100, 100), 0)
    finally:
        dialog.close()
        gui.close()


def test_source_shape_edit_keeps_zero_iteration_visible_and_renders_the_new_samples(qapp):
    gui = schematic_test_window()
    gui.expand_ppg_loops = False
    gui.ppg_expanded_loops = {}
    records = program_records(
        "define delay Window = {$Duration}\n"
        "define list<grad_shape> Shape = {$Samples}\n"
        "define list<grad_scalar> OnOff = {0, 1}\n"
        "start, Window grad_shape{0,0,Shape()*OnOff}\n"
        "0u OnOff.inc\nlo to start times 2\n",
        Path("shape.ppg"),
    )
    plot = pg.PlotWidget()
    try:
        for duration, samples in ((.002, "2 4"), (.0002, "3 5")):
            gui.pulseProgramStructure = evaluate_program(
                records, {"Duration": str(duration), "Samples": f"( 2 )\n{samples}"}, "shape.ppg",
            )
            gui.pulseProgramStructure["execute_counted_loops"] = True
            gui.ppg_loop_iterations = {}
            gui.render_full_ppg_schematic(plot, delay_scale="proportional")
            zero, = [line for line in plot.listDataItems()
                     if "The programmed waveform is zero in this iteration" in line.toolTip()]
            assert plot.cursor_time_from_x(zero.getData()[0][-1]) == pytest.approx(duration)
            loop = next(event for event in gui.build_full_ppg_schematic_events() if event["kind"] == "loop")
            gui.ppg_loop_iterations = {loop["selection_key"]: 1}
            gui.render_full_ppg_schematic(plot, delay_scale="proportional")
            trace, = [line for line in plot.listDataItems() if line.toolTip().startswith("Gz programmed gradient")]
            _, readings, _ = waveform_values_at(plot, trace.getData()[0][0], 1.)
            assert list(readings.values()) == [f"{samples.split()[0]}%"]
    finally:
        plot.close()


def test_full_ppg_uses_caption_for_expanded_epi_loop(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.pulseProgramStructure = {
        "records": [{"source": "epi.mod", "line": i, "text": code} for i, code in enumerate([
            "start, (rde1 de1 adc_job0 ph0 syrec_job0) (1u 1u ph1:r):f_job0",
            "0u gc_control", "{", "EpiD4 grad_shape <xyzb0> {a}",
            "loop PVM_EpiEchoCounter", "{", "EpiD5 grad_shape <xyzb0> {b}", "}", "}",
            "EpiD2 dwgen_job0", "EpiD0 eoscnpzbwrif_job0", "lo to start times NR",
        ])],
        "gradient_vectors": [np.zeros((3, 2)), np.zeros((3, 2))],
        "parameters": {
            "PVM_EpiEchoCounter": 32, "NR": 3, "PVM_EpiGradDwellTime": 1.0, "PVM_EpiPlateau": .004,
            "PVM_EpiModuleTime": .1, "EpiD0": 1e-6, "EpiD1": 3e-6, "EpiD2": 75e-6, "EpiD3": 1e-6,
        },
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)
    labels = [item.toPlainText() for item in plot.items() if isinstance(item, pg.TextItem)]
    assert "EPI readout · 100 µs · 32 echo pairs" in labels
    brackets = [curve.toolTip() for curve in plot.listDataItems() if "Count expression:" in curve.toolTip()]
    assert len(brackets) == 1 and "Count expression: NR" in brackets[0]
    plot.close()


@pytest.mark.parametrize("source", ["MGE.ppg", "RARE.ppg", "custom.ppg"])
def test_full_ppg_labels_echo_loops_consistently(qapp: QtWidgets.QApplication, source: str) -> None:
    gui = schematic_test_window()
    gui.pulseProgramStructure = {
        "records": [
            {"source": source, "line": 100, "text": "echo, 10u"},
            {"source": source, "line": 104, "text": "lo to echo times l10"},
        ],
        "loop_values": {"l10": 9},
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    labels = {item.toPlainText() for item in plot.items() if isinstance(item, pg.TextItem)}
    assert "Echoes ×9" in labels
    plot.close()


def test_full_ppg_reuses_validated_events_on_open_and_live_refresh(qapp, monkeypatch):
    gui = GUIapp()
    gui.pulseProgramStructure = evaluate_program(program_records("20u\n", Path("demo.ppg")), {}, "demo.ppg")
    initial = gui.build_full_ppg_schematic_events()
    gui.pulseProgramStructure = evaluate_program(program_records("40u\n", Path("demo.ppg")), {}, "demo.ppg")
    updated = gui.build_full_ppg_schematic_events()
    calls = []

    def should_not_resolve():
        calls.append(True)
        return []

    monkeypatch.setattr(gui, "build_full_ppg_schematic_events", should_not_resolve)
    try:
        gui.show_sequence_schematic(ppg_events=initial)
        dialog = gui._sequenceSchematicDialog
        plot = dialog.findChild(pg.PlotWidget)
        assert plot.cursor_event_times[-1] == pytest.approx(20e-6)
        initial_range = plot.viewRange()
        dialog.refresh_schematic(updated)
        assert plot.cursor_event_times[-1] == pytest.approx(40e-6)
        assert plot.viewRange() == initial_range
        assert not calls
    finally:
        gui.close_sequence_schematic()
        gui.close()


def test_full_ppg_overlays_distinct_loop_gradient_amplitudes(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    program = [
        "ssfp, 10u",
        "d4 grad_ramp{10, PVM_EncGenValues1*g3, 0}",
        "0u PVM_EncGenValues1.inc",
        "lo to ssfp times l4",
    ]
    gui.pulseProgramStructure = {
        "records": [{"source": "FISP.ppg", "line": i, "text": code} for i, code in enumerate(program)],
        "loop_values": {"l4": 100},
        "parameters": {
            "d4": 144e-6, "g3": 20, "PVM_EncGenValues1": [0.0, -1.0, 1.0] + [0.0] * 97,
        },
        "gradient_ramps": [[0., 1.]] * 3,
        "gradient_ramp_durations": [100e-6] * 3,
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    def endpoints(axis):
        return [curve.getData()[1][-1] for curve in plot.listDataItems()
                if curve.toolTip().startswith(f"{axis} PPG expression:")
                and np.ptp(curve.getData()[1]) > 0]

    np.testing.assert_allclose(sorted(endpoints("Gy")), [2 - .42 * .2, 2 + .42 * .2])
    np.testing.assert_allclose(endpoints("Gx"), [3 + .42 * .1])
    assert any("l4 ×100" == item.toPlainText() for item in plot.items() if isinstance(item, pg.TextItem))
    plot.close()


def test_full_ppg_shows_frequency_offsets_and_the_loop_range(
    qapp: QtWidgets.QApplication, tmp_path: Path,
) -> None:
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "_FCube1.output").write_text(
        'Frequency list "rxFreq" -- misc list #0\n: 1 item\n=====\n0.000125\n\n'
        'Frequency list "sliceFreq" -- misc list #3\n: 3 items\n=====\n-0.002 0.003\n0.010\n'
    )
    (tmp_path / "pulseprogram.precomp").write_text(
        "10u rxFreq(receive):f1\n"
        "0u sliceFreq.res\n"
        "slice, 10u sliceFreq :f1\n"
        "1m\n"
        "0u sliceFreq.inc\n"
        "lo to slice times 2\n"
    )
    gui = schematic_test_window()
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), "demo.ppg")
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    labels = {item.toPlainText(): item.toolTip() for item in plot.items() if isinstance(item, pg.TextItem)}
    assert "rxFreq" in labels["Rx f1 · +125 Hz"]
    assert "sliceFreq" in labels["Tx f1 · −2 to +3 kHz"]
    before_y = plot.viewRange()[1]
    minimum_height = plot.minimumHeight()
    right = plot.viewRange()[0][1]
    plot.setXRange(right + 1, right + 3, padding=0)
    assert plot.viewRange()[1] == before_y
    assert plot.minimumHeight() == minimum_height
    plot.close()


@pytest.mark.parametrize("advance_inside_echo", [False, True])
def test_full_ppg_marks_phase_changes_in_expanded_echoes(qapp, advance_inside_echo):
    gui = GUIapp()
    gui.expand_ppg_loops = False
    advance = "ipp1\n" if advance_inside_echo else ""
    program = (f"echo, (p0 ph1):f1\n90u\n{advance}lo to echo times 2\n"
               "ipp1\nipp3\nph1 = 0 1 2\nph3 = 2 0\n")
    gui.pulseProgramStructure = evaluate_program(program_records(program, Path("phase.ppg")),
                                                  {"P": "( 1 )\n10"}, "phase.ppg")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    loop = next(event for event in gui.build_full_ppg_schematic_events() if event["kind"] == "loop")
    gui.ppg_expanded_loops = {loop["selection_key"]: None}
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        assert not any(curve.toolTip().startswith(("Phase ph1 ·", "Phase ph3 ·")) for curve in plot.listDataItems())
        applied = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Tx f1 phase ·")]
        second_phase = 90 if advance_inside_echo else 0
        assert [curve.toolTip().splitlines()[0] for curve in applied] == ["Tx f1 phase · 0°", f"Tx f1 phase · {second_phase}°"]
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) for curve in applied] == pytest.approx((0., 100e-6))
    finally:
        plot.close()
        gui.close()


def test_full_ppg_uses_explicit_ramp_time(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.pulseProgramStructure = {
        "records": [{"source": "SvGradTest.ppg", "line": 1, "text": "d3 grad_ramp<magnet_coord, d5>{20,0,0}"}],
        "parameters": {"d3": .01, "d5": .002},
        "gradient_ramps": [[0, 1]] * 3,
        "gradient_ramp_durations": [.000144] * 3,
    }
    event, = gui.build_full_ppg_schematic_events()
    assert event["gradient_ramp_token"] == "d5"
    assert event["gradient_ramp_duration"] == pytest.approx(.002)
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot, delay_scale="proportional")
    ramp = next(curve for curve in plot.listDataItems() if curve.toolTip().startswith("Gx PPG expression:"))
    assert "Ramp time: 2.000 ms" in ramp.toolTip()
    assert np.ptp(ramp.getData()[0]) == pytest.approx(40)
    plot.close()


@pytest.mark.parametrize("delay_us, shape, suffix, sample_us, expected", [
    (20, "100u", "(p1):f1\n80u\n", [10, 30, 70, 90, 120], [10, 20, 30, 40, 40]),
    (120, "shapeTime", "10u\n", [5, 15, 25, 50, 110, 125], [10, 20, 30, 40, 40, 40]),
    (20, "100u", "", [10, 30, 60, 90], [10, 20, 30, 40]),
    (20, "100u", "30u\n0u grad_off<0u>\n50u\n", [30, 45, 70], [20, 20, None]),
])
def test_full_ppg_gradient_shape_uses_its_own_duration(qapp, tmp_path, delay_us, shape, suffix, sample_us, expected):
    text = ('"shapeTime = 40u"\ndefine list<grad_shape> shape = {0.25, 0.5, 0.75, 1}\n'
            f'{delay_us}u grad_shape<magnet_coord,{shape}>{{40*shape(),0,0}}\n{suffix}exit\n')
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = True
    gui.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {"P": "(1..1)\n60"}, "demo.ppg")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    events = gui.build_full_ppg_schematic_events()
    gradient = events[0]
    assert gradient["duration"] == pytest.approx(delay_us * 1e-6)
    assert gradient["gradient_shape_duration"] == pytest.approx((40 if shape == "shapeTime" else 100) * 1e-6)
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        for time_us, amplitude in zip(sample_us, expected, strict=True):
            x = plot.cursor_x_from_time(time_us * 1e-6)
            _, values, _ = waveform_values_at(plot, x, plot.cursor_lanes["Gx"] + .1)
            assert values.get("Gx") == (f"{amplitude}%" if amplitude is not None else None)
        if not suffix:
            assert max(plot.cursor_event_times) == pytest.approx(100e-6)
    finally:
        plot.close()


def test_full_ppg_topspin_rectangular_gradients_switch_and_hold(qapp, tmp_path):
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "acqus").write_text(
        "##$GPX= (2..2)\n20\n##$GPY= (2..2)\n0\n##$GPZ= (2..2)\n40\n"
    )
    (tmp_path / "pulseprogram").write_text("300u gron2*-0.5\n1m\n100u groff\n")
    gui = schematic_test_window()
    gui.expand_ppg_loops = True
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    events = gui.build_full_ppg_schematic_events()
    switches = [event for event in events if event["kind"] == "gradient"]
    assert [event["text"] for event in switches] == ["300u gron2*-0.5", "100u groff"]
    assert [event["gradient_ramp_duration"] for event in switches] == [0, 0]
    assert [event["duration"] for event in events] == pytest.approx([300e-6, 1e-3, 100e-6])
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        transitions = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Gz PPG expression:")
                       and np.ptp(curve.getData()[1]) > 0]
        assert len(transitions) == 2
        for curve, time in zip(transitions, [0, 1.3e-3], strict=True):
            assert [plot.cursor_time_from_x(x) for x in curve.getData()[0]] == pytest.approx([time, time])
        assert "Resolved target(s): -20%" in transitions[0].toolTip()
        assert "Resolved target(s): 0%" in transitions[1].toolTip()
    finally:
        plot.close()


def test_full_ppg_topspin_shaped_gradient_releases_during_delay(qapp, tmp_path):
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "acqus").write_text(
        "##$GPX= (0..0)\n0\n##$GPY= (0..0)\n0\n##$GPZ= (0..0)\n40\n##$GPNAM= (0..0)\n<tiny>\n"
    )
    library = tmp_path / "lists" / "gp"
    library.mkdir(parents=True)
    (library / "tiny").write_text("##NPOINTS=2\n##XYDATA= (X++(Y..Y))\n0.5\n1\n##END=\n")
    (tmp_path / "pulseprogram").write_text("100up:gp0\n100up:gp0\n50u\nexit\n")
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = True
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")

        def gradient_at(time_us):
            x = plot.cursor_x_from_time(time_us * 1e-6)
            return waveform_values_at(plot, x, plot.cursor_lanes["Gz"] + .1)[1]

        assert gradient_at(75) == {"Gz": "40%"}
        assert gradient_at(125) == {"Gz": "20%"}
        assert gradient_at(175) == {"Gz": "40%"}
        assert gradient_at(225) == {}
    finally:
        plot.close()


@pytest.mark.parametrize("alignment, rf_start, gradient_start, rf_us, gradient_us", [
    (None, 0, 0, 80, 120), ("center", 20, 0, 80, 120), ("ralign", 40, 0, 80, 120),
    ("center", 0, 20, 120, 80),
])
def test_full_ppg_topspin_overlays_rf_and_legacy_gradient_tracks(
    qapp, tmp_path, alignment, rf_start, gradient_start, rf_us, gradient_us,
):
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "acqus").write_text(
        f"##$P= (1..2)\n{rf_us} {gradient_us}\n##$GPX= (0..0)\n0\n##$GPY= (0..0)\n0\n"
        "##$GPZ= (0..0)\n40\n##$GPNAM= (0..0)\n<tiny>\n"
    )
    library = tmp_path / "lists" / "gp"
    library.mkdir(parents=True)
    (library / "tiny").write_text("##NPOINTS=2\n##XYDATA= (X++(Y..Y))\n0.5\n1\n##END=\n")
    tracks = "(p1 ph1):f1 (p2:gp0)"
    if alignment:
        tracks = f"({alignment} {tracks})"
    (tmp_path / "pulseprogram").write_text(f"{tracks}\n50u\nexit\nph1= 1\n")
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = True
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    events = gui.build_full_ppg_schematic_events()
    event, = [event for event in events if event["kind"] == "rf"]
    gradient = event["parallel_gradient"]
    pulse, = event["rf_pulses"]
    assert event["duration"] == pytest.approx(120e-6)
    assert (pulse["rf_start_offset"], gradient["gradient_start_offset"]) == pytest.approx(
        (rf_start * 1e-6, gradient_start * 1e-6)
    )
    assert pulse["programmed_phase_entry"][0] == 90
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")

        def gradient_at(time_us):
            return waveform_values_at(plot, plot.cursor_x_from_time(time_us * 1e-6), plot.cursor_lanes["Gz"] + .1)[1]

        assert gradient_at(gradient_start + .75 * gradient_us) == {"Gz": "40%"}
        assert gradient_at(140) == {}
        if gradient_start:
            assert gradient_at(10) == {}
            assert gradient_at(110) == {}
    finally:
        plot.close()


def test_full_ppg_draws_continuous_rf_across_timed_instructions(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = True
    gui.pulseProgramStructure = {
        "records": [{"source": "demo", "line": line, "text": text}
                    for line, text in enumerate(("0u cw:f2", "100u", "20u", "0u do:f2", "50u"), 1)],
        "parameters": {},
        "execute_counted_loops": True,
    }
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        trace, = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("CW · f2")]
        assert plot.cursor_time_from_x(trace.getData()[0]).tolist() == pytest.approx([0, 120e-6])
    finally:
        plot.close()


@pytest.mark.parametrize(("command", "header"), [("cpds2", ""), ("cpd2", 'bilev "l31=1"\n')])
def test_full_ppg_draws_cpd_pulses_with_channel_phase_and_restart(qapp, command, header) -> None:
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = True
    gui.pulseProgramStructure = {
        "records": [{"source": "demo", "line": line, "text": text}
                    for line, text in enumerate((f"0u {command}:f2", "15u", f"0u {command}:f2", "5u", "0u do:f2"), 1)],
        "parameters": {"pcpd2": 10e-6},
        "cpd_program_names": {2: "cycle"},
        "cpd_program_sources": {
            "cycle": header + "1 pcpd:0 pl=4 fq=-200\npcpd:sp2:180 pl=9 fq=200\njump to 1\n",
        },
        "execute_counted_loops": True,
    }
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        traces = [curve for curve in plot.listDataItems()
                  if (getattr(curve, "cursor_channel", None) == "RF phase"
                      and curve.toolTip().startswith(command.upper()))]
        first, restarted = traces
        assert plot.cursor_time_from_x(first.cursor_samples[1]) == pytest.approx([0, 10e-6, 10e-6, 15e-6])
        assert first.cursor_samples[2][::2] == pytest.approx([0, 180])
        assert "Shape selectors: sp2" in first.toolTip()
        assert plot.cursor_time_from_x(restarted.cursor_samples[1]) == pytest.approx([15e-6, 20e-6])
        assert restarted.cursor_samples[2][0] == 0
        x = plot.cursor_x_from_time(12e-6)
        channel, values, _ = waveform_values_at(plot, x, plot.cursor_lanes["RF"] + 0.22)
        assert channel == "RF"
        assert values["CPD power"] == "9 W"
        assert values["CPD carrier offset"] == "200 Hz"
    finally:
        plot.close()


@pytest.mark.parametrize("start_command", ["cpds2", "cpdngs2"])
def test_full_ppg_resumes_cpd_at_the_interrupted_line(qapp, start_command) -> None:
    program = (f"0u {start_command}:f2", "13u", "100u do:f2", "0u cpd2:f2 cpd2:f3", "17u",
               "0u do:f2 do:f3", "11u", "0u cpds2:f2", "10u", "0u do:f2")
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = True
    gui.pulseProgramStructure = {
        "records": [{"source": "demo", "line": line, "text": text} for line, text in enumerate(program, 1)],
        "parameters": {"pcpd2": 1e-5, "pcpd3": 1e-5},
        "cpd_program_names": {2: "cycle"},
        "cpd_program_sources": {"cycle": "1 pcpd:0\npcpd:180\npcpd:270\njump to 1\n"},
        "execute_counted_loops": True,
    }
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")

        def phase_at(time):
            x = plot.cursor_x_from_time(time * 1e-6)
            return waveform_values_at(plot, x, plot.cursor_lanes["RF phase"] + 0.4)[1]

        assert phase_at(12) == ({"CPDS2 · f2 · cycle": "180°"} if start_command == "cpds2" else {})
        if start_command == "cpdngs2":
            assert all("CPDNGS2" not in curve.toolTip() for curve in plot.listDataItems())
        assert phase_at(80) == {}
        assert phase_at(114) == {"CPD2 · f2 · cycle": "180°", "CPD2 · f3 · cycle": "0°"}
        assert phase_at(125) == {"CPD2 · f2 · cycle": "270°", "CPD2 · f3 · cycle": "180°"}
        assert phase_at(145) == {"CPDS2 · f2 · cycle": "0°"}
    finally:
        plot.close()


@pytest.mark.parametrize("restart_in_iteration", [True, False])
def test_full_ppg_draws_only_known_cpd_timing_in_a_collapsed_loop(qapp, tmp_path, restart_in_iteration) -> None:
    opening = ("repeat, 0u cpds2:f2\n13u\n4u do:f2\n0u cpd2:f2\n15u\n" if restart_in_iteration
               else "0u cpds2:f2\nrepeat, 15u\n")
    text = opening + "lo to repeat times 5\n30u\n0u do:f2\nexit\n"
    structure = evaluate_program(program_records(text, tmp_path / "demo"), {"PCPD2": "10", "CPDPRG2": "<cycle>"}, "demo")
    structure["cpd_program_sources"] = {"cycle": "1 pcpd:0\npcpd:180\npcpd:270\njump to 1\n"}
    structure["execute_counted_loops"] = True
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = False
    gui.ppg_expanded_loops = {}
    gui.ppg_loop_iterations = {}
    gui.unresolved_condition = None
    gui.pulseProgramStructure = structure
    loop = next(event for event in gui.build_full_ppg_schematic_events() if event["kind"] == "loop")
    gui.ppg_loop_iterations = {loop["selection_key"]: 2}
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")

        def phase_at(time):
            x = plot.cursor_x_from_time(time * 1e-6)
            return waveform_values_at(plot, x, plot.cursor_lanes["RF phase"] + 0.4)[1]

        assert phase_at(12) == ({"CPDS2 · f2 · cycle": "180°"} if restart_in_iteration else {})
        assert phase_at(20) == ({"CPD2 · f2 · cycle": "180°"} if restart_in_iteration else {})
        assert phase_at(35) == {}
    finally:
        plot.close()


def test_full_ppg_shaped_pulse_uses_channel_power_only_with_currentpower(qapp, tmp_path) -> None:
    from simview_app.pulse_program.ppg_source import add_program_waveforms

    text = ("define list<power> power={ Watt 12 }\ndefine list<pulse> lengths={25}\n"
            "1u power:f1\n(lengths:sp0):f1\nlengths:sp0 (currentpower):f1\nexit\n")
    structure = evaluate_program(program_records(text, tmp_path / "demo"), {}, "demo")
    add_program_waveforms(structure, {"ACQ_RfShapes": [{"waveform": "shape", "power_watts": 5}]},
                          {"shape": [[20, 0], [100, 25]]})
    structure["execute_counted_loops"] = True
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = True
    gui.pulseProgramStructure = structure
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        rf = [curve.toolTip() for curve in plot.listDataItems()
              if curve.toolTip().startswith("PPG RF pulse: lengths")]
        assert len(rf) == 2
        assert "Programmed power · 5 W" in rf[0]
        assert "Programmed power · 12 W" in rf[1]
    finally:
        plot.close()


def test_full_ppg_draws_saved_cpd_shapes_at_the_programmed_dwell(qapp, tmp_path) -> None:
    from utils.simUtilsBrkr import read_pulse_program_structure

    for kind in ("cpd", "wave"):
        (tmp_path / "lists" / kind).mkdir(parents=True)
    (tmp_path / "lists/cpd/demo").write_text("1 pcpd*2:sp2:170\njump to 1\n")
    (tmp_path / "lists/wave/demo_shape").write_text(
        "##TITLE= demo\n##XYPOINTS= (XY..XY)\n20, 0\n60, 35\n90, 270\n0, 0\n##END=\n")
    (tmp_path / "acqus").write_text("##$CPDPRG2= <demo>\n##$PCPD2= 10\n##$SPNAM= (2..2)\n<demo_shape>\n")
    (tmp_path / "pulseprogram").write_text("0u cpds2:f2\n13u\n0u do:f2\nexit\n")
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = True
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        for time, amplitude, phase in [(2e-6, "20%", "170°"), (7e-6, "60%", "205°"), (12e-6, "90%", "80°")]:
            x = plot.cursor_x_from_time(time)
            _, rf_values, caption = waveform_values_at(plot, x, plot.cursor_lanes["RF"] + 0.22)
            _, phase_values, _ = waveform_values_at(plot, x, plot.cursor_lanes["RF phase"] + 0.42)
            assert rf_values["CPD envelope · f2"] == amplitude
            assert phase_values["CPDS2 · f2 · demo"] == phase
            assert "demo_shape" in caption or any(
                "demo_shape" in curve.toolTip() for curve in plot.listDataItems()
                if getattr(curve, "cursor_channel", None) == "RF")
        shape, = [curve for curve in plot.listDataItems()
                  if getattr(curve, "cursor_samples", ("",))[0] == "CPD envelope · f2"]
        assert plot.cursor_time_from_x(shape.cursor_samples[1])[-1] == pytest.approx(13e-6)
    finally:
        plot.close()


def test_full_ppg_keeps_centered_rf_pulses_on_both_channels(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.pulseProgramStructure = {
        "records": [{
            "source": "SvFreeGradRF.ppg", "line": 40, "text": "(center (p0 ph0):f1 (p1 ph1):f2)",
        }],
        "parameters": {"p0": .001, "p1": .002},
    }
    event, = gui.build_full_ppg_schematic_events()
    assert event["rf_alignment"] == "center"
    assert event["duration"] == pytest.approx(.002)
    assert [p["rf_channel"] for p in event["rf_pulses"]] == [1, 2]
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot, delay_scale="proportional")
    rf = {c.toolTip().splitlines()[0]: c.getData()[0] for c in plot.listDataItems()
          if c.toolTip().startswith("PPG RF pulse:")}
    np.testing.assert_allclose(rf["PPG RF pulse: p0"][[0, -1]], [10, 30])
    np.testing.assert_allclose(rf["PPG RF pulse: p1"][[0, -1]], [0, 40])
    plot.close()


def test_full_ppg_draws_every_ramp_after_gradient_variants_return_to_zero(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    program = ["d4 grad_ramp{0, first, 0}", "d4 grad_off", "d4 grad_ramp{0, second, 0}"]
    zero = np.array([0.0])
    targets = np.linspace(-0.2, 0.2, 9)
    gui.pulseProgramStructure = {
        "records": [{"source": "demo.ppg", "line": i, "text": code} for i, code in enumerate(program)],
        "parameters": {"d4": 144e-6},
        "ramped_gradient_targets": [(zero, np.array([-.1, 0, .1]), zero), None, (zero, targets, zero)],
        "gradient_ramps": [[0, .5, 1]] * 3,
        "gradient_ramp_durations": [110e-6] * 3,
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    ramps = [curve.getData()[1] for curve in plot.listDataItems()
             if curve.toolTip().startswith("Gy PPG expression: second") and len(curve.getData()[0]) == 3]
    np.testing.assert_allclose([values[0] for values in ramps], 2)
    np.testing.assert_allclose(sorted(values[-1] for values in ramps), 2 + .42 * targets)
    plot.close()


def test_full_ppg_scales_idle_delays_and_keeps_their_duration_labels(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.pulseProgramStructure = {
        "records": [
            {"source": "demo.ppg", "line": 1, "text": "d0"},
            {"source": "demo.ppg", "line": 2, "text": "d1"},
        ],
        "parameters": {"d0": 0.8, "d1": 0.001},
    }
    plot = pg.PlotWidget()
    plot.resize(1000, 500)
    plot.show()
    qapp.processEvents()
    widths = {}
    for scale in ("proportional", "compressed", "uniform"):
        gui.render_full_ppg_schematic(plot, delay_scale=scale)
        delays = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("PPG delay:")]
        widths[scale] = [np.ptp(curve.getData()[0]) for curve in delays]
        for curve, caption in zip(delays, ("d0 · 800 ms", "d1 · 1 ms"), strict=True):
            plot.setXRange(*curve.getData()[0][[0, -1]], padding=0)
            assert any(item.toPlainText() == caption for item in plot.items() if isinstance(item, pg.TextItem))
    assert widths["proportional"][0] / widths["proportional"][1] == pytest.approx(800)
    assert widths["compressed"][0] < widths["proportional"][0] / 10
    assert widths["uniform"][0] == pytest.approx(widths["uniform"][1])
    plot.close()


@pytest.mark.parametrize("scale", ["proportional", "uniform"])
def test_full_ppg_gradient_ramp_continues_across_following_delays(qapp: QtWidgets.QApplication, scale: str) -> None:
    gui = schematic_test_window()
    program = ["5u grad_ramp{-20, 0, 0}", "10u", "d1x", "d4 grad_ramp{10, 0, 0}"]
    gui.pulseProgramStructure = {
        "records": [{"source": "FISP.ppg", "line": i, "text": code} for i, code in enumerate(program)],
        "delay_names": ["d1x"],
        "parameters": {"d1x": 574.5e-6, "d4": 144e-6},
        "gradient_ramps": [[0., .5, 1.]] * 3,
        "gradient_ramp_durations": [110e-6] * 3,
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot, delay_scale=scale)

    curves = plot.listDataItems()
    prephaser = next(curve for curve in curves if curve.toolTip().startswith("Gx PPG expression: -20"))
    delays = [curve.getData()[0] for curve in curves if curve.toolTip().startswith("PPG delay:")]
    transition_end = delays[1][0] + np.ptp(delays[1]) * 95 / 574.5
    assert prephaser.getData()[0][-1] == pytest.approx(transition_end)
    hold = next(curve for curve in curves if not curve.toolTip() and np.allclose(curve.getData()[1], 3 - .42 * .2))
    assert hold.getData()[0][0] == pytest.approx(transition_end)
    plot.close()


def test_full_ppg_wheel_zoom_changes_one_axis_at_a_time(qapp: QtWidgets.QApplication) -> None:
    view = SchematicViewBox()
    view.separate_zoom = True
    plot = pg.PlotWidget(viewBox=view)
    plot.resize(600, 400)
    plot.show()
    view.setRange(xRange=(0, 10), yRange=(0, 10), padding=0)
    qapp.processEvents()
    view.fit_range = view.viewRange()
    pos = plot.mapFromScene(view.sceneBoundingRect().center())
    viewport = plot.viewport()
    zoom_ratios = []
    for modifier, axis in (
        (QtCore.Qt.KeyboardModifier.NoModifier, 0),
        (QtCore.Qt.KeyboardModifier.ShiftModifier, 1),
    ):
        before = view.viewRange()
        event = QtGui.QWheelEvent(
            QtCore.QPointF(pos), QtCore.QPointF(viewport.mapToGlobal(pos)),
            QtCore.QPoint(), QtCore.QPoint(0, 120), QtCore.Qt.MouseButton.NoButton,
            modifier, QtCore.Qt.ScrollPhase.ScrollUpdate, False,
        )
        qapp.sendEvent(viewport, event)
        after = view.viewRange()
        assert np.ptp(after[axis]) < np.ptp(before[axis])
        np.testing.assert_allclose(after[1 - axis], before[1 - axis])
        zoom_ratios.append(np.ptp(after[axis]) / np.ptp(before[axis]))
    assert zoom_ratios[0] < zoom_ratios[1] < 1

    QtTest.QTest.mouseDClick(viewport, QtCore.Qt.MouseButton.LeftButton, pos=pos)
    QtTest.QTest.mouseRelease(viewport, QtCore.Qt.MouseButton.LeftButton, pos=pos)
    np.testing.assert_allclose(view.viewRange(), view.fit_range)
    plot.close()


def test_full_ppg_labels_rf_and_gradient_durations(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.pulseProgramStructure = {
        "records": [
            {"source": "demo.ppg", "line": 1, "text": "d4 grad_ramp{0, 0, 10}"},
            {"source": "demo.ppg", "line": 2, "text": "(p0:sp0 ph0):f1"},
            {"source": "demo.ppg", "line": 3, "text": "(p1 ph1):f1"},
        ],
        "parameters": {"d4": 144e-6, "p0": 0.0021, "p1": 0.0017},
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    labels = {item.toPlainText() for item in plot.items() if isinstance(item, pg.TextItem)}
    assert {"p0 · 2.1 ms", "p1 · 1.7 ms"} <= labels
    assert any(line.toolTip().startswith("PPG gradient: d4\nDuration: 144 µs") for line in plot.listDataItems())
    plot.close()


def test_full_ppg_shows_compiled_preparation_despite_saved_method_flags(
    qapp: QtWidgets.QApplication, tmp_path: Path,
) -> None:
    from utils.simUtilsBrkr import read_pulse_program_structure

    program = [
        "if (PVM_FovSatOnOff == On)", "{", '"Counter = 1"', "}",
        ";EXEC_begin FovSat FovSat()", "if(PVM_FovSatOnOff == On) {",
        '"fovWait = fovWait / 1000"',
        'if "Counter == 0"', "{", "20u", "}", "else", "{", "(fovPul:sp41):f1", "}",
        "fovWait", "}", ";EXEC_end FovSat",
        ";EXEC_begin FatSup FatSup()", "if(PVM_FatSupPerform == Yes) {", "(p0:sp40):f1", "}",
        ";EXEC_end FatSup",
    ]
    (tmp_path / "pulseprogram.precomp").write_text("\n".join(program))
    (tmp_path / "method").write_text("##$PVM_FovSatOnOff=Off\n##$PVM_FatSupPerform=No\n")
    (tmp_path / "acqp").touch()
    delays = " ".join(["0.000144"] + ["0"] * 255)
    (tmp_path / "_FCube1.output").write_text(
        f"delays [sec]: 256 items\n====\n{delays}\npulses [usec]: 256 items\n====\n"
        "1000\nloopcounters: 256 items\n====\n\n\ndelay increments\n"
        "fovWait: 2 0 0 1 in lines: 16\n"
        "fovPul: 4 0 1 1 in lines: 14\n",
    )
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), "demo.ppg")
    plot = pg.PlotWidget()

    gui.render_full_ppg_schematic(plot)

    labels = {item.toPlainText() for item in plot.items() if isinstance(item, pg.TextItem)}
    assert "FOV saturation" in labels
    assert any(line.toolTip().startswith("PPG delay: fovWait\nDuration: 144 µs") for line in plot.listDataItems())
    assert "Fat suppression" not in labels
    assert any(curve.toolTip().startswith("PPG RF pulse: fovPul") for curve in plot.listDataItems())
    plot.close()


def test_full_ppg_marks_ovs_inside_the_water_suppression_module(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    program = [";EXEC_begin WsOvsMain", "100u", ";EXEC_begin OVS", "200u grad_ramp{0,0,10}",
               ";EXEC_end OVS", "100u", ";EXEC_end WsOvsMain"]
    gui.pulseProgramStructure = {
        "records": [{"source": "WsOvs.mod", "line": i, "text": text} for i, text in enumerate(program, 1)],
        "parameters": {},
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)
    labels = {item.toPlainText() for item in plot.items() if isinstance(item, pg.TextItem)}
    assert {"Water suppression", "Outer volume suppression (OVS)"} <= labels
    plot.close()


@pytest.mark.parametrize("command, expression", [
    ("grad_shape", "30"), ("grad_ramp", "PVM_SelIrSpoilAmp"), ("grad_ramp", "30"),
])
def test_full_ppg_uses_compiled_ramped_points_for_captured_gradients(
    qapp: QtWidgets.QApplication, tmp_path: Path, command: str, expression: str,
) -> None:
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "_FCube1.output").touch()
    (tmp_path / "pulseprogram.precomp").write_text(
        f"144u groff\n432u {command} {{0, 0, {expression}}}\n144u grad_off\n"
    )
    rows = ["Ramped 0.000, 0 1: 0.000000 0 0 0 0"] * 12
    rows[8] = "Ramped 0.000, 0 1: -0.296333 0 0 0 0"
    rows[10] = "Ramped 0.000, 0 1: -0.297000 0 0 0 0"
    (tmp_path / "_GCube.output").write_text(
        " n_gpoints = 2, n_gvecp = 1, n_gvec = 2, n_slices = 2\n"
        " digsgradchanmap = 0, 1, 2, 3\n"
        "Gcon: Gradient Points\n----\n" + "\n".join(rows) +
        "\nGcon: GradientVectorPoints\n----\n"
        "ramp 0: 1 items\n----\n0.5\n"
        "ramp 1: 1 items\n----\n0.5\n"
        "ramp 2: 1 items\n----\n0.5\n",
    )
    gui = schematic_test_window()
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), "demo.ppg", include_recorded_gradients=False)
    plot = pg.PlotWidget()

    gui.render_full_ppg_schematic(plot)

    ramp, hold = [curve for curve in plot.listDataItems()
                  if curve.toolTip().startswith(f"Gz PPG expression: {expression}")]
    assert ramp.opts["pen"].style() == hold.opts["pen"].style() == QtCore.Qt.PenStyle.SolidLine
    np.testing.assert_allclose(ramp.getData()[1], 1 + .42 * np.array([0, -.296333 / 2, -.296333]))
    np.testing.assert_allclose(hold.getData()[1], 1 - .42 * .296333)
    assert "Compiled Gcon ramped point" in ramp.toolTip()
    plot.close()


def test_full_ppg_follows_gcon_function_and_modifier_references(
    qapp: QtWidgets.QApplication, tmp_path: Path,
) -> None:
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "_FCube1.output").touch()
    (tmp_path / "pulseprogram.precomp").write_text("432u grad_ramp{0, 0, unknown*100}\n144u grad_off\n")
    (tmp_path / "_GCube.output").write_text(
        " n_gpoints = 2, n_gvecp = 0, n_gvec = 0, n_slices = 1\n"
        " digsgradchanmap = 0, 1, 2, 3\n"
        "Gcon: Gradient Points\n----\n"
        + "Ramped 0.000, 0 1: 0 0 0 0 0\n" * 4
        + "Ramped 0.000, 0 1: 0.1 7 1 0 0\n"
        "Ramped 0.000, 0 1: 0 0 0 0 0\n"
        "Gcon: Gradient Points to Function Relation\n----\n"
        " 7: 1 3 -0.5 9\n 9: 2 4 0.4 -1\n"
        "Gcon: Gradient Shape Values\n----\n"
        "shape 3: 3 items\n----\n-1 0 1\n"
        "shape 4: 1 item\n----\n0.5\n"
        "Gcon: Ramp Shape Values\n----\n"
        "ramp 0: 1 items\n----\n0.5\n"
        "ramp 1: 1 items\n----\n0.5\n"
        "ramp 2: 1 items\n----\n0.5\n"
    )
    gui = schematic_test_window()
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), "demo.ppg", include_recorded_gradients=False)
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    curves = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Gz PPG expression: unknown")]
    assert curves and all(curve.opts["pen"].style() == QtCore.Qt.PenStyle.SolidLine for curve in curves)
    targets = sorted({round(float(curve.getData()[1][-1]), 8) for curve in curves})
    np.testing.assert_allclose(targets, 1 + .42 * np.array([0., .1, .2]))
    plot.close()


@pytest.mark.parametrize("recorded_b0", [False, True])
def test_full_ppg_decodes_sampled_gradient_points_and_their_adc_window(
    qapp: QtWidgets.QApplication, tmp_path: Path, recorded_b0: bool,
) -> None:
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "method").write_text("##$PVM_SpatDimEnum=<2D>\n")
    (tmp_path / "acqp").touch()
    (tmp_path / "pulseprogram.precomp").write_text(
        'define delay SpirD0 = 12u\ndefine list<grad_shape> a={$GradShape}\n# 101 "Spiral.mod"\n'
        "SpirD0 dwgen_job0 grad_shape <xyzb0> {a(), b(), 0, 0}\n"
        "if (PVM_SpatDim == 3) {\n144u grad_ramp{0, 0, unknown}\n}\n"
    )
    (tmp_path / "_FCube1.output").write_text(
        " [9]: CPD for f1 on NCO1:\n cpd program: DWELL-PROGRAM\n"
        " fixdel(10.000000 usec) fcubeRtps[0]: set=DwenA, clr=none\n"
        " SpirD0 deccmd f1: CPDSNG prog 16 (CPDPRG17) via ptr 9 NEXTGRAD\n"
    )
    (tmp_path / "_GCube.output").write_text(
        " n_gpoints = 1, n_gvecp = 0, n_gvec = 0, n_slices = 1\n"
        " digsgradchanmap = 0, 1, 2, 3\n"
        "Gcon: Gradient Points\n----\n"
        "Shaped 0.000, 0 3: 0 0 0 0 1\n"
        "Shaped 0.000, 0 3: 0 0 0 1 1\n"
        "Shaped 0.000, 0 3: 0 0 0 2 0\n"
        + ("Shaped 0.000, 0 3: 0 0 0 2 1\n" if recorded_b0 else "")
        + "Gcon: Gradient Points to Function Relation\n----\n"
        " 0: 1 1 0.5 -1\n 1: 2 2 -0.25 -1\n"
        " 2: 1 1 0.1 -1\n"
        "Gcon: Gradient Shape Values\n----\n"
        "shape 1: 3 items\n----\n0.2 -0.4 0\n"
        "shape 2: 3 items\n----\n0 0.8 0\n"
    )
    gui = schematic_test_window()
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), "demo.ppg", include_recorded_gradients=False)
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    curves = plot.listDataItems()
    gradient = next(curve for curve in curves if curve.toolTip().startswith("Gx compiled gradient"))
    assert gradient.opts["stepMode"] == "right"
    np.testing.assert_allclose(gradient.getData()[1], 3 + .42 * np.array([.1, -.2, 0, 0]))
    adc = next(curve for curve in curves if curve.toolTip() == "ADC · 10 µs")
    assert np.ptp(adc.getData()[0]) == pytest.approx(.2)
    assert not any("unknown" in curve.toolTip() for curve in curves)
    if recorded_b0:
        b0, = [curve for curve in curves if curve.toolTip().startswith("B0 correction")]
        x = plot.cursor_x_from_time(6e-6)
        assert waveform_values_at(plot, x, plot.cursor_lanes["B0"] + .1)[1] == {"B0": "-4"}
    plot.close()


@pytest.mark.parametrize("nested", [False, True])
def test_full_ppg_uses_saved_b0_expression_with_xyz_only_compiler_output(qapp, tmp_path, nested):
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "acqp").touch()
    (tmp_path / "method").write_text("##$FieldGain=12\n##$FieldShape=( 3 )\n0 0.5 1\n"
                                    "##$FieldScale=( 2 )\n1 2\n")
    simulation = tmp_path / "mrScanSim" if nested else tmp_path
    simulation.mkdir(exist_ok=True)
    (simulation / "_FCube1.output").touch()
    (simulation / "pulseprogram.precomp").write_text(
        "define list<grad_shape> field = {$FieldShape}\n"
        "define list<grad_scalar> scale = {$FieldScale}\nscale.inc\n"
        "30u grad_shape<xyzb0>{0,0,0,field()*FieldGain*scale}\n"
        "10u grad_off<xyzb0,0u>\nexit\n"
    )
    (simulation / "_GCube.output").write_text(
        "n_gpoints = 2, n_slices = 1\ndigsgradchanmap = 0, 1, 2, 3\n"
        "Gcon: Gradient Points\n----\n"
        + ("Shaped 0, 0 3: 0 0 0 0 0\nRamped 0, 0 1: 0 0 0 0 0\n" * 3)
    )
    gui = schematic_test_window()
    gui.channels = []
    gui.pulseProgramStructure = read_pulse_program_structure(str(simulation), "demo.ppg", include_recorded_gradients=False)
    events = gui.build_full_ppg_schematic_events()
    assert events[0]["compiled_gradient_samples"].shape == (3, 3)
    assert events[0]["b0_samples"].tolist() == [0, 12, 24]
    assert events[1]["b0_samples"].tolist() == [0]


def test_full_ppg_decodes_a_sampled_shape_with_a_phase_encoding_list(
    qapp: QtWidgets.QApplication, tmp_path: Path,
) -> None:
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "pulseprogram.precomp").write_text(
        "vd1 grad_off\n6u grad_shape{0, shape()*phase, 0}\n144u grad_ramp<8u>{0, 0, 20}\n"
    )
    (tmp_path / "_FCube1.output").write_text('Delay list "vd1" -- : 1 item\n====\n0.005\n')
    (tmp_path / "_GCube.output").write_text(
        " n_gpoints = 3, n_slices = 1\n digsgradchanmap = 0, 1, 2, 3\n"
        "Gcon: Gradient Points\n----\n"
        + "".join("Ramped 0, 0 1: 0 0 0 0 0\n" f"Shaped 0, 0 3: 0 0 0 0 {int(axis == 1)}\n"
                  f"Ramped 0, 0 1: {0.2 if axis == 2 else 0} 0 0 0 0\n" for axis in range(3))
        + "Gcon: Gradient Points to Function Relation\n----\n0: 1 1 1 1\n1: 2 2 1 -1\n"
        "Gcon: Gradient Shape Values\n----\nshape 1: 3 items\n----\n0 0.5 0\n"
        "shape 2: 2 items\n----\n-1 1\n"
        "Gcon: Ramp Shape Values\n----\n" + "".join(f"ramp {axis}: 2 items\n----\n0 1\n" for axis in range(3))
    )
    gui = schematic_test_window()
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), "demo.ppg", include_recorded_gradients=False)
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)
    traces = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Gy compiled gradient")]
    assert len(traces) == 2
    np.testing.assert_allclose(sorted(curve.getData()[1][1] for curve in traces), [2 - .21, 2 + .21])
    assert any(isinstance(item, pg.TextItem) and item.toPlainText() == "vd1 · 5 ms" for item in plot.items())
    ramp = next(curve for curve in plot.listDataItems() if curve.toolTip().startswith("Gz PPG expression: 20"))
    assert ramp.opts["pen"].style() == QtCore.Qt.PenStyle.SolidLine
    assert np.ptp(ramp.getData()[0]) > 0
    plot.close()


@pytest.mark.parametrize("slice_alter", ["No", "Yes"])
def test_full_ppg_uses_only_active_slice_polarities(qapp, slice_alter: str) -> None:
    gui = schematic_test_window()
    program = [
        "slice, 10u grad_shape{0,0,shape()*plusminus}",
        "10u grad_ramp{g6,0,g5*plusminus}",
        "10u grad_shape{readout()*projection,0,shape()*plusminus}",
        "if(SliceAlter == Yes) {",
        "0u plusminus.inc",
        "lo to slice times 2",
        "}",
    ]
    shaped = np.zeros((3, 2, 3))
    shaped[2, :, 1] = [-20, 20]
    mixed = shaped.copy()
    mixed[0, :, 1] = [-10, 10]
    ramped = (np.array([.2]), np.array([0.]), np.array([.3, -.3]))
    gui.pulseProgramStructure = {
        "records": [{"source": "demo.ppg", "line": i, "text": code} for i, code in enumerate(program)],
        "parameters": {"SliceAlter": slice_alter},
        "ramped_gradient_targets": [None, ramped, None],
        "sampled_gradient_points": {0: shaped, 2: mixed},
    }

    events = gui.build_full_ppg_schematic_events()
    shapes, ramp, projections = [event for event in events if event["kind"] == "gradient"]
    assert any(event["kind"] == "loop" for event in events) == (slice_alter == "Yes")
    if slice_alter == "Yes":
        np.testing.assert_array_equal(shapes["compiled_gradient_samples"], shaped)
        np.testing.assert_array_equal(ramp["compiled_ramped_target"][2], [.3, -.3])
        np.testing.assert_array_equal(projections["compiled_gradient_samples"], mixed)
    else:
        np.testing.assert_array_equal(shapes["compiled_gradient_samples"], shaped[:, 0])
        np.testing.assert_array_equal(ramp["compiled_ramped_target"][2], [.3])
        np.testing.assert_array_equal(projections["compiled_gradient_samples"][0], mixed[0])
        np.testing.assert_array_equal(projections["compiled_gradient_samples"][2, :, 1], [-20, -20])
        assert shaped[2, 1, 1] == mixed[2, 1, 1] == 20


@pytest.mark.parametrize(("scales", "scale_cursor", "expected_scales"), [
    ((1, 1, 1, 1), 3, (1,)),
    ((.5, 1, 1.5, 2), 3, (.5, 1, 1.5, 2)),
    ((.5, 1, 2), 3, (.5, 1, 2)),
    ((.5, 2), 2, (2,)),
])
def test_full_ppg_decodes_chained_test_gradient_and_paired_adc(
    qapp: QtWidgets.QApplication, tmp_path: Path, scales: tuple[float, ...], scale_cursor: int,
    expected_scales: tuple[float, ...],
) -> None:
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "method").write_text("##$PVM_DummyScans=0\n")
    (tmp_path / "acqp").touch()
    (tmp_path / "pulseprogram.precomp").write_text(
        "define loopcounter lds = {$PVM_DummyScans}\n"
        "define delay readDur = 12u\n"
        "start, (rde1 de1 adc_job0 ph1) (1u 1u TxPhaseList:r):f_job0\n"
        "readDur dwgen_job0 grad_shape{0,0,shape()*enabled*scaling}\n"
        "1u enabled.inc\n"
        '"lds = lds - 1"\n'
        'if "lds> = 0" goto start\n'
    )
    (tmp_path / "_FCube1.output").write_text(
        " [9]: CPD for f1 on NCO1:\n cpd program: DWELL-PROGRAM\n"
        " fixdel(12.000000 usec) fcubeRtps[0]: set=DwenA, clr=none\n"
        " readDur deccmd f1: CPDSNG prog 16 (CPDPRG17) via ptr 9 NEXTGRAD\n"
    )
    (tmp_path / "_GCube.output").write_text(
        " n_gpoints = 1, n_slices = 1\n digsgradchanmap = 0, 1, 2, 3\n"
        "Gcon: Gradient Points\n----\n"
        + "Shaped 0, 0 3: 0 0 0 0 0\n" * 2
        + "Shaped 0, 0 3: 0 0 0 0 1\n"
        "Gcon: Gradient Points to Function Relation\n----\n"
        f"0: 1 1 1 1\n1: 2 2 1 2\n2: {scale_cursor} 3 0.5 -1\n"
        "Gcon: Gradient Shape Values\n----\n"
        "shape 1: 3 items\n----\n0 0.4 -0.2\n"
        "shape 2: 2 items\n----\n0 1\n"
        f"shape 3: {len(scales)} items\n----\n" + " ".join(map(str, scales)) + "\n"
    )
    gui = schematic_test_window()
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), "demo.ppg", include_recorded_gradients=False)
    compiled = gui.pulseProgramStructure["sampled_gradient_points"][0]
    np.testing.assert_allclose(
        np.unique(compiled[2, :, 1]), [0, *(20 * scale for scale in expected_scales)],
    )
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    curves = plot.listDataItems()
    gradients = [curve for curve in curves if curve.toolTip().startswith("Gz compiled gradient")]
    assert len(gradients) == 1 + len(expected_scales)
    gradient = max(gradients, key=lambda curve: np.ptp(curve.getData()[1]))
    np.testing.assert_allclose(gradient.getData()[1], 1 + .42 * max(expected_scales) * np.array([0, .2, -.1, -.1]))
    adc, = [curve for curve in curves if curve.toolTip().startswith("ADC")]
    assert adc.toolTip() == "ADC · 12 µs"
    np.testing.assert_allclose(adc.getData()[0], gradient.getData()[0][[0, -1]])
    assert any(isinstance(item, pg.TextItem) and item.toPlainText() == "Dummy scans ×0" for item in plot.items())
    plot.close()


def test_full_ppg_keeps_parallel_gradients_on_the_rf_and_adc_timeline(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    program = [
        "10u gc_control", "{", "100u grad_shape{a(),0,0}", "}",
        "20u", "(p0 ph0):f1", "d7 dwgen_job0", "aq_job0", "1m",
    ]
    gui.pulseProgramStructure = {
        "records": [{"source": "demo.ppg", "line": i, "text": code} for i, code in enumerate(program)],
        "parameters": {"p0": 20e-6, "d7": 10e-6, "PVM_AcquisitionTime": .06},
        "ramped_gradient_targets": [None],
        "sampled_gradient_points": {0: np.array([[0, 20, 0], [0, 0, 0], [0, 0, 0]])},
        "adc_gate_durations": {"d7": 50e-6},
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot, delay_scale="proportional")

    curves = plot.listDataItems()
    gradient = next(c for c in curves if c.toolTip().startswith("Gx compiled gradient"))
    rf = next(c for c in curves if c.toolTip().startswith("PPG RF pulse: p0"))
    adc, = [c for c in curves if c.toolTip().startswith("ADC ·")]
    np.testing.assert_allclose(gradient.getData()[0][[0, -1]], [0, 2])
    np.testing.assert_allclose(rf.getData()[0][[0, -1]], [.6, 1])
    np.testing.assert_allclose(adc.getData()[0], [1, 2])
    assert adc.toolTip() == "ADC · 50 µs"
    plot.close()


@pytest.mark.parametrize("command", ["10u dwgen_job0", "10u grad_ramp{0,0,20} dwgen_job0"])
def test_full_ppg_marks_adc_past_the_last_instruction(qapp, command):
    gui = schematic_test_window()
    gui.channels = []
    gui.pulseProgramStructure = evaluate_program(
        program_records("20u\n" + command, Path("test.ppg")),
        {"ACQ_jobs": "( 1 )\n(200, 1, 0, 0, 0, 1000000, 0, 1, <job0>)"},
        "test.ppg", gradient_ramp_us=5,
    )
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot, delay_scale="proportional")

    adc, = [curve for curve in plot.listDataItems() if curve.toolTip() == "ADC · 100 µs"]
    assert not any(isinstance(item, pg.LinearRegionItem) for item in plot.getPlotItem().items)
    start, end = adc.getData()[0]
    assert plot.cursor_time_from_x(start) == pytest.approx(20e-6)
    assert plot.cursor_time_from_x(end) == pytest.approx(120e-6)
    if "grad_ramp" in command:
        assert plot.cursor_event_times == pytest.approx((0, 20e-6, 25e-6, 30e-6, 120e-6))
    else:
        assert plot.cursor_event_times == pytest.approx((0, 20e-6, 30e-6, 120e-6))
    channel, readings, _ = waveform_values_at(plot, (start + end) / 2, .28)
    assert channel == "ADC" and readings == {"ADC": "Acquiring"}
    plot.close()


def test_full_ppg_parallel_receivers_have_separate_cursor_lanes(qapp):
    gui = schematic_test_window()
    gui.channels = []
    gui.ppg_expanded_loops = {}
    gui.ppg_loop_iterations = {}
    text = "ACQ_START1(ph29,ph30) ACQ_START2(ph29,ph31)\n(aq1) (aq2)\nexit\nph30=0\nph31=2\n"
    raw = {"TD": "8", "SW_h": "1000", "DE": "10", "aq2": "0.006"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("demo")), raw, "demo")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    gui.expand_ppg_loops = False
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot, delay_scale="proportional")
    first, second = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("ADC Rx")]
    left, first_end = first.getData()[0]
    second_left, second_end = second.getData()[0]
    assert left == second_left
    assert [plot.cursor_time_from_x(position) for position in (left, first_end, second_end)] == pytest.approx(
        [0.00001, 0.00401, 0.00601],
    )
    for channel, curve in (("ADC Rx1", first), ("ADC Rx2", second)):
        x_values, y_values = curve.getData()
        assert waveform_values_at(plot, x_values.mean(), y_values[0])[:2] == (channel, {channel: "Acquiring"})
    assert "180°" in second.toolTip()
    plot.close()


@pytest.mark.parametrize("expand", [True, False])
def test_full_ppg_parallel_adc_resolves_receiver_delays_per_iteration(qapp, expand):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = expand
    gui.ppg_expanded_loops = {}
    gui.ppg_loop_iterations = {}
    text = ('"late = 12u"\nrepeat, 5u\n(4u adc2 ph2 syrec2) (late adc1 ph1 syrec1)\n'
            '50u\n"late = 20u"\nlo to repeat times 2\n30u\nexit\nph1=0\nph2=2\n')
    raw = {"TD": "4", "DW": "10", "aq2": "0.000030"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("receiver")), raw, "receiver", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    if not expand:
        loop, = [event for event in gui.build_full_ppg_schematic_events() if event["kind"] == "loop"]
        gui.ppg_loop_iterations[loop["selection_key"]] = 1
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        expected = {"ADC Rx1": [(17, 57), (92, 132)], "ADC Rx2": [(9, 39), (76, 106)]} if expand else {
            "ADC Rx1": [(25, 65)], "ADC Rx2": [(9, 39)]}
        for channel, times in expected.items():
            windows = [curve for curve in plot.listDataItems() if curve.toolTip().startswith(channel)]
            assert np.asarray([plot.cursor_time_from_x(curve.cursor_samples[1]) * 1e6 for curve in windows]) == pytest.approx(
                np.asarray(times))
        assert plot.cursor_time_from_x(1e6) == pytest.approx((172 if expand else 105) * 1e-6)
        assert not plot.cursor_time_is_estimated
    finally:
        plot.close()


def test_full_ppg_parallel_adc_keeps_known_gate_when_other_delay_is_unavailable(qapp):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = True
    text = "7u\n(missing adc1 ph1 syrec1) (4u adc2 ph2 syrec2)\n50u\nexit\nph1=0\nph2=2\n"
    raw = {"TD": "4", "DW": "10", "aq2": "0.000030"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("receiver")), raw, "receiver", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        receiver, = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("ADC Rx2")]
        assert plot.cursor_time_from_x(receiver.cursor_samples[1]) * 1e6 == pytest.approx((11, 41))
        assert any(curve.toolTip().startswith("ADC placeholder: ADC Rx1 timing unavailable")
                   for curve in plot.listDataItems())
        assert plot.cursor_time_is_estimated
    finally:
        plot.close()


def test_full_ppg_parallel_adc_preserves_the_delayed_receiver_dwell_quota(qapp):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = True
    text = ("(adc1 ph1 syrec1) (d0 * 2 adc2 ph2 syrec2)\n"
            "0u DWELL_HOLD_F2\n5u START_NEXT_SCAN_F2\n0u DWELL_RELEASE_F2\n10u\n"
            "0u DWELL_HOLD_F2\n30u\n0u DWELL_RELEASE_F2\n100u\neoscnp2\nexit\nph1=0\nph2=2\n")
    raw = {"TD": "4", "DW": "10", "aq2": "0.000030", "D": "(0..0)\n0.000003"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("receiver")), raw, "receiver", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        for channel, times in {"ADC Rx1": [(0, 40)], "ADC Rx2": [(11, 21), (51, 71)]}.items():
            windows = [curve for curve in plot.listDataItems() if curve.toolTip().startswith(channel)]
            assert np.asarray([plot.cursor_time_from_x(curve.cursor_samples[1]) * 1e6 for curve in windows]) == pytest.approx(
                np.asarray(times))
        assert not plot.cursor_time_is_estimated
    finally:
        plot.close()


@pytest.mark.parametrize("expand", [False, True])
def test_full_ppg_places_topspin_go_preparation_before_the_adc_gate(qapp, tmp_path, expand):
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "acqus").write_text(
        "##$TD= 4\n##$DW= 5\n##$DE= 10\n##$DE1= 4.5\n##$DEPA= 3.5\n##$DEADC= 0\n"
    )
    (tmp_path / "pulseprogram").write_text('10u\ngosc\n"de=8u"\n"de1=3u"\ngoscnp\nexit\n')
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = expand
    gui.ppg_expanded_loops = {}
    gui.ppg_loop_iterations = {}
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        for action, expected in {
            "LO switch": [15.5, 46.4],
            "Preamplifier observe": [16.5, 45.9],
            "Receiver gate open": [],
            "Digitizer enable": [20, 49.4],
        }.items():
            markers = [curve for curve in plot.listDataItems()
                       if curve.toolTip().startswith(f"Rx f1 preparation · {action}")]
            times = [plot.cursor_time_from_x(curve.getData()[0][0]) * 1e6 for curve in markers]
            assert times == pytest.approx(expected)
            for time in times:
                assert any(abs(snap * 1e6 - time) < 1e-8 for snap in plot.cursor_event_times)
        gates = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("ADC ·")]
        assert [plot.cursor_time_from_x(curve.cursor_samples[1][0]) * 1e6 for curve in gates] == pytest.approx([20, 49.4])
    finally:
        plot.close()


@pytest.mark.parametrize(("start", "hold", "release"), [
    ("START_NEXT_SCAN", "DWELL_HOLD", "DWELL_RELEASE"),
    ("setrtp1|0", "setrtp1|1", "setrtp1^1"),
    ("setrtp1 | 25 | 0", "setrtp1 | 25 | 1", "setrtp1 ^ 24 ^ 1"),
])
@pytest.mark.parametrize("expand", [True, False])
def test_full_ppg_draws_paused_topspin_adc_until_the_sample_quota_is_met(qapp, tmp_path, start, hold, release, expand):
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "acqus").write_text("##$TD= 6\n##$DW= 10\n##$DE= 0\n##$NS= 1\n")
    (tmp_path / "pulseprogram").write_text(
        f"ACQ_START(ph30,ph31)\n0u {hold}\n0u {start}\n10u\n0u {release}\n20u\n"
        f"0u {hold}\nrepeat, 10u\nlo to repeat times 3\n0u {release}\n10u\n0u {hold}\n5u\n1u {release}\n"
        "100u\neoscnp\nexit\nph30=0\nph31=2\n")
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = expand
    gui.ppg_expanded_loops = {}
    gui.ppg_loop_iterations = {}
    gui.unresolved_condition = None
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        windows = [plot.cursor_time_from_x(curve.cursor_samples[1]) * 1e6 for curve in plot.listDataItems()
                   if getattr(curve, "cursor_channel", None) == "ADC" and curve.toolTip().startswith("ADC ·")]
        expected = [(10, 30), (60, 70), (75, 105)] if expand else [(10, 30)]
        assert np.asarray(windows) == pytest.approx(np.asarray(expected))
        markers = [curve.toolTip() for curve in plot.listDataItems()
                   if curve.toolTip().startswith("Rx job0 phase")]
        assert len(markers) == 1 and "180°" in markers[0]
    finally:
        plot.close()


@pytest.mark.parametrize("expand", [True, False])
def test_full_ppg_receiver_reference_switch_during_a_gated_fid(qapp, tmp_path, expand):
    from utils.simUtilsBrkr import read_pulse_program_structure

    (tmp_path / "acqus").write_text("##$TD= 6\n##$DW= 10\n##$DE= 4\n##$NS= 1\n"
                                   "##$PHCOR= (28..30)\n7 3 2\n##$PH_ref= 15\n")
    (tmp_path / "pulseprogram").write_text(
        "define list<phase> Ref={45 135}\n(1u ph28:r):f1\nACQ_START(ph30,ph31)\n"
        "0u START_NEXT_SCAN\n10u\n0u DWELL_HOLD\n(2u ph29:r):f1\n0u DWELL_RELEASE\n"
        "echo, 10u\n(3u Ref^:r):f1\nlo to echo times 2\n100u\neoscnp\n"
        "(4u ph28:r):f1\nexit\nph28=0\nph29=1\nph30=0\nph31=2\n")
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = expand
    gui.ppg_expanded_loops = {}
    gui.ppg_loop_iterations = {}
    gui.unresolved_condition = None
    gui.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        markers = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Rx f1 reference phase")]
        assert [curve.toolTip().splitlines()[0] for curve in markers] == (
            ["Rx f1 reference phase · 93°", "Rx f1 reference phase · 60°", "Rx f1 reference phase · 150°"]
            if expand else ["Rx f1 reference phase · 93°", "Rx f1 reference phase · 60°"])
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) * 1e6 for curve in markers] == pytest.approx(
            [17, 30, 43] if expand else [17, 30])
        tx = [curve.toolTip().splitlines()[0] for curve in plot.listDataItems()
              if curve.toolTip().startswith("Tx f1 phase")]
        assert tx == ["Tx f1 phase · 7°"] * 2
        windows = [plot.cursor_time_from_x(curve.cursor_samples[1]) * 1e6 for curve in plot.listDataItems()
                   if getattr(curve, "cursor_channel", None) == "ADC" and curve.toolTip().startswith("ADC ·")]
        expected = [(5, 15), (17, 30), (30, 43), (43, 67)] if expand else [(5, 15), (17, 30)]
        assert np.asarray(windows) == pytest.approx(np.asarray(expected))
        if expand:
            phases = [curve.toolTip().splitlines()[0] for curve in plot.listDataItems()
                      if curve.toolTip().startswith("Rx job0 phase")]
            assert phases == ["Rx job0 phase · 182°", "Rx job0 phase · 273°",
                              "Rx job0 phase · 240°", "Rx job0 phase · 330°"]
        else:
            loop, = [event for event in gui.build_full_ppg_schematic_events() if event["kind"] == "loop"]
            gui.ppg_loop_iterations[loop["selection_key"]] = 1
            gui.render_full_ppg_schematic(plot, delay_scale="proportional")
            assert [curve.toolTip().splitlines()[0] for curve in plot.listDataItems()
                    if curve.toolTip().startswith("Rx f1 reference phase")] == [
                        "Rx f1 reference phase · 93°", "Rx f1 reference phase · 150°"]
    finally:
        plot.close()


@pytest.mark.parametrize(("parallel_rf", "alignment"), [(False, None), (True, None), (True, "center")])
def test_full_ppg_parallel_reference_changes_split_only_the_target_receiver(qapp, parallel_rf, alignment):
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = True
    settings = "(5u ph28:r):f1 (2u ph29:r):f2"
    if parallel_rf:
        settings += " (p1 ph30):f3"
    if alignment:
        settings = f"({alignment} {settings})"
    text = ("ACQ_START1(ph30,ph31) ACQ_START2(ph30,ph31)\n10u\n"
            f"{settings}\n20u\nexit\nph28=2\nph29=1\nph30=0\nph31=0\n")
    raw = {"TD": "3", "DW": "10", "DE": "4", "aq2": "0.000018", "P": "(1..1)\n6"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("receiver")), raw, "receiver", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        rx1_switch = 19.5 if alignment else 19
        rx2_switch = 18 if alignment else 16
        for channel, expected, phase in (("ADC Rx1", [[4, rx1_switch], [rx1_switch, 34]], "180°"),
                                         ("ADC Rx2", [[4, rx2_switch], [rx2_switch, 22]], "90°")):
            windows = [curve for curve in plot.listDataItems() if curve.toolTip().startswith(channel)]
            assert np.asarray([plot.cursor_time_from_x(curve.cursor_samples[1]) * 1e6 for curve in windows]) == pytest.approx(
                np.asarray(expected))
            assert phase in windows[1].toolTip()
        assert plot.cursor_time_from_x(1e6) == pytest.approx((40 if parallel_rf else 39) * 1e-6)
        pulses = [pulse for event in gui.build_full_ppg_schematic_events() if event["kind"] == "rf"
                  for pulse in event.get("rf_pulses", (event,))]
        assert [(pulse["rf_channel"], pulse["duration"]) for pulse in pulses] == ([(3, 6e-6)] if parallel_rf else [])
    finally:
        plot.close()


def test_gradmap_style_adc_macro_draws_the_receiver_window_on_the_gradient(qapp):
    gui = schematic_test_window()
    gui.channels = []
    text = (
        "20u\nADC_INIT_(job0, ph1, TxPhaseList)\n"
        "150u ADC_START_(job0) grad_shape{0,0,Shape()}\n"
        "10u ADC_END_(job0)\n"
    )
    gui.pulseProgramStructure = evaluate_program(
        program_records(text, Path("gradMap.ppg")),
        {"ACQ_jobs": "( 1 )\n(200, 1, 0, 0, 0, 1000000, 0, 1, <job0>)"},
        "gradMap.ppg",
    )
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        receiver, = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("ADC ·")]
        assert receiver.toolTip() == "ADC · 100 µs"
        assert plot.cursor_time_from_x(receiver.getData()[0]) == pytest.approx((20e-6, 120e-6))
        assert plot.cursor_time_from_x(1e6) == pytest.approx(180e-6)
        assert not any(curve.toolTip().startswith("ADC placeholder") for curve in plot.listDataItems())
    finally:
        plot.close()


@pytest.mark.parametrize("instruction", ["AQ_(job0)", "AQ_(job0) ADC_START_(job0)", "aq_job0 dwgen_job0"])
def test_blocking_acquisition_uses_receiver_job_time(qapp, instruction):
    gui = schematic_test_window()
    gui.channels = []
    text = f"20u\nADC_INIT_(job0, ph1, ph0)\n{instruction}\n50u\n"
    gui.pulseProgramStructure = evaluate_program(
        program_records(text, Path("dtiRARE.ppg")),
        {"ACQ_jobs": "( 1 )\n(200, 1, 0, 0, 0, 1000000, 0, 1, <job0>)", "PVM_AcquisitionTime": ".04"},
        "dtiRARE.ppg",
    )
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        receiver, = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("ADC ·")]
        assert plot.cursor_time_from_x(receiver.getData()[0]) == pytest.approx((20e-6, 120e-6))
        trailing, = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("PPG delay: 50u")]
        assert plot.cursor_time_from_x(trailing.getData()[0][[0, -1]]) == pytest.approx((120e-6, 170e-6))
    finally:
        plot.close()


@pytest.mark.parametrize("timing_available", [True, False])
@pytest.mark.parametrize(("receiver_instructions", "setup_time"), [
    ("ADC_INIT_(job0, ph0, ph1)\nAQ_(job0) ADC_START_(job0)\n10u ADC_END_(job0)", 0.),
    ("(rde1 de1 adc_ job0 ph0 syrec_ job0) (1u 1u ph1:r):f_ job0\n"
     "aq_ job0 dwgen_ job0\n10u eoscnpzbwrif_ job0", 2e-6),
])
@pytest.mark.parametrize("de_us", [None, 12.5])
def test_expanded_echoes_show_adc_and_receiver_phase_without_job_table(
    qapp, timing_available, receiver_instructions, setup_time, de_us,
):
    gui = GUIapp()
    gui.expand_ppg_loops = False
    text = ("echo, (p0 ph1):f1\n" + receiver_instructions + "\n"
            "lo to echo times 2\nipp0\nph0 = 0 2\nph1 = 1\n")
    raw = {"P": "( 1 )\n20"}
    if de_us is not None:
        raw["DE"] = str(de_us)
        setup_time = de_us * 1e-6
    if timing_available:
        raw["PVM_AcquisitionTime"] = ".1"
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("echo.ppg")), raw, "echo.ppg")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    loop = next(event for event in gui.build_full_ppg_schematic_events() if event["kind"] == "loop")
    gui.ppg_expanded_loops = {loop["selection_key"]: None}
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        curves = plot.listDataItems()
        prefix = "ADC · 100 µs" if timing_available else "ADC placeholder: ADC timing unavailable"
        receiver = [curve for curve in curves if curve.toolTip().startswith(prefix)]
        phases = [curve for curve in curves if curve.toolTip().startswith("Rx job0 phase · 0°")]
        assert len(receiver) == len(phases) == 2
        starts = [20e-6 + setup_time, (150e-6 if timing_available else 50e-6) + 2 * setup_time]
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) for curve in receiver] == pytest.approx(starts)
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) for curve in phases] == pytest.approx(starts)
        assert not any(curve.toolTip().startswith("Phase ph0 ·") for curve in curves)
    finally:
        plot.close()
        gui.close()


def test_full_ppg_resolves_receiver_gate_and_wait_for_different_jobs(qapp):
    gui = schematic_test_window()
    gui.channels = []
    text = ("20u\nAQ_(navigator) ADC_START_(job0)\n50u\n"
            "AQ_(navigator) ADC_START_(navigator)\n10u ADC_END_(navigator)\n")
    gui.pulseProgramStructure = evaluate_program(
        program_records(text, Path("jobs.ppg")),
        {"ACQ_jobs": "( 2 )\n(200, 1, 0, 0, 0, 1000000, 0, 1, <job0>)\n"
                     "(300, 1, 0, 0, 0, 1000000, 0, 1, <Navigator>)"},
        "jobs.ppg",
    )
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        gates = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("ADC ·")]
        assert np.asarray([plot.cursor_time_from_x(curve.getData()[0]) for curve in gates]) == pytest.approx(
            np.asarray([[20e-6, 120e-6], [220e-6, 370e-6]]))
        assert plot.cursor_time_from_x(1e6) == pytest.approx(380e-6)
    finally:
        plot.close()


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("macro", [True, False])
def test_full_ppg_preserves_paravision_realtime_update_timing(qapp, expand, macro):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = expand
    gui.ppg_loop_iterations = {}
    gui.ppg_expanded_loops = {}
    update = ("first, UPDATE_DYN_PARS_30u\n" if macro else
              "first, 29.8u switch_realtime_tables\n0.1u update_interactive_parameters\n0.1u blockrequest\n")
    text = "10u\n" + update + "lo to first times 2\nblock_request\n20u\nexit\n"
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("update")), {}, "update")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        markers = [curve for curve in plot.listDataItems()
                   if curve.toolTip().startswith(("Real-time tables", "Interactive parameters", "Receiver transaction"))]
        cycle = ["Real-time tables · Switch", "Interactive parameters · Update", "Receiver transaction · Request"]
        repeats = 2 if expand else 1
        assert [curve.toolTip().splitlines()[0] for curve in markers] == cycle * repeats + [cycle[-1]]
        expected = [10., 39.8, 39.9, 40., 69.8, 69.9, 70.] if expand else [10., 39.8, 39.9, 40.]
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) * 1e6 for curve in markers] == pytest.approx(expected)
        assert plot.cursor_time_from_x(float("inf")) * 1e6 == pytest.approx(90 if expand else 60)
    finally:
        plot.close()


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("enabled", [True, False])
def test_full_ppg_reports_scan_tags_in_the_selected_iteration(qapp, expand, enabled):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = expand
    gui.ppg_loop_iterations = {}
    gui.ppg_expanded_loops = {}
    text = '''\
"info0 = 0"
"info1 = -1"
first, 5u
"info0 = info0 + 1"
ADC_END_INFOTAG_(Navigator, 130u)
lo to first times 3
"info3 = info0 + 7"
ADC_END_INFOTAG(job0, 130u)
exit
'''
    raw = {"ACQ_ScanTagsEnabled": "Yes" if enabled else "No"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("scan-tags")), raw, "scan-tags")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        markers = [curve.toolTip().splitlines() for curve in plot.listDataItems()
                   if curve.toolTip().startswith("Scan tags")]
        if enabled:
            expected_values = (1, 2, 3) if expand else (1,)
            assert [marker[0] for marker in markers] == ["Scan tags · Navigator"] * len(expected_values) + [
                "Scan tags · job0"]
            assert [marker[1] for marker in markers] == [f"info0 · {value}" for value in (*expected_values, 3)]
            assert all(marker[2:4] == ["info1 · External register", "info2 · Unresolved"] for marker in markers)
            assert markers[-1][4] == "info3 · 10"
        else:
            assert not markers
        assert plot.cursor_time_from_x(float("inf")) * 1e6 == pytest.approx(535 if expand else 265)
        if enabled and not expand:
            loop = next(event for event in gui.build_full_ppg_schematic_events() if event["kind"] == "loop")
            gui.ppg_loop_iterations[loop["selection_key"]] = 2
            tags = [event["scan_tags"] for event in gui.build_full_ppg_schematic_events() if "scan_tags" in event]
            assert tags == [("Navigator", (3, -1, None, None)), ("job0", (3, -1, None, 10))]
    finally:
        plot.close()


@pytest.mark.parametrize("expand", [True, False])
def test_full_ppg_resolves_paravision_receiver_record_fields(qapp, expand):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = expand
    gui.ppg_loop_iterations = {}
    gui.ppg_expanded_loops = {}
    text = '''\
define delay minwait = {$ACQ_RxFilterInfo[0].minTime}
"minwait = minwait / 1e6"
minwait ADC_END_(job0)
define delay samples = {$ACQ_jobs[0].scanSize}
define delay width = {$ACQ_jobs[0].swh}
define delay scanTime
"scanTime = samples / (2 * width)"
scanTime
"l0 = 1"
if "ACQ_jobs[l0].chanNum == 2" goto navigator
1m
navigator, 0u
define delay nextwait
"nextwait = ACQ_RxFilterInfo[l0].waitTime / 1e6"
nextwait ADC_END_(Navigator)
exit
'''
    raw = {"ACQ_jobs": "( 2 )\n(200, 1, 0, 0, 22, 1000000, 0, 1, <job0>)\n"
                       "(300, 1, 0, 0, 45.2, 1000000, 0, 2, <Navigator>)",
           "ACQ_RxFilterInfo": "( 2 )\n(76.08, 0, 8, 19.87, 31) (0, 15,\n27, 19.87, 31)"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("receiver-timing")), raw, "receiver-timing")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        assert plot.cursor_time_from_x(float("inf")) * 1e6 == pytest.approx(135)
        assert not plot.cursor_time_is_estimated
    finally:
        plot.close()


@pytest.mark.parametrize(("to_navigator", "to_main"), [
    ("SWITCH_(navigator)", "SWITCH_(job0)"),
    ("switch_ Navigator", "switch_job0"),
])
def test_full_ppg_marks_receiver_job_switches_at_the_start_of_the_delay(qapp, to_navigator, to_main):
    gui = schematic_test_window()
    gui.channels = []
    text = (f"20u\n5u {to_navigator}\n7u switch_realtime_tables\n"
            f"AQ_(Navigator) ADC_START_(Navigator)\n{to_main}\n"
            "AQ_(job0) ADC_START_(job0)\nexit\n")
    raw = {"ACQ_jobs": "( 2 )\n(200, 1, 0, 0, 22, 1000000, 0, 1, <job0>)\n"
                       "(300, 1, 0, 0, 45.2, 1000000, 0, 1, <Navigator>)"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("Navigator.mod")), raw, "Navigator.mod")
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        markers = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Receiver job ·")]
        assert [curve.toolTip().splitlines()[0] for curve in markers] == [
            "Receiver job · Navigator", "Receiver job · job0"]
        assert "Receiver gain · 45.2" in markers[0].toolTip()
        assert "Receiver gain · 22" in markers[1].toolTip()
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) for curve in markers] == pytest.approx(
            [20e-6, 182e-6])
        assert any(abs(time - 20e-6) < 1e-12 for time in plot.cursor_event_times)
        gates = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("ADC ·")]
        assert [curve.toolTip() for curve in gates] == ["ADC · 150 µs · Navigator", "ADC · 100 µs · job0"]
        assert plot.cursor_time_from_x(1e6) == pytest.approx(282e-6)
    finally:
        plot.close()


@pytest.mark.parametrize(("setup", "execute_loops"), [
    ("ADC_INIT_(Navigator,ph0,ph1)", True),
    ("(rde1 de1 adc_Navigator ph0 syrec_Navigator) (1u 1u ph1:r):f_Navigator", True),
    ("(rde1 de1 adc_Navigator ph0 syrec_Navigator) (1u 1u ph1:r):f_Navigator", False),
])
def test_full_ppg_displays_separate_paravision_receiver_reference_phase(qapp, setup, execute_loops):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = True
    text = f"start, {setup}\nAQ_(Navigator) ADC_START_(Navigator)\n1u ipp1\n"
    if execute_loops:
        text += "lo to start times 2\n"
    text += "exit\nph0 = 0\nph1 = 1 3\n"
    raw = {"ACQ_jobs": "( 1 )\n(300, 1, 0, 0, 45.2, 1000000, 0, 1, <Navigator>)", "DE": "4.75"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("Navigator.ppg")), raw, "Navigator.ppg")
    gui.pulseProgramStructure["execute_counted_loops"] = execute_loops
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        gates = [curve.toolTip().splitlines() for curve in plot.listDataItems()
                 if curve.toolTip().startswith("ADC ·")]
        reference_angles = (90, 270) if execute_loops else (90,)
        assert gates == [["ADC · 150 µs", f"Synthesizer reference phase · {angle}° (ph1)"] for angle in reference_angles]
        phases = [curve.toolTip().splitlines()[0] for curve in plot.listDataItems()
                  if curve.toolTip().startswith("Rx Navigator phase")]
        assert phases == ["Rx Navigator phase · 0°"] * len(reference_angles)
        assert plot.cursor_time_from_x(float("inf")) * 1e6 == pytest.approx(155.75 * len(reference_angles))
    finally:
        plot.close()


@pytest.mark.parametrize(("before_end", "after_end", "next_job", "expected"), [
    ("80u", "10u", "Navigator", ["ADC_END before sampling completes", "Receiver wait too short"]),
    ("100u", "27u", "Navigator", []),
    ("100u", "10u", "OtherChannel", []),
    ("100u", "UnknownDelay", "Navigator", []),
])
@pytest.mark.parametrize("precompiled", [False, True])
def test_full_ppg_checks_known_paravision_receiver_timing(qapp, before_end, after_end, next_job, expected, precompiled):
    gui = schematic_test_window()
    gui.channels = []
    start = "dwgen_job0" if precompiled else "ADC_START_(job0)"
    end = "eoscnpzbwrif_job0" if precompiled else "ADC_END_(job0)"
    switch = f"switch_{next_job}" if precompiled else f"SWITCH_({next_job})"
    text = f"define delay UnknownDelay\n{start}\n{before_end}\n{after_end} {end}\n2u {switch}\n50u\nexit\n"
    raw = {"ACQ_jobs": "( 3 )\n(200, 1, 0, 0, 22, 1000000, 0, 1, <job0>)\n"
                       "(300, 1, 0, 0, 45, 1000000, 0, 1, <Navigator>)\n"
                       "(300, 1, 0, 0, 45, 1000000, 0, 2, <OtherChannel>)",
           "ACQ_RxFilterInfo": "( 3 )\n(0, 10, 27, 19, 31) (0, 0, 0, 19, 31) (0, 0, 0, 19, 31)"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("Acquisition.ppg")), raw, "Acquisition.ppg")
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        warnings = [curve.toolTip().splitlines() for curve in plot.listDataItems()
                    if curve.toolTip().startswith("Receiver timing · ")]
        assert [summary.removeprefix("Receiver timing · ") for summary, *_ in warnings] == expected
        if expected:
            assert "20 µs" in warnings[0][1]
            assert "10 µs" in warnings[1][1] and "27 µs" in warnings[1][1]
        if after_end.endswith("u"):
            total = int(before_end[:-1]) + int(after_end[:-1]) + 52
            assert plot.cursor_time_from_x(float("inf")) * 1e6 == pytest.approx(total)
    finally:
        plot.close()


def test_full_ppg_uses_acquisition_job_titles_and_ignores_unused_rows(qapp):
    gui = schematic_test_window()
    gui.channels = []
    text = ("5u SWITCH_(Navigator)\nAQ_(Navigator) ADC_START_(Navigator)\n"
            "5u SWITCH_(job0)\nAQ_(job0) ADC_START_(job0)\nexit\n")
    raw = {"ACQ_jobs_size": "3",
           "ACQ_jobs": "( 4 )\n(300, 1, 0, 0, 45.2, 1000000, 0, 1, <Navigator>)\n"
                       "(400, 1, 0, 0, 20, 1000000, 0, 0, <Disabled>)\n"
                       "(200, 1, 0, 0, 22, 1000000, 0, 2, <job0>)\n"
                       "(700, 1, 0, 0, 85, 1000000, 0, 2, <Navigator>)",
           "ACQ_RxFilterInfo": "( 4 )\n(0, 10, 8, 19, 31) (0, 0, 0, 0, 0) (0, 10, 12, 19, 31) (0, 10, 40, 19, 31)"}
    structure = evaluate_program(program_records(text, Path("Acquisition.ppg")), raw, "Acquisition.ppg")
    gui.pulseProgramStructure = structure
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        gates = [curve.toolTip() for curve in plot.listDataItems() if curve.toolTip().startswith("ADC ·")]
        assert gates == ["ADC · 150 µs · Navigator", "ADC · 100 µs · job0"]
        jobs = structure["receiver_jobs"]
        assert jobs["navigator"].index == 0
        assert jobs["job0"].index == 2
        assert "disabled" not in jobs and "job1" not in jobs and "job3" not in jobs
        assert structure["parameters"]["ACQ_RxFilterInfo.waitTime"] == [8, 0, 12]
        assert plot.cursor_time_from_x(float("inf")) * 1e6 == pytest.approx(260)
    finally:
        plot.close()


@pytest.mark.parametrize("expand", [True, False])
def test_full_ppg_uses_topspin_receiver_gain_list_positions(qapp, expand):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = expand
    gui.ppg_loop_iterations = {}
    gui.ppg_expanded_loops = {}
    text = """\
define list<receiverGain> rgList = {1 2
4 8 45.2}
"l1 = rgList.len"
3, 10u rgList:f1
rgList.inc
lo to 3 times l1
5u rgList[2]:f2
rgList:f2
"l2 = 2"
iu2
"rgList.idx = l2"
5u rgList:f2
rgList.dec
5u rgList:f2
rgList.res
5u rgList:f2
exit
"""
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("gain-list")), {}, "gain-list", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        markers = [curve.toolTip().splitlines()[0] for curve in plot.listDataItems()
                   if curve.toolTip().startswith("Receiver gain")]
        first_receiver = [1, 2, 4, 8, 45.2] if expand else [1]
        assert markers == ([f"Receiver gain f1 · {value:g}" for value in first_receiver]
                           + [f"Receiver gain f2 · {value:g}" for value in (4, 1, 8, 4, 1)])
        assert plot.cursor_time_from_x(float("inf")) * 1e6 == pytest.approx(70 if expand else 30)
    finally:
        plot.close()


@pytest.mark.parametrize("expand", [True, False])
def test_full_ppg_reports_executed_program_messages_without_writing_files(qapp, tmp_path, expand):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = expand
    gui.ppg_loop_iterations = {}
    gui.ppg_expanded_loops = {}
    log = tmp_path / "console.txt"
    text = f'''\
"l0 = 1"
10u
if "l0 == 1" goto diagnostic
print "error: skipped branch"
goto done
diagnostic, print "Warning: goto ADC_START_(unused); check delay"
5u print "file: {log} copied message"
done, 30u
print "error: finish"
exit
'''
    gui.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "diagnostics"), {},
                                                "diagnostics", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        markers = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Program message")]
        assert [curve.toolTip().splitlines()[0] for curve in markers] == [
            "Program message · Warning", "Program message · File output", "Program message · Error",
        ]
        assert "goto ADC_START_(unused); check delay" in markers[0].toolTip()
        assert "diagnostics:6" in markers[0].toolTip()
        assert str(log) in markers[1].toolTip()
        assert "copied message" in markers[1].toolTip()
        assert "finish" in markers[2].toolTip()
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) * 1e6 for curve in markers] == pytest.approx([10, 10, 45])
        assert not log.exists()
    finally:
        plot.close()


@pytest.mark.parametrize(("ttl_low", "ttl_high"), [("TTL1_LOW", "TTL1_HIGH"), ("setrtp0|6", "setrtp0^6")])
def test_full_ppg_annotates_external_trigger_wait_and_ttl_transitions(qapp, ttl_low, ttl_high):
    gui = schematic_test_window()
    gui.channels = []
    program = (f"15u\n20u trigpe1\n10u {ttl_low}\n{ttl_high}\n"
               "5u GRAD_SYNC\n25u trignl2\nexit\n")
    gui.pulseProgramStructure = evaluate_program(program_records(program, Path("trigger.ppg")), {}, "trigger.ppg")
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        markers = [curve for curve in plot.listDataItems()
                   if curve.toolTip().startswith(("Trigger input", "TTL output", "Gradient clock"))]
        assert [curve.toolTip().splitlines()[0] for curve in markers] == [
            "Trigger input 1 · Rising edge", "TTL output 1 · Low", "TTL output 1 · High",
            "Gradient clock · Rising edge", "Trigger input 2 · Low level",
        ]
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) for curve in markers] == pytest.approx(
            [15e-6, 35e-6, 45e-6, 45e-6, 50e-6])
        assert plot.cursor_time_from_x(1e6) == pytest.approx(75e-6)
        assert plot.cursor_time_is_estimated
    finally:
        plot.close()


def test_full_ppg_annotates_all_bits_in_realtime_output_commands(qapp):
    gui = schematic_test_window()
    gui.channels = []
    program = ("10u\n20u setrtp0 | 0 | 6 | 7 setrtp2 | 25 | 26\n"
               "15u REC_BLK_F2 TTL2_HIGH\n5u setrtp0 ^ 0 ^ 6\nexit\n")
    gui.pulseProgramStructure = evaluate_program(program_records(program, Path("trigger")), {}, "trigger")
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        markers = [curve for curve in plot.listDataItems()
                   if curve.toolTip().startswith(("Lock hold", "TTL output", "Receiver f2"))]
        assert [curve.toolTip().splitlines()[0] for curve in markers] == [
            "Lock hold · On", "TTL output 1 · Low", "TTL output 2 · Low", "Receiver f2 · Unblanked",
            "Receiver f2 · Blanked", "TTL output 2 · High", "Lock hold · Off", "TTL output 1 · High",
        ]
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) for curve in markers] == pytest.approx(
            [10e-6] * 4 + [30e-6] * 2 + [45e-6] * 2)
        assert plot.cursor_time_from_x(1e6) == pytest.approx(50e-6)
    finally:
        plot.close()


def test_full_ppg_annotates_numbered_nco_resets_with_channel_and_source(qapp):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = True
    text = ("10u\nrepeat, 5u reset:f1:f2 reset4:f3\nlo to repeat times 2\n"
            "7u reset10:f3 reset12:f4\nexit\n")
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("receiver")), {}, "receiver", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        markers = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("NCO f")]
        assert [curve.toolTip().splitlines()[0] for curve in markers] == [
            "NCO f1 · reset", "NCO f2 · reset", "NCO f3 · reset4",
        ] * 2 + ["NCO f3 · reset10", "NCO f4 · reset12"]
        assert "Copy NCO2 phase to NCO3" in markers[2].toolTip()
        assert "Source: receiver:2" in markers[2].toolTip()
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) * 1e6 for curve in markers] == pytest.approx(
            [10] * 3 + [15] * 3 + [20] * 2)
        assert plot.cursor_time_from_x(1e6) == pytest.approx(27e-6)
    finally:
        plot.close()


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("scale", ["proportional", "uniform"])
def test_full_ppg_independent_channels_wait_for_the_longest_branch(qapp, monkeypatch, expand, scale):
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = expand
    gui.ppg_loop_iterations = {}
    gui.ppg_expanded_loops = {}
    text = ("10u\nexec_on_chan:t1:f1\nrepeat, (p1 ph1):f1\n5u\nlo to repeat times 2\nexec_wait\n"
            "exec_on_chan:f2\n(p2 ph2):f2\nexec_wait\n"
            "exec_on_other\n20u\nexec_wait\n15u\nexit\nph1=0\nph2=1\n")
    raw = {"P": "(1..2)\n6 14"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("parallel")), raw, "parallel", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    starts = {1: [], 2: []}
    render_rf = GUIapp.render_ppg_rf_pulse

    def record_rf(view, plot, event, left, right, *args, **kwargs):
        starts[event["rf_channel"]].append(plot.cursor_time_from_x(left) * 1e6)
        return render_rf(view, plot, event, left, right, *args, **kwargs)

    monkeypatch.setattr(GUIapp, "render_ppg_rf_pulse", record_rf)
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale=scale)
        assert starts[1] == pytest.approx([10, 21] if expand else [10])
        assert starts[2] == pytest.approx([10])
        marker, = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Channel synchronization")]
        assert plot.cursor_time_from_x(marker.getData()[0][0]) == pytest.approx((32 if expand else 30) * 1e-6)
        assert plot.cursor_time_from_x(1e6) == pytest.approx((47 if expand else 45) * 1e-6)
        assert plot.cursor_time_is_estimated
    finally:
        plot.close()


def test_full_ppg_independent_channels_restart_together_inside_an_outer_loop(qapp):
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.expand_ppg_loops = True
    text = ("repeat, 3u\nexec_on_chan:t1:f1\n(4u adc1 ph1 syrec1)\n12u\nexec_wait\n"
            "exec_on_chan:f2\n(p2 ph1):f2\nexec_wait\n7u\nlo to repeat times 2\nexit\nph1=0\n")
    raw = {"P": "(2..2)\n20", "TD": "2", "DW": "5"}
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("parallel")), raw, "parallel", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        gates = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("ADC ·")]
        assert np.asarray([plot.cursor_time_from_x(curve.cursor_samples[1]) * 1e6 for curve in gates]) == pytest.approx(
            np.asarray([(7, 17), (37, 47)]))
        joins = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Channel synchronization")]
        assert [plot.cursor_time_from_x(curve.getData()[0][0]) * 1e6 for curve in joins] == pytest.approx([23, 53])
        assert plot.cursor_time_from_x(1e6) == pytest.approx(60e-6)
    finally:
        plot.close()


@pytest.mark.parametrize(("body", "rate", "count", "elapsed"), [
    ("10u\n5u spincnt_measure\n1u spincnt_wait\n20u", "10000", "2", 236),
    ("10u\n5u spincnt_measure\n1u spincnt_wait\n20u", "10000", "0", 36),
    ("4u spincnt_start\n35u\n1u trigpe1\n1u trigpe2\n50u", "20000", "2", 151),
    ("10u\n1u spincnt_wait\n20u", "0", "2", 31),
])
def test_full_ppg_rotor_sync_shows_the_known_portion_of_the_wait(qapp, body, rate, count, elapsed):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = True
    text = f"spincnt_use2\n{body}\nexit\n"
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("rotor")),
                                                 {"MASR": rate, "SPINCNT": count}, "rotor", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        assert plot.cursor_time_from_x(float("inf")) * 1e6 == pytest.approx(elapsed)
        assert plot.cursor_time_is_estimated
        markers = [curve.toolTip() for curve in plot.listDataItems() if curve.toolTip().startswith("Rotor input 2")]
        assert markers
        if rate == "0":
            assert "Spin rate unavailable" in markers[-1]
    finally:
        plot.close()


@pytest.mark.parametrize("command", ["suspend", "autosuspend", "calcsuspend", "calcautosuspend", "stop_calc", "resume_calc"])
@pytest.mark.parametrize("expand", [True, False])
def test_full_ppg_execution_suspension_preserves_programmed_time(qapp, command, expand):
    gui = schematic_test_window()
    gui.channels = []
    gui.expand_ppg_loops = expand
    gui.ppg_expanded_loops = {}
    gui.ppg_loop_iterations = {}
    gui.unresolved_condition = None
    text = f"10u\nmarker, {command}\n5u {command}\n20u\nexit\n"
    gui.pulseProgramStructure = evaluate_program(program_records(text, Path("pause")), {}, "pause", topspin=True)
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        markers = [curve.toolTip() for curve in plot.listDataItems()
                   if curve.toolTip().startswith("Execution control")]
        assert len(markers) == 2
        assert all(command in tooltip for tooltip in markers)
        if command in {"suspend", "calcsuspend"}:
            assert all("suspend request" in tooltip for tooltip in markers)
        assert plot.cursor_time_from_x(float("inf")) * 1e6 == pytest.approx(35)
        assert plot.cursor_time_is_estimated == ("suspend" in command)
    finally:
        plot.close()


@pytest.mark.parametrize("conditional", ["if trignl1 goto acquire", "if (trignl1) goto acquire"])
@pytest.mark.parametrize("expand", [True, False])
def test_full_ppg_reports_runtime_trigger_branch_in_schematic(qapp, conditional, expand):
    gui = GUIapp()
    gui.expand_ppg_loops = expand
    program = f"10u\n{conditional}\n20u\nacquire, 30u\nexit\n"
    gui.pulseProgramStructure = evaluate_program(program_records(program, Path("IgFLASHTrig.ppg")), {}, "IgFLASHTrig.ppg")
    gui.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        assert gui.execution_status.startswith("Schematic preview. Runtime trigger trignl1")
        branch, = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Trigger input 1 · Low level")]
        assert "Branch to acquire" in branch.toolTip()
        assert plot.cursor_time_from_x(branch.getData()[0][0]) == pytest.approx(10e-6)
        assert plot.cursor_time_is_estimated
    finally:
        plot.close()
        gui.close()


@pytest.mark.parametrize("command", ["shim_ramp<dsramp>", "grad_ramp<shims,dsramp>"])
@pytest.mark.parametrize("compiled_timings", [True, False])
def test_full_ppg_saved_dynamic_shim_recovers_vectors_and_prefers_compiled_timings(qapp, tmp_path, command, compiled_timings):
    from utils.simUtilsBrkr import read_pulse_program_structure

    simulation = tmp_path / "mrScanSim"
    simulation.mkdir()
    (tmp_path / "acqp").touch()
    (tmp_path / "method").write_text(
        "##$ShimRise=0.1\n##$ShimDelay=0.3\n##$PVM_DynamicShimEnable=Yes\n"
        "##$DynamicShims=( 2, 4 )\n0 0.1 -0.5 0.6 1 -0.8 -0.2 0.3\n")
    (simulation / "_FCube1.output").write_text(
        "delays [sec]: 256 items\n====\n0.00021 0.00031\npulses [usec]: 256 items\n====\n"
        "dsramp: 2 0\ndshimdur: 2 1\n" if compiled_timings else "")
    (simulation / "_GCube.output").write_text(
        "n_gpoints = 1, n_slices = 1\ndigsgradchanmap = 0, 1, 2, 3\n"
        "Gcon: Gradient Points\n----\n"
        "Shaped 0, 0 2: 0 0 0 0 0\nShaped 0, 0 2: 0.2 0 0 0 0\nShaped 0, 0 2: 0 0 0 0 0\n")
    (simulation / "pulseprogram.precomp").write_text(
        'if (PVM_DynamicShimEnable == Yes)\n{\n'
        'define delay dsramp = {$ShimRise}\n"dsramp = dsramp * 2e-3"\n'
        'define delay dshimdur = {$ShimDelay}\n"dshimdur = dshimdur * 1e-3"\n'
        'define list<shim_vector> dynamicShim = {$DynamicShims}\n'
        f'dshimdur {command} {{dynamicShim[]}}\n'
        f'0u dynamicShim.inc\ndshimdur {command} {{dynamicShim[]}}\n'
        '}\n50u grad_shape{0,unavailable(),0}\nexit\n')
    viewer = schematic_test_window()
    viewer.channels = []
    viewer.pulseProgramStructure = read_pulse_program_structure(str(simulation), "EPI.ppg")
    events = viewer.build_full_ppg_schematic_events()
    first, second = [event for event in events if "shim_vector" in event]
    assert first["shim_vector"] == [0, .1, -.5, .6]
    assert second["shim_vector"] == [1, -.8, -.2, .3]
    assert [first["shim_ramp_duration"], second["shim_ramp_duration"]] == pytest.approx(
        [210e-6 if compiled_timings else 200e-6] * 2)
    assert [first["duration"], second["duration"]] == pytest.approx(
        [310e-6 if compiled_timings else 300e-6] * 2)
    gradient, = [event for event in events if event["kind"] == "gradient"]
    assert gradient["compiled_gradient_samples"].tolist() == [[0, 0], [20, 20], [0, 0]]


def test_full_ppg_shim_ramp_preserves_the_held_imaging_gradient(qapp):
    gui = schematic_test_window()
    gui.channels = []
    program = ("define list<shim_vector> shimset = {$ShimSet}\n"
               "10u grad_ramp<magnet_coord,0u>{20, 0, 0}\n"
               "100u grad_ramp<shims,80u>{shimset[]}\n50u\nexit\n")
    raw = {"ShimSet": "( 1, 4 )\n0 0.1 -0.5 0.6"}
    gui.pulseProgramStructure = evaluate_program(program_records(program, Path("AdjTuneupShim.ppg")),
                                                 raw, "AdjTuneupShim.ppg")
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        marker, = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("Shim ramp ·")]
        assert plot.cursor_time_from_x(marker.getData()[0][0]) == pytest.approx(10e-6)
        assert "Coil targets · 0, 0.1, -0.5, 0.6" in marker.toolTip()
        assert "Configured ramp time · 80 µs" in marker.toolTip()
        for time in (50e-6, 125e-6):
            x = plot.cursor_x_from_time(time)
            assert waveform_values_at(plot, x, plot.cursor_lanes["Gx"] + .1)[1] == {"Gx": "20%"}
        assert plot.cursor_time_from_x(1e6) == pytest.approx(160e-6)
    finally:
        plot.close()


def test_full_ppg_b0_shape_holds_through_gradient_only_commands_and_turns_off(qapp):
    gui = schematic_test_window()
    gui.channels = []
    program = ("define list<grad_shape> shape = {0.5, 1}\n"
               "10u grad_shape<xyzb0,100u>{0,0,0,20*shape()}\n"
               "120u grad_ramp<magnet_coord,0u>{20,0,0}\n"
               "30u grad_off<xyzb0,20u>\n50u\nexit\n")
    gui.pulseProgramStructure = evaluate_program(program_records(program, Path("Trajectory.mod")), {}, "Trajectory.mod")
    plot = pg.PlotWidget()
    try:
        gui.render_full_ppg_schematic(plot, delay_scale="proportional")
        lane = plot.cursor_lanes["B0"]
        for time, expected in ((20, "10"), (75, "20"), (120, "20"), (140, "10"), (170, "0")):
            x = plot.cursor_x_from_time(time * 1e-6)
            assert waveform_values_at(plot, x, lane + .1)[1] == {"B0": expected}
        assert plot.cursor_time_from_x(1e6) == pytest.approx(210e-6)
        gui.render_full_ppg_schematic(plot, delay_scale="proportional", shown_channels={"Gx"})
        assert "B0" not in plot.cursor_lanes
    finally:
        plot.close()


def test_full_ppg_marks_placeholder_waveforms(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    instructions = [
        "d4 grad_ramp{0, 0, 10}",
        "d4 grad_ramp{0, 0, unavailable}",
        "(p0:sp0 ph0):f1",
        "d4 grad_off",
        "aq_job0 dwgen_job0",
    ]
    gui.pulseProgramStructure = {
        "records": [{"source": "demo.ppg", "line": i, "text": text} for i, text in enumerate(instructions)],
        "parameters": {"d4": 144e-6, "p0": 0.0021},
        "gradient_ramps": [[0.0, 1.0]] * 3,
        "gradient_ramp_durations": [110e-6] * 3,
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    curves = plot.listDataItems()
    unknown = [curve for curve in curves if curve.toolTip().startswith("Gz PPG expression: unavailable")]
    assert unknown and all(
        curve.opts["pen"].style() == QtCore.Qt.PenStyle.DashLine and "Amplitude unresolved" in curve.toolTip()
        and "82%" not in curve.toolTip()
        for curve in unknown
    )
    for prefix in ("PPG RF pulse:", "Gradient hold:", "ADC placeholder:"):
        placeholder = next(curve for curve in curves if curve.toolTip().startswith(prefix))
        assert placeholder.opts["pen"].style() == QtCore.Qt.PenStyle.DashLine
    resolved = next(curve for curve in curves if curve.toolTip().startswith("Gz PPG expression: 10"))
    assert resolved.opts["pen"].style() == QtCore.Qt.PenStyle.SolidLine


@pytest.mark.parametrize("regenerated", [False, True])
def test_full_ppg_uses_compiled_rf_envelope_and_phase_cycle(qapp: QtWidgets.QApplication, regenerated: bool) -> None:
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.pulseProgramStructure = {
        "records": [{"source": "demo.ppg", "line": 12, "text": "(p0:sp12 ph1):f1"}],
        "parameters": {"p0": 0.002},
        "rf_shapes": {("sp12", 1): [{
            "duration": 0.002, "amplitude": np.array([0.25, 1.0]), "phase": np.array([180., 270.]),
            "regenerated": regenerated,
        }]},
        "rf_phase_lists": {("ph1", 1): np.array([90., 180.])},
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    provenance = "Regenerated" if regenerated else "Compiled"
    envelope = next(curve for curve in plot.listDataItems() if f"{provenance} RF envelope" in curve.toolTip())
    phase = next(curve for curve in plot.listDataItems() if curve.toolTip().startswith("RF phase"))
    assert envelope.opts["pen"].style() == QtCore.Qt.PenStyle.SolidLine
    assert envelope.opts["stepMode"] == phase.opts["stepMode"] == "right"
    np.testing.assert_allclose(envelope.getData()[1], 5.0 + 0.68 * np.array([0.25, 1, 1]))
    np.testing.assert_allclose(phase.getData()[1], 4.0 + 0.75 * np.array([270, 0, 0]) / 360)
    assert "ph1 · 90°" in phase.toolTip()


def test_executed_ppg_displays_recorded_phase_during_rf(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.rfPulseCalibrations = []
    gui.channels = [[{
        "key": key, "type": "NCO", "ind": "1", "t": np.array([0., .001, .002, .003]),
        "data": np.array(values),
    }] for key, values in {"am": [0, 1, 1, 0], "p0": [0, 340, 180, 0], "p1": [0, 30, 30, 0]}.items()]
    plot = pg.PlotWidget()
    gui.render_sequence_schematic(plot, {"start": 0., "end": .004, "modules": []})

    phase = next(curve for curve in plot.listDataItems() if curve.toolTip().startswith("RF phase"))
    assert phase.opts["stepMode"] == "right"
    np.testing.assert_allclose(
        phase.getData()[1], 4.0 + 0.75 * np.array([np.nan, 10, 210, np.nan]) / 360, equal_nan=True,
    )


def test_ppg_rf_shape_offset_is_drawn_once_when_reusing_events(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.pulseProgramStructure = {
        "records": [{"source": "demo.ppg", "line": 1, "text": "(p0:sp12 ph1):f1"}],
        "parameters": {"p0": .002},
        "rf_shapes": {("sp12", 0): [{
            "duration": .002, "amplitude": np.array([.25, 1.0]), "phase": np.array([0., 0.]), "offset_hz": 100.,
        }]},
    }
    plot = pg.PlotWidget()
    events = gui.build_full_ppg_schematic_events()
    for scale in ("proportional", "compressed"):
        gui.render_full_ppg_schematic(plot, delay_scale=scale, events=events)
        markers = [curve for curve in plot.listDataItems()
                   if curve.toolTip().startswith("Shape f1 · +100 Hz")]
        assert len(markers) == 1
    plot.close()


def test_full_ppg_reports_separate_amplitudes_and_phases_for_parallel_transmit(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.channels = []
    gui.rfPulseCalibrations = []
    gui.pulseProgramStructure = {
        "records": [{"source": "demo.ppg", "line": 1, "text": "(p0:sp12 ph1):f1"}],
        "parameters": {"p0": .002},
        "rf_shapes": {("sp12", 0): [{
            "duration": .002, "amplitude": np.array([.50, 1.0]), "phase": np.array([10., 20.]),
            "transmit_weights": [[1, 100., 0.], [3, 60., 80.]],
        }]},
        "rf_phase_lists": {("ph1", 0): np.array([90.])},
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot, delay_scale="proportional")
    _, amplitude, _ = waveform_values_at(plot, .0005, plot.cursor_lanes["RF"] + .4)
    _, phase, _ = waveform_values_at(plot, .0005, plot.cursor_lanes["RF phase"] + .4)
    assert amplitude == {"SGU 1 amplitude": "50%", "SGU 3 amplitude": "30%"}
    assert phase == {"SGU 1 phase": "100°", "SGU 3 phase": "180°"}
    plot.close()


def test_full_ppg_matches_recorded_rf_by_compiler_line_without_registry(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    gui.rfPulseCalibrations = []
    gui.pulseProgramTimeline = (np.array([0., .001, .002, .003, .004]), np.array([8, 8, 99, 99, 100]))
    gui.channels = [[{
        "key": key, "type": "NCO", "ind": "1", "t": gui.pulseProgramTimeline[0],
        "data": np.array(values),
    }] for key, values in {"am": [0.25, 1, 1, 0.5, 0], "p0": [90, 180, 270, 0, 0]}.items()]
    gui.pulseProgramStructure = {
        "records": [
            {"source": "demo.ppg", "line": 12, "text": "(p0:sp12 ph1):f1", "internal_line": line}
            for line in (8, 99)
        ],
        "parameters": {"p0": 0.002},
    }
    plot = pg.PlotWidget()
    gui.render_full_ppg_schematic(plot)

    envelopes = [curve for curve in plot.listDataItems() if "Recorded RF envelope" in curve.toolTip()]
    assert len(envelopes) == 2
    np.testing.assert_allclose(envelopes[0].getData()[1], 5.0 + 0.68 * np.array([0., 0.25, 1., 1.]))
    np.testing.assert_allclose(envelopes[1].getData()[1], 5.0 + 0.68 * np.array([0., 1., 0.5, 0.5]))


def test_full_ppg_dense_preparation_keeps_waveforms_visible(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    instructions = ["d4 grad_ramp{0, 0, 10}"] * 25 + ["aq_job0 dwgen_job0"]
    gui.pulseProgramStructure = {
        "records": [{"source": "demo.ppg", "line": i, "text": code} for i, code in enumerate(instructions)],
        "parameters": {"d4": 144e-6, "PVM_SpecAcquisitionTime": 466.944},
    }
    scroll = QtWidgets.QScrollArea()
    scroll.setWidgetResizable(True)
    plot = pg.PlotWidget()
    scroll.setWidget(plot)
    scroll.resize(1100, 560)
    scroll.show()
    qapp.processEvents()

    gui.render_full_ppg_schematic(plot)
    qapp.processEvents()

    intervals = [curve for curve in plot.listDataItems() if curve.toolTip().startswith("PPG gradient: d4")]
    assert len(intervals) == 25
    def gradient_captions():
        return [item for item in plot.items() if isinstance(item, pg.TextItem) and item.toPlainText() == "d4 · 144 µs"]

    assert not gradient_captions()
    plot.setXRange(0, intervals[7].getData()[0][-1], padding=0)
    qapp.processEvents()
    labels = gradient_captions()
    assert len(labels) == 8
    assert len({label.pos().y() for label in labels}) == 1
    view = plot.getViewBox()
    view_rect = view.sceneBoundingRect()
    assert all(view_rect.contains(label.sceneBoundingRect()) for label in labels)
    assert all(
        not label.sceneBoundingRect().intersects(other.sceneBoundingRect())
        for index, label in enumerate(labels) for other in labels[index + 1:]
    )
    waveform_top = view.mapViewToScene(QtCore.QPointF(0, 5)).y()
    waveform_bottom = view.mapViewToScene(QtCore.QPointF(0, 0)).y()
    assert waveform_bottom - waveform_top >= 240
    scroll.close()


def test_full_ppg_delay_labels_fit_the_visible_bracket(qapp: QtWidgets.QApplication) -> None:
    gui = schematic_test_window()
    instructions = [
        "d4 grad_ramp{0, 0, 10}",
        *["d6"] * 4,
        "10u",
        "d5 grad_ramp{0, 0, 10}",
        "aq_job0 dwgen_job0",
    ]
    gui.pulseProgramStructure = {
        "records": [{"source": "demo.ppg", "line": i, "text": code} for i, code in enumerate(instructions)],
        "parameters": {"d4": 144e-6, "d5": 66.533e-3, "d6": 20e-6, "PVM_SpecAcquisitionTime": 466.944},
    }
    plot = pg.PlotWidget()
    plot.resize(1100, 600)
    plot.show()
    qapp.processEvents()
    gui.render_full_ppg_schematic(plot, delay_scale="proportional")

    fitted_x = plot.viewRange()[0]
    fitted_y = plot.viewRange()[1]
    minimum_height = plot.minimumHeight()

    def visible_labels():
        return [
            item for item in plot.items()
            if isinstance(item, pg.TextItem) and item.isVisible()
        ]

    assert "d5 · 66.533 ms" in {item.toPlainText() for item in visible_labels()}
    assert "10 µs" not in {item.toPlainText() for item in visible_labels()}
    short_bracket = next(
        curve for curve in plot.listDataItems()
        if curve.toolTip().startswith("PPG delay: 10u")
    )
    left, end = short_bracket.getData()[0][[0, -1]]
    plot.setXRange(0, end, padding=0)

    assert {"10 µs", "d4 · 144 µs"} <= {item.toPlainText() for item in visible_labels()}
    label = next(item for item in visible_labels() if item.toPlainText() == "10 µs")
    assert left < label.pos().x() < end and label.pos().y() < -.48
    plot.setXRange(end - .001, end + 4, padding=0)
    assert label.scene() is None and short_bracket.isVisible()
    plot.setXRange(fitted_x[1], fitted_x[1] + 4, padding=0)
    assert not any(item.toolTip().startswith(("PPG delay:", "PPG gradient:")) for item in visible_labels())
    assert plot.viewRange()[1] == fitted_y
    assert plot.minimumHeight() == minimum_height
    plot.close()


def test_sequence_schematic_opens_as_an_independent_window(
    qapp: QtWidgets.QApplication, isolated_settings: None,
) -> None:
    gui = GUIapp(data={"time": {"val": [0.0, 1.0], "units": "ms"}})
    structure = {
        "records": [{"source": "demo.ppg", "line": 1, "text": "d1"}],
        "parameters": {"d1": 0.001},
    }
    gui.pulseProgramStructure = structure

    def dismiss_modal() -> None:
        modal = qapp.activeModalWidget()
        if isinstance(modal, QtWidgets.QDialog):
            modal.reject()

    def visible_schematics() -> list[QtWidgets.QWidget]:
        return [
            widget for widget in qapp.topLevelWidgets()
            if widget.isVisible() and widget.windowTitle() == "Pulse Sequence Schematic"
        ]

    gui.show()
    QtCore.QTimer.singleShot(0, dismiss_modal)
    try:
        gui.show_sequence_schematic()
        qapp.processEvents()
        schematic, = visible_schematics()
        assert schematic.windowHandle().transientParent() is None
        assert qapp.activeModalWidget() is None
        main_position = gui.pos()
        target = schematic.pos() + QtCore.QPoint(20, 20)
        schematic.move(target)
        assert schematic.pos() == target
        assert gui.pos() == main_position
        gui.show_sequence_schematic()
        assert visible_schematics() == [schematic]
        gui.resetApp()
        assert not schematic.isVisible()
        gui.pulseProgramStructure = structure
        gui.show_sequence_schematic()
        reopened, = visible_schematics()
        assert reopened is not schematic
        gui.close()
        assert not reopened.isVisible()
    finally:
        gui.close()


def test_full_ppg_channel_controls_combine_and_hide_traces(
    qapp: QtWidgets.QApplication, isolated_settings: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gui = GUIapp(data={"time": {"val": [0.0, 1.0], "units": "ms"}})
    gui.pulseProgramStructure = {
        "records": [
            {"source": "demo.ppg", "line": 1, "text": "(p0 ph0):f1"},
            {"source": "demo.ppg", "line": 2, "text": "d4 grad_ramp{20, -10, 15}"},
            {"source": "demo.ppg", "line": 3, "text": "aq_job0 dwgen_job0"},
        ],
        "parameters": {"p0": .001, "d4": 144e-6, "PVM_AcquisitionTime": 1},
        "gradient_ramps": [[0, 1]] * 3,
        "gradient_ramp_durations": [110e-6] * 3,
    }
    build_events = gui.build_full_ppg_schematic_events
    builds = []

    def build():
        builds.append(gui.pulseProgramStructure)
        return build_events()

    monkeypatch.setattr(gui, "build_full_ppg_schematic_events", build)
    gui.show_sequence_schematic()
    dialog = gui._sequenceSchematicDialog
    plot = dialog.findChild(pg.PlotWidget)

    def baselines():
        return {
            item.toolTip()[:2]: float(item.getData()[1][0]) for item in reversed(plot.listDataItems())
            if " PPG expression:" in item.toolTip()
        }

    def excursions():
        return {
            axis: max(
                np.max(np.abs(item.getData()[1] - baseline))
                for item in plot.listDataItems() if item.toolTip().startswith(f"{axis} PPG expression:")
            )
            for axis, baseline in baselines().items()
        }

    try:
        assert baselines() == {"Gx": 3.0, "Gy": 2.0, "Gz": 1.0}
        controls = {button.text(): button for button in dialog.findChildren(QtWidgets.QCheckBox)}
        assert controls["Autoscale gradients"].isChecked()
        np.testing.assert_allclose(list(excursions().values()), [.42, .42, .42])
        legend = dialog.findChild(QtWidgets.QWidget, "schematicLegend")
        legend_labels = {label.text(): label for label in legend.findChildren(QtWidgets.QLabel) if label.text()}
        assert {"RF", "RF phase", "Gx", "Gy", "Gz", "ADC", "Frequency offset", "Placeholder"} <= legend_labels.keys()
        assert legend_labels["Gy"].isVisible()
        plot.setXRange(.4, 1.8, padding=0)
        controls["Combine gradients"].click()
        assert len(set(baselines().values())) == 1
        np.testing.assert_allclose([excursions()[axis] for axis in ("Gx", "Gy", "Gz")], [.42, .21, .315])
        controls["Autoscale gradients"].click()
        np.testing.assert_allclose([excursions()[axis] for axis in ("Gx", "Gy", "Gz")], [.084, .042, .063])
        np.testing.assert_allclose(plot.viewRange()[0], [.4, 1.8])
        controls["Gy"].click()
        assert set(baselines()) == {"Gx", "Gz"}
        assert not legend_labels["Gy"].isVisible()
        assert legend_labels["Gx"].isVisible() and legend_labels["Gz"].isVisible()
        controls["RF"].click()
        controls["ADC"].click()
        tooltips = [item.toolTip() for item in plot.listDataItems()]
        assert any(tip.startswith("RF phase ·") for tip in tooltips)
        assert not any(tip.startswith(("PPG RF pulse:", "ADC ·")) for tip in tooltips)
        assert not any(isinstance(item, pg.LinearRegionItem) for item in plot.items())
        controls["RF phase"].click()
        assert not any(item.toolTip().startswith("RF phase ·") for item in plot.listDataItems())
        delay_scale = next(combo for combo in dialog.findChildren(QtWidgets.QComboBox)
                           if combo.findData("proportional") != -1)
        delay_scale.setCurrentIndex(delay_scale.findData("proportional"))
        assert len(builds) == 1
        dialog.refresh_schematic()
        assert len(builds) == 2
    finally:
        dialog.close()
        gui.close()


@pytest.mark.parametrize(
    "choice, compiled",
    [("Signal Viewer", True), ("Full PPG", True), ("Cancel", True), ("Full PPG", False)],
)
def test_paravision_launch_chooses_view_before_parsing(
    qapp: QtWidgets.QApplication, isolated_settings: None, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, choice: str, compiled: bool,
) -> None:
    import simView

    simulation = tmp_path / "mrScanSim"
    simulation.mkdir()
    if compiled:
        (simulation / "_FCube1.output").write_text("1 \"'demo.ppg': line 1---> 20u\"\n")
    signal_loads = []
    monkeypatch.setattr(GUIapp, "loadData", lambda gui: signal_loads.append(gui.dataPath))

    def reject_recorded_gradients(*args, **kwargs):
        pytest.fail("Full PPG startup tried to read the recorded gradient XML")

    monkeypatch.setattr("utils.simUtilsBrkr.read_schematic_gradient_profiles", reject_recorded_gradients)

    def select_view(label: str) -> None:
        prompt = qapp.activeModalWidget()
        if label == "Full PPG" and not compiled:
            QtCore.QTimer.singleShot(0, lambda: select_view("Signal Viewer"))
        next(button for button in prompt.buttons() if button.text() == label).click()

    QtCore.QTimer.singleShot(0, lambda: select_view(choice))
    gui = simView.open_startup_view(str(tmp_path), paravision=True)
    if choice == "Cancel":
        assert gui is None
        assert not signal_loads
        return

    try:
        if choice == "Signal Viewer" or not compiled:
            assert signal_loads == [str(tmp_path)]
            assert gui.isVisible()
        else:
            assert not signal_loads
            assert not gui.isVisible()
            assert gui.pulseProgramStructure["records"][0]["text"] == "20u"
            assert gui._sequenceSchematicDialog.isVisible()
    finally:
        gui.close()


def test_open_folder_uses_qt_widget_dialog(
    qapp: QtWidgets.QApplication, isolated_settings: None, tmp_path: Path,
) -> None:
    gui = GUIapp(data={"time": {"val": [0.0, 1.0], "units": "ms"}})
    gui.dataPath = str(tmp_path)
    observed_options = []

    def cancel_dialog() -> None:
        dialog = qapp.activeModalWidget()
        if isinstance(dialog, QtWidgets.QFileDialog):
            observed_options.append(dialog.options())
            dialog.reject()

    try:
        QtCore.QTimer.singleShot(0, cancel_dialog)
        gui.open_folder()

        assert len(observed_options) == 1
        options = observed_options[0]
        assert options & QtWidgets.QFileDialog.Option.DontUseNativeDialog
        assert options & QtWidgets.QFileDialog.Option.ShowDirsOnly
        assert gui.dataPath == str(tmp_path)
    finally:
        gui.close()


def test_jump_targets_available_for_bruker_fixture(
    qapp: QtWidgets.QApplication,
    isolated_settings: None,
    bruker_fixture_path: Path,
) -> None:
    gui = GUIapp(simPath=str(bruker_fixture_path))
    try:
        wait_for_bruker_load(gui, qapp)
        targets = gui.get_pulse_program_jump_targets()
        assert [(when, line) for _, when, line in targets] == [(0, 1), (.004, 2), (.008, 3)]
        assert targets[0][0].startswith("demo.ppg:7 (ln 1)")
    finally:
        gui.close()
        gui.deleteLater()


def test_jump_to_ppg_line_action_updates_view_to_selected_target(
    qapp: QtWidgets.QApplication,
    isolated_settings: None,
    bruker_fixture_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gui = GUIapp(simPath=str(bruker_fixture_path))
    try:
        wait_for_bruker_load(gui, qapp)
        targets = gui.get_pulse_program_jump_targets()
        assert len(targets) > 0
        target_index = len(targets) - 1
        selected_label = targets[target_index][0]
        target_time = targets[target_index][1]
        gui.windowWidth = max(gui.sliderScaler * 100, 1e-3)
        gui.updateView()

        monkeypatch.setattr(
            QtWidgets.QInputDialog,
            "getItem",
            staticmethod(lambda *args, **kwargs: (selected_label, True)),
        )

        gui.jump_to_ppg_line()

        assert gui.tPos < target_time
        assert np.isclose(float(gui.currentCursorTime), target_time)
        assert all(np.isclose(plot.cursor_line.value(), target_time) for plot in gui.plots)
        x_min, x_max = gui.plots[0].viewRange()[0]
        assert x_min <= target_time <= x_max + 1e-12
    finally:
        gui.close()
        gui.deleteLater()


def test_channel_checkbox_toggle_hides_plot_container(
    qapp: QtWidgets.QApplication,
    isolated_settings: None,
) -> None:
    data = {
        "time": {"val": [0.0, 1.0, 2.0], "units": "ms", "show": "yes"},
        "sig_a": {"val": [0.0, 1.0, 0.0], "units": "a.u.", "show": "yes"},
        "sig_b": {"val": [1.0, 0.0, 1.0], "units": "a.u.", "show": "yes"},
    }
    gui = GUIapp(data=data)
    try:
        assert len(gui.checkBoxes) >= 2
        first_check_box = gui.checkBoxes[0]
        first_container = gui.plotContainers[first_check_box.contID]
        assert not first_container.isHidden()

        first_check_box.setChecked(False)
        qapp.processEvents()
        assert first_container.isHidden()

        first_check_box.setChecked(True)
        qapp.processEvents()
        assert not first_container.isHidden()
    finally:
        gui.close()
        gui.deleteLater()


def test_jump_to_next_and_previous_rf_pulse_updates_cursor_time(
    qapp: QtWidgets.QApplication,
    isolated_settings: None,
) -> None:
    data = {
        "time": {"val": [0.0, 1.0, 2.0, 3.0, 4.0], "units": "ms", "show": "yes"},
        "rf_am": {"val": [0.0, 10.0, 10.0, 0.0, 20.0], "units": "%", "show": "yes"},
    }
    gui = GUIapp(data=data)
    try:
        assert gui.nextRfPulseButton.isEnabled()
        assert gui.prevRfPulseButton.isEnabled()

        gui.update_status(cursor_time=0.0)
        gui.jump_to_next_rf_pulse()
        assert np.isclose(float(gui.currentCursorTime), 0.001)

        gui.jump_to_next_rf_pulse()
        assert np.isclose(float(gui.currentCursorTime), 0.004)

        gui.jump_to_previous_rf_pulse()
        assert np.isclose(float(gui.currentCursorTime), 0.001)
    finally:
        gui.close()
        gui.deleteLater()
