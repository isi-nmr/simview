from pathlib import Path

import numpy as np
import pyqtgraph as pg
import pytest
from PyQt6.QtWidgets import QApplication

from simview_app.interaction import InteractionMixin, _PPG_SECONDS_PER_UNIT
from simview_app.pulse_program.ppg_acquisition import ReceiverJob
from simview_app.schematic_execution import ProgramExecutionView
from simview_app.pulse_program.ppg_gradients import ProgramGradientView
from simview_app.pulse_program.ppg_source import evaluate_program, program_records
from utils import simUtilsBrkr


@pytest.mark.parametrize("scale", ["compressed", "uniform"])
def test_epi_idle_delay_scaling_keeps_parallel_gradients_and_adc_linear(tmp_path, scale):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    app = QApplication.instance() or QApplication([])
    program = ("100m\n0u gc_control\n{\n30m grad_ramp{4, 0, 0}\n}\n"
               "5m\n2m dwgen_job0\n40m\n0u eoscnpzbwrif_job0\n100m\nexit\n")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(program, tmp_path / "epi.mod"),
                                                    {"PVM_SpecAcquisitionTime": "25"}, "epi.mod")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    plot = pg.PlotWidget()
    try:
        viewer.render_full_ppg_schematic(plot, delay_scale=scale)
        position = plot.cursor_x_from_time
        assert position(.100) - position(0) < .100 / _PPG_SECONDS_PER_UNIT
        assert position(.105) - position(.100) == pytest.approx(.005 / _PPG_SECONDS_PER_UNIT)
        assert position(.130) - position(.105) == pytest.approx(.025 / _PPG_SECONDS_PER_UNIT)
        assert position(.147) - position(.130) < .017 / _PPG_SECONDS_PER_UNIT
    finally:
        plot.close()
        app.processEvents()


def test_compiled_epi_builds_the_gradient_train_without_xml(tmp_path: Path) -> None:
    (tmp_path / "_FCube1.output").write_text("")
    scales = (-0.2, 0.1, 0.1, 0.02)
    vectors = []
    for vector in range(1, len(scales) + 1):
        vectors.append(f"{vector}: gvec_idx=0\nVector: Gradient Points\n")
        vectors.extend(f"Shaped 0.000, 0 2: 0.000000 0 0 {(vector - 1) * 4 + axis} 1\n" for axis in range(4))
    relations = [
        f"{index * 4 + axis}: {index + 1} {index} {scale if axis == 0 else 0} -1\n"
        for index, scale in enumerate(scales)
        for axis in range(4)
    ]
    # The first ramp's Y shape is scaled by a second, constant shape.
    relations[5] = "5: 2 1 0.2 16\n"
    relations[7] = "7: 2 1 0.03 -1\n"
    relations.append("16: 5 4 0.5 -1\n")
    (tmp_path / "_GCube.output").write_text(
        "Gcon: GradientVectorPoints\n---\n" + "".join(vectors)
        + "Gcon: GradientVectors\n---\n0: 0, 1, 2, 3,\n"
        + "Gcon: Gradient Points to Function Relation\n---\n" + "".join(relations)
        + "Gcon: Gradient Shape Values\n---\n"
        + "shape 0: 2 items\n---\n1 1\nshape 1: 2 items\n---\n-1 1\n"
        + "shape 2: 2 items\n---\n1 1\nshape 3: 2 items\n---\n1 0\n"
        + "shape 4: 1 item\n---\n0.5\n"
    )
    structure = simUtilsBrkr.read_pulse_program_structure(str(tmp_path), "demo.ppg")
    structure["parameters"].update(
        PVM_EpiGradDwellTime=1.0,
        PVM_EpiPlateau=0.004,
        PVM_EpiModuleTime=0.036,
        PVM_EpiEchoCounter=2,
        EpiD1=3e-6,
        EpiD2=11e-6,
        EpiD3=1e-6,
        EpiD0=1e-6,
    )
    lines = [
        "(rde1 de1 adc_job0 ph0 syrec_job0) (1u 1u ph1:r):f_job0",
        "0u gc_control", "{", "EpiD4 grad_shape < xyzb0 > {a}",
        "loop PVM_EpiEchoCounter", "{", "EpiD5 grad_shape < xyzb0 > {b}",
        "EpiD11 grad_shape < xyzb0 > {c}", "}", "EpiD4 grad_shape < xyzb0 > {d}", "}",
        "EpiD1", "EpiD2 dwgen_job0", "EpiD3", "EpiD0 eoscnpzbwrif_job0",
    ]

    waveform = simUtilsBrkr.build_compiled_epi_waveform(structure, [{"text": line} for line in lines])

    assert waveform is not None
    assert waveform["duration"] == pytest.approx(36e-6)
    assert waveform["acquisition_windows"][0] == pytest.approx((23e-6, 34e-6))
    assert waveform["loop_bounds"] == pytest.approx((22e-6, 34e-6))
    assert waveform["gradient_shape_durations"] == pytest.approx({
        "EpiD4": 2e-6, "EpiD5": 2e-6, "EpiD11": 4e-6,
    })
    np.testing.assert_allclose(
        waveform["gradient_time"] * 1e6, [0, 20, 21, 22, 23, 24, 26, 28, 29, 30, 32, 34, 35, 36],
    )
    np.testing.assert_allclose(
        waveform["gradient_values"][0], [0, -20, -20, -10, 10, 10, 10, -10, 10, 10, 10, 2, 0, 0],
    )
    np.testing.assert_allclose(
        waveform["gradient_values"][1], [0, 0, 0, -5, 5, 0, 0, -5, 5, 0, 0, 0, 0, 0],
    )
    assert not np.any(waveform["gradient_values"][2])
    np.testing.assert_allclose(waveform["b0_samples"], [0, 0, 0, -3, 3, 0, 0, -3, 3, 0, 0, 0, 0, 0])

    gui = InteractionMixin()
    gui.pulseProgramStructure = structure
    job = ReceiverJob(0, "job0", 11, 1e6, 1)
    structure["receiver_jobs"] = {"job0": job}
    structure["rf_phase_lists"] = {("ph0", 0): [90.], ("ph1", 0): [180.]}
    structure["records"] = [
        {"source": "DwiHead.mod", "line": 165, "text": "144u grad_ramp{100*DwGR1,0,0}"},
        *({"source": "epi.mod", "line": index, "text": line} for index, line in enumerate(lines)),
        {"source": "DwiHead.mod", "line": 194, "text": "144u grad_ramp{100*DwGR2,0,0}"},
    ]
    zero = np.array([0.0])
    structure["ramped_gradient_targets"] = [
        (np.array([.15]), zero, zero), None, None, None, None, (np.array([-.2]), zero, zero),
    ]
    before, readout, loop, after = gui.build_full_ppg_schematic_events()
    np.testing.assert_array_equal(before["compiled_ramped_target"][0], [.15])
    np.testing.assert_array_equal(after["compiled_ramped_target"][0], [-.2])
    assert readout["kind"] == "epi_readout" and loop["kind"] == "loop"
    assert loop["expanded"] and loop["count"] == 2
    assert readout["pv_receiver_action"] == ("start", job)
    assert readout["adc_phase"] == ("ph0", 90.)
    assert readout["adc_synth_reference"] == ("ph1", 180.)
    assert readout["adc_gate"] == pytest.approx(11e-6)
    assert readout["adc_gate_offset"] == pytest.approx(23e-6)
    np.testing.assert_array_equal(readout["gradient_values"], waveform["gradient_values"])
    np.testing.assert_array_equal(readout["b0_samples"], waveform["b0_samples"])
