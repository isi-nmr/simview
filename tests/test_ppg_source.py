import pytest

from simview_app.interaction import InteractionMixin
from simview_app.schematic_execution import ProgramExecutionView
from simview_app.pulse_program.ppg_execution import execute_records, independent_channel_blocks
from simview_app.pulse_program.ppg_gradients import ProgramGradientView
from simview_app.ppg_loop_navigation import bind_executed_pointer_positions
from simview_app.pulse_program.ppg_loops import numeric_value
from simview_app.pulse_program.ppg_source import add_program_waveforms, evaluate_program, expand_subroutines, program_records
from simview_app.schematic_rf import compiled_rf_shape
from utils.simUtilsBrkr import read_pulse_program_structure


def test_executed_frequency_lists_preserve_gradient_matrix_advances():
    structure = {"parameters": {"grad_matrix": [None, None, None]},
                 "execute_counted_loops": True, "frequency_program_lists": {"freqRx": [0., 0., 0.]}}
    records = [{"text": code} for code in (
        "10u grad_ramp{1, 0, 0}", "0u grad_matrix.inc", "0u freqRx.inc",
        "10u grad_ramp{1, 0, 0}", "0u grad_matrix.inc", "0u freqRx.inc", "10u grad_ramp{1, 0, 0}")]
    indexed = bind_executed_pointer_positions(records, structure, {})
    assert [row["loop_list_indices"].get("grad_matrix", 0) for row in indexed[::3]] == [0, 1, 2]


@pytest.mark.parametrize(("recorded_de", "station_de", "topspin", "effective_de"), [
    ("0", 4.8, False, 4.8),
    ("0", None, False, 0.0),
    ("8", 4.8, False, 8.0),
    ("0", 4.8, True, 0.0),
])
def test_ppg_prescan_delay_uses_the_station_minimum_for_pv360_zero(tmp_path, recorded_de, station_de, topspin,
                                                                effective_de):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    program = tmp_path / "prescan"
    records = program_records('define delay pad\n"pad=19u-de"\npad\nexit\n', program)
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(records, {"DE": recorded_de}, program.name,
                                                    pre_scan_delay_us=station_de, topspin=topspin)
    events = viewer.build_full_ppg_schematic_events()
    pad = next(event for event in events if event.get("duration_token") == "pad")
    assert pad["duration"] == pytest.approx((19.0 - effective_de) * 1e-6)


def test_ppg_truncated_parallel_block_keeps_the_visible_branches_without_a_join():
    codes = ["exec_on_chan:f1", "10u", "exec_wait", "exec_on_other", "20u"]
    tracks, joins = independent_channel_blocks(codes)
    assert tracks == {1: (0, 0), 4: (0, 3)}
    assert not joins


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("rate", ["10000", "0"])
def test_ppg_store_spinrate_resolves_subsequent_delay_relations(tmp_path, expand, rate):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('spincnt_use3\n10u store_spinrate_d31\n"d30 = (d31-p1)/2"\nd31\nd30\np1\nexit\n')
    raw = {"P": "(1..1)\n20", "D": "(31..31)\n0.00009", "MASR": rate, "SPINCNT": "2"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "rotor"), raw, "rotor", topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    values = {event["duration_token"]: event.get("duration") for event in viewer.build_full_ppg_schematic_events()
              if event.get("duration_token") in {"d30", "d31"}}
    if rate == "0":
        assert values == {"d31": None, "d30": None}
    else:
        assert values == pytest.approx({"d31": 100e-6, "d30": 40e-6})


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_independent_phase_changes_stay_with_their_transmitter(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ("exec_on_chan:f2\nrepeat, 0u ip1\n0u ipp1\n(p1 ph1):f2\nlo to repeat times 2\nexec_wait\n"
            "exec_on_other\n(p1 ph1):f1\nexec_wait\n"
            "(p1 ph1):f1 (p1 ph1):f2\n0u ipp1\n(p1 ph1):f1 (p1 ph1):f2\nexit\nph1=0 2 3\n")
    viewer = Preview()
    program = tmp_path / "parallel"
    viewer.pulseProgramStructure = evaluate_program(program_records(text, program), {"P": "(1..1)\n6"}, program.name,
                                                    topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    phases = [(pulse["rf_channel"], pulse["programmed_phase_entry"][0])
              for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "rf"
              for pulse in event.get("rf_pulses", (event,))]
    assert phases == [(2, 270)] + ([(2, 90)] if expand else []) + [(1, 0), (1, 0), (2, 90), (1, 180), (2, 180)]


def test_ppg_independent_receiver_cycles_retain_their_own_recph(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ("exec_on_chan:f2\n0u ip31\n2u recph2 ph31\nexec_wait\n"
            "exec_on_other\n2u recph ph31\nexec_wait\n"
            "(4u adc1 syrec1) (4u adc2 syrec2)\n(aq1) (aq2)\neoscnp2\neoscnp\nexit\nph31=0\n")
    raw = {"TD": "4", "DW": "10", "aq2": "0.000060"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "parallel"), raw, "parallel", topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    gates = {event["adc_start"]: event["adc_phase"] for event in viewer.build_full_ppg_schematic_events() if event.get("adc_gate")}
    assert gates == {"rx1": ("ph31", 0), "rx2": ("ph31", 90)}


def test_ppg_collapsed_independent_loop_can_skip_constant_phases(tmp_path, monkeypatch):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_CONDITIONAL_STEPS", 100)
    text = ("exec_on_chan:f2\nrepeat, 1u\n(p1 ph1):f2\nlo to repeat times 10000\nexec_wait\n"
            "exec_on_other\n(p1 ph1):f1\nexec_wait\n7u\nexit\nph1=1\n")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "parallel"), {"P": "(1..1)\n6"},
                                                    "parallel", topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    assert [(event["rf_channel"], event["programmed_phase_entry"][0]) for event in events if event["kind"] == "rf"] == [
        (2, 90), (1, 90)]
    assert sum(bool(event.get("channel_join")) for event in events) == 1
    assert events[-1]["duration"] == pytest.approx(7e-6)


@pytest.mark.parametrize(("enabled", "expected"), [("1", 1), ("On", 1), ("0", 0), ("Off", 0)])
def test_ovs_module_accepts_numeric_and_named_switches(tmp_path, enabled, expected):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        "subroutine Ovs() {\n"
        "if (PVM_OvsOnOff == 1) {\n200u grad_ramp{0,0,10}\n}\n}\n"
        "subroutine WsOvs() {\n"
        "if (PVM_OvsOnOff == On) {\nsubr Ovs()\n}\n}\n"
        "10u\nsubr WsOvs()\n"
    )
    records = expand_subroutines(program_records(text, tmp_path / "demo.ppg"))
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(records, {"PVM_OvsOnOff": enabled}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False

    events = viewer.build_full_ppg_schematic_events()
    assert sum(event.get("module") == "Ovs" for event in events) == expected


@pytest.mark.parametrize(("preparation", "expected"), [(0, "20u"), (2, "10u")])
def test_ppg_resolves_indexed_register_conditions(tmp_path, preparation, expected):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("if(L[7] != L[6] && L[7])\n{\n10u\n}\nelse\n{\n20u\n}\n")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"),
                                                    {"L": f"( 8 )\n0 0 0 0 0 0 0 {preparation}"}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    assert [event["text"] for event in viewer.build_full_ppg_schematic_events()] == [expected]
    assert viewer.unresolved_condition is None
    parameters = viewer.pulseProgramStructure["parameters"]
    assert viewer.evaluate_ppg_condition("L[8] != 0", parameters) is None
    assert viewer.evaluate_ppg_condition("L[7] == Missing[0]", parameters) is None


@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize(("condition", "expected"), [
    ("1 == 1", "10u"),
    ("1 == 0", "20u"),
    ("-0e0", "20u"),
    ("2 == Repetitions", "10u"),
    ("+2.5e-2 < Repetitions", "10u"),
])
def test_ppg_resolves_literal_branches(tmp_path, expand, condition, expected):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = f"if ({condition}) {{\n10u\n}} else {{\n20u\n}}\n"
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"),
                                                    {"Repetitions": "2"}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    assert [event["text"] for event in viewer.build_full_ppg_schematic_events() if event.get("duration")] == [expected]
    assert viewer.unresolved_condition is None


@pytest.mark.parametrize(("guard", "condition"), [
    ('if (Missing == On)', "Missing == On"),
    ('if "Missing == On"', "Missing == On"),
    ('if (0 < Missing)', "0 < Missing"),
])
def test_collapsed_ppg_reports_unresolved_branch(tmp_path, guard, condition):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = f"{guard} {{\n10u\n}} else {{\n20u\n}}\n"
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    assert [event["text"] for event in viewer.build_full_ppg_schematic_events() if event.get("duration")] == ["10u"]
    assert viewer.execution_status == f"Schematic preview. Unresolved condition {condition}."


def test_rf_shape_list_follows_the_displayed_iteration(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ('define list <shape> preparation = {$PrepPulseList}\n'
            '0u preparation.res\n'
            'prep, (p0:preparation ph0):f1\n'
            '5u preparation.inc\nlo to prep times 4\n')
    viewer = Preview()
    structure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {"P": "( 1 )\n100"}, "demo.ppg")
    add_program_waveforms(structure, {"PrepPulseList": [
        {"waveform": "first", "power_watts": 1}, {"waveform": "second", "power_watts": 2},
        {"waveform": "missing", "power_watts": 3},
    ]}, {"first": [[15, 0]], "second": [[35, 90]]})
    viewer.pulseProgramStructure = structure
    structure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False

    def selected_rf():
        return [compiled_rf_shape(event, structure)
                for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "rf"]

    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    key = loop["selection_key"]
    first, = selected_rf()
    viewer.ppg_loop_iterations = {key: 1}
    second, = selected_rf()
    assert second[1]["power_watts"] == 2
    assert second[1]["amplitude"].tolist() == [.35]
    assert second[1]["phase"].tolist() == [90]
    viewer.ppg_loop_iterations = {key: 2}
    assert selected_rf() == [None]
    viewer.ppg_expanded_loops = {key: None}
    assert selected_rf() == [first, second, None, first]
    viewer.expand_ppg_loops = True
    assert selected_rf() == [first, second, None, first]


def test_assigned_echo_count_changes_between_outer_iterations(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ('define loopcounter echo_count\n'
            '"initial = l3 + 1"\n"echo_count = initial"\n'
            'image, 1u\necho, 2u\nlo to echo times echo_count\n'
            '"echo_count = l4"\nlo to image times 2\n')
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"),
                                                    {"L": "( 5 )\n0 0 0 3 2"}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False

    def loops(events):
        return {event["target"]: event for event in events if event["kind"] == "loop"}

    first = loops(viewer.build_full_ppg_schematic_events())
    assert first["echo"]["count"] == 4
    inner, outer = first["echo"]["selection_key"], first["image"]["selection_key"]
    viewer.ppg_loop_iterations = {inner: 3, outer: 1}
    second = loops(viewer.build_full_ppg_schematic_events())
    assert second["echo"]["count"] == 2
    assert second["echo"]["iteration"] == 1
    assert second["echo"]["selection_key"] == inner
    viewer.ppg_expanded_loops = {inner: None}
    assert sum(event["text"] == "echo, 2u" for event in viewer.build_full_ppg_schematic_events()) == 2
    viewer.expand_ppg_loops = True
    assert sum(event["text"] == "echo, 2u" for event in viewer.build_full_ppg_schematic_events()) == 6


def test_collapsed_conditional_loop_skips_hidden_iterations_without_losing_list_state(tmp_path, monkeypatch):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        "define list<gradient> Phase = {0, 1, 2, 3, 4, 5, 6}\n"
        '"l3 = 6000"\n'
        'scan, 10u grad_ramp{Phase,0,0}\n'
        'if "l3 == 0" {\n0u Phase.res\n}\n'
        '0u Phase.inc\n"l3 = l3 - 1"\n'
        'lo to scan times 10000\n'
        '5u grad_ramp{Phase,0,0}\nexit\n'
    )
    view = Preview()
    view.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    view.expand_ppg_loops = False
    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_CONDITIONAL_STEPS", 100)

    events = view.build_full_ppg_schematic_events()
    loop = next(event for event in events if event["kind"] == "loop")
    assert loop["count"] == 10000
    key = loop["selection_key"]
    for iteration, phase in ((0, 0), (6000, 6000), (6001, 1), (9999, 3999)):
        view.ppg_loop_iterations = {key: iteration}
        events = view.build_full_ppg_schematic_events()
        assert [event["gradient_list_indices"]["Phase"] for event in events if event["kind"] == "gradient"] == [
            phase, 4000,
        ]
        assert "execution limit" not in view.execution_status


def test_dummy_countdown_stays_outside_counted_loops_with_the_same_label(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        "define loopcounter lds = {$PVM_DummyScans}\n"
        "define list<gradient> Phase = {0, 1, 2, 3, 4, 5, 6, 7}\n"
        "start, 10u grad_ramp{Phase,0,0}\n"
        '0u Phase.inc\n"lds = lds - 1"\nif "lds >= 0" goto start\n'
        "lo to start times l2\nlo to start times NR\nexit\n"
    )
    source = program_records(text, tmp_path / "demo.ppg")
    view = Preview()
    raw = {"PVM_DummyScans": "2", "L": "(3)\n0 0 3", "NR": "2"}
    view.pulseProgramStructure = evaluate_program(source, raw, "demo.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    view.expand_ppg_loops = False

    events = view.build_full_ppg_schematic_events()
    dummy = next(event for event in events if event.get("loop_label") == "Dummy scans")
    repetition = next(event for event in events if event.get("count_token") == "NR")
    assert dummy["count"] == repetition["count"] == 2
    assert dummy["record_index"] < repetition["start_record_index"]
    assert [event["gradient_list_indices"]["Phase"] for event in events if event["kind"] == "gradient"] == [0, 2]

    view.ppg_loop_iterations = {dummy["selection_key"]: 1, repetition["selection_key"]: 1}
    events = view.build_full_ppg_schematic_events()
    assert [event["gradient_list_indices"]["Phase"] for event in events if event["kind"] == "gradient"] == [1, 5]

    view.ppg_loop_iterations = {}
    view.ppg_expanded_loops = {dummy["selection_key"]: True}
    events = view.build_full_ppg_schematic_events()
    assert [event["gradient_list_indices"]["Phase"] for event in events if event["kind"] == "gradient"] == [0, 1, 2]


def test_terminal_collapsed_loop_can_finish_after_the_selected_repetition(tmp_path, monkeypatch):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('"l3 = 99"\nscan, 10u\n"l3 = l3 - 1"\n'
            'if "l3 == 0" goto scan\nlo to scan times 100\nexit\n')
    view = Preview()
    view.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    view.expand_ppg_loops = False
    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_CONDITIONAL_STEPS", 15)
    events = view.build_full_ppg_schematic_events()
    assert next(event for event in events if event["kind"] == "loop")["count"] == 100
    assert "execution limit" not in view.execution_status

def test_ppg_topspin_go_skips_the_digitizer_enable_marker_during_dummy_scans(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = "ze\nstart, 10u\ngo=start\nexit\n"
    raw = {"DS": "1", "NS": "1", "DE": "10", "DE1": "4.5", "DEADC": ".5", "TD": "4", "DW": "5"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo", topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    preparations = [event["topspin_prescan"][1] for event in viewer.build_full_ppg_schematic_events()
                    if event.get("topspin_prescan")]
    assert [[name for name, _ in actions] for actions in preparations] == [["de1"], ["de1", "deadc"]]


@pytest.mark.parametrize(("expand", "expected"), [
    (False, [1, 10, 10, 30]),
    (True, [1, 10, 10, 1, 10, 30]),
])
def test_segmented_preview_executes_compound_counter_updates(tmp_path, monkeypatch, expand, expected):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        '"total = 6"\n'
        'scan, 1u\n"shot = 0"\n'
        'acq, 10u\n"total -= (1 + 1)"\nif "total <= 0" goto done\n'
        '"shot += 1"\nif "shot < 2" goto acq\nlo to scan times 5\n'
        'done, 30u\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_CONDITIONAL_STEPS", 100)
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == expected


@pytest.mark.parametrize(("expand", "expected"), [
    (False, [1, 10, 30]),
    (True, [1, 10, 10, 10, 30]),
])
def test_ppg_numeric_labels_and_scaled_counters(tmp_path, expand, expected):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        '"count = 4"\n"count *= 3"\n"count /= (2 + 2)"\n'
        '1u\ngoto 2\n99u\n2 10u\nlo to 2 times count\n'
        '3\n30u\nexit\nph1=0 1\n2 3\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    assert viewer.pulseProgramStructure["rf_phase_lists"][("ph1", 0)] == [0, 90, 180, 270]
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == expected


@pytest.mark.parametrize("expand", [False, True])
def test_topspin_counter_registers_change_and_reset(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        '1u iu2\nif "l2 == 3" goto decrement\n99u\n'
        'decrement, 2u du2\nif "l2 == 2" goto increment\n99u\n'
        'increment, 3u iu2\n4u ru2\nif "l2 == 2" goto finish\n99u\n'
        'finish, 5u\nlo to finish times 1\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"),
                                                    {"L": "(3)\n0 0 2"}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [1, 2, 3, 4, 5]


def test_ppg_runtime_arithmetic_follows_selected_iteration(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        '"l5 = 3"\nrepeat, 1u\n"l5 += 1"\n'
        'if "{(l5 % 2) == 0} && {l5 > 4}" {\n10u\n} else {\n20u\n}\n'
        'lo to repeat times 5\n30u\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False

    def durations(events):
        return [round(event["duration"] * 1e6) for event in events if event.get("duration")]

    events = viewer.build_full_ppg_schematic_events()
    key = next(event["selection_key"] for event in events if event["kind"] == "loop")
    for iteration, branch in enumerate((20, 20, 10, 20, 10)):
        viewer.ppg_loop_iterations = {key: iteration}
        assert durations(viewer.build_full_ppg_schematic_events()) == [1, branch, 30]
    viewer.expand_ppg_loops = True
    assert durations(viewer.build_full_ppg_schematic_events()) == [1, 20, 1, 20, 1, 10, 1, 20, 1, 10, 30]


@pytest.mark.parametrize("expand", [False, True])
def test_ppg_runtime_arithmetic_jump_without_a_counted_loop(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        '"l5 = -5"\n1u\n'
        'if "!(l5 % 2 == 1) && abs(l5 - 1) / 4 == 1.5 && (1 || Missing)" goto next\n'
        '99u\nnext, 10u\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [1, 10]


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("transfer", ["goto next", "goto dispatch\n77u\ndispatch, goto next", "7 goto 8",
                                      'dispatch, if "l0 == 1" goto next'])
def test_ppg_follows_forward_jumps_to_labeled_exit(tmp_path, expand, transfer):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    target = "8" if transfer.endswith(" 8") else "next,"
    text = f'"l0 = 1"\n10u\n{transfer}\n99u\nexit\n{target} 20u\ndone, exit\n88u\nph0 = 0\n'
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [10, 20]
    assert "Unresolved" not in viewer.execution_status


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("terminate", ["exit", "done, exit", "7 exit"])
def test_ppg_stops_at_exit_without_a_loop_or_jump(tmp_path, expand, terminate):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = f'10u\n{terminate}\n0.000099\nph0 = 0\n'
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [10]


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_recognizes_a_labeled_loop_guard(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = '"l0 = 3"\nrepeat, 10u\n"l0 = l0 - 1"\ncheck, if "l0 > 0" goto repeat\n20u\nexit\n'
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [10] * (3 if expand else 1) + [20]
    if not expand:
        assert next(event["count"] for event in events if event["kind"] == "loop") == 3


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_follows_a_backward_jump_with_a_changing_bound_register(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = '"l0 = 8"\nrepeat, 10u\n"l0 = l0 / 2"\ncheck, if "l0 > 1" goto repeat\n20u\nexit\n'
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [10, 10, 10, 20]


def test_ppg_runtime_condition_accepts_fractional_delay_parameters(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = 'if "{abs(d1 - d2) < 0.1}" {\n10u\n} else {\n20u\n}\nexit\n'
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"),
                                                    {"D": "(3)\n0 0.25 0.2"}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    assert [event["text"] for event in events if event.get("duration")] == ["10u"]


def test_ppg_topspin_relation_functions_drive_branches_loops_and_timing(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        '"d1 = trunc(114, 10) * 1u"\n'
        '"l0 = sqrt(9) + kronecker_delta(2, 2)"\n'
        'if "sin(90 * RAD) == 1 && abs(PI * DEG - 180) < 0.00001" {\n'
        'if "tdmax(12, 9, 3) == 3 && abs(round(1.3, 0.2) - 1.4) < 0.00001" {\n'
        'repeat, d1\nlo to repeat times l0\n}\n}\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    assert next(event["count"] for event in events if event["kind"] == "loop") == 4
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [110]
    assert "Unresolved" not in viewer.execution_status


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("first_instruction", ["10u", "0u", "startupDelay", "(p1 ph0):f1", "ADC_INIT_(job0,ph0,ph0)"])
def test_ppg_paravision_static_branches_keep_the_initial_counter_values(tmp_path, expand, first_instruction):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = f'''\
define delay startupDelay
"startupDelay = 10u"
define loopcounter initial = {{$InitialLoops}}
"$d0 = sqrt(initial); l0 = $d0"
if (l0 == 3)
{{
    "l1 = 2"
}}
else
{{
    70u
    "l1 = 5"
}}
{first_instruction}
"l0 = 0"
"l1 = 0"
if (l0 == 3 && l1 == 2)
{{
    11u
}}
else
{{
    99u
}}
if "l0 == 0 && l1 == 0"
{{
    19u
}}
else
{{
    88u
}}
exit
ph0 = 0
'''
    raw = {"P": "( 2 )\n0 4", "DE": "4.75", "InitialLoops": "9"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), raw, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    durations = [round(event["duration"] * 1e6, 2) for event in events if event.get("duration")]
    first_duration = {"10u": 10, "0u": None, "startupDelay": 10, "(p1 ph0):f1": 4,
                      "ADC_INIT_(job0,ph0,ph0)": 4.75}[first_instruction]
    assert durations == ([first_duration] if first_duration else []) + [11, 19]
    assert "Unresolved" not in viewer.execution_status


def test_ppg_executes_ordered_relation_assignments_with_temporary_variables(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        '"$d0 = 5.5u; $d0 *= 2; $b0 = $d0 > 10u; d1 = $d0 + $b0 * 1u; l0 = 2 + $b0" ; setup\n'
        'repeat, d1\nlo to repeat times l0\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    assert next(event["count"] for event in events if event["kind"] == "loop") == 3
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [12]


def test_ppg_temporary_relation_variables_do_not_leak_between_calls(tmp_path):
    text = '"$d0 = 3; l0 = $d0"\n"l0 = $d0"\nrepeat, 10u\nlo to repeat times l0\nexit\n'
    structure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    structure["execute_counted_loops"] = True
    with pytest.raises(ValueError, match=r"Unresolved counter \$d0 at demo.ppg:2"):
        execute_records(structure["records"], structure)


def test_runtime_trigger_jump_receives_the_executed_prefix(tmp_path):
    text = "5u\nif trignl1 goto target\n8u\ntarget, 3u\nexit\n"
    records = program_records(text, tmp_path / "demo.ppg")
    structure = evaluate_program(records, {}, "demo.ppg")

    def decide(command, record, prefix):
        assert command == "trignl1" and record["line"] == 2
        assert [row["text"] for row in prefix] == ["5u"]
        return True

    with pytest.raises(ValueError, match="Runtime trigger trignl1"):
        execute_records(records, structure)
    trace, truncated = execute_records(records, structure, trigger_decision=decide)
    assert not truncated
    assert [row["runtime_trigger_decision"] for row in trace if "runtime_trigger_decision" in row] == [True]
    assert [row["text"] for row in trace if row["text"] != text.splitlines()[1]] == ["5u", "target, 3u", "exit"]


@pytest.mark.parametrize("jump", ["goto missing", 'if "1 == 1" goto missing', "if trignl1 goto missing"])
def test_missing_jump_target_reports_original_location(tmp_path, jump):
    records = program_records(f"10u\n{jump}\nexit\n", tmp_path / "demo.ppg")
    structure = evaluate_program(records, {}, "demo.ppg")
    with pytest.raises(ValueError, match="Unresolved jump target missing at demo.ppg:2"):
        execute_records(records, structure, trigger_decision=lambda *_: True)


def test_forward_jump_and_repeated_loop_labels_resolve_at_their_use_site(tmp_path):
    text = ("goto sample\n9u\nsample, 1u\nlo to sample times 2\n"
            "sample, 2u\nlo to sample times 3\nexit\n")
    records = program_records(text, tmp_path / "demo.ppg")
    structure = evaluate_program(records, {}, "demo.ppg")
    trace, truncated = execute_records(records, structure)
    assert not truncated
    assert [row["text"] for row in trace] == ["sample, 1u"] * 2 + ["sample, 2u"] * 3 + ["exit"]


def test_ppg_reports_unsupported_statements_within_a_relation(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    viewer = Preview()
    records = program_records('"l0 = 1; for (;;) l0 = 0"\n10u\nexit\n', tmp_path / "demo.ppg")
    viewer.pulseProgramStructure = evaluate_program(records, {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    viewer.build_full_ppg_schematic_events()
    assert "Unsupported relation statement at demo.ppg:1" in viewer.execution_status


@pytest.mark.parametrize(("count", "expected"), [(3, 8), (0, 7)])
def test_ppg_executes_topspin_control_statements_inside_quoted_relations(tmp_path, count, expected):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        'subroutine configure() {\n'
        f'"if (1) {{ $d0 = 2u; $d1 = {count}; while ($d1 > 0) {{ $d0 += 2u; $d1 -= 1; }} '
        'if ($d0 > 2u) { d1 = $d0; } else d1 = 7u; }"\n'
        '}\nsubr configure()\nd1\nexit\n'
    )
    viewer = Preview()
    records = expand_subroutines(program_records(text, tmp_path / "demo.ppg"))
    viewer.pulseProgramStructure = evaluate_program(records, {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    for expanded in (False, True):
        viewer.expand_ppg_loops = expanded
        events = viewer.build_full_ppg_schematic_events()
        assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [expected]


def test_ppg_bounds_a_nonterminating_quoted_while(tmp_path, monkeypatch):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    records = program_records('"while (1) { d1 = 1u; }"\nd1\nexit\n', tmp_path / "demo.ppg")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(records, {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_CONDITIONAL_STEPS", 40)
    events = viewer.build_full_ppg_schematic_events()
    assert not any(event.get("duration") for event in events)
    assert "execution limit" in viewer.execution_status


@pytest.mark.parametrize(("pre_scan_us", "named_delay"), [(10, 90), (30, 80)])
@pytest.mark.parametrize("expand", [True, False])
def test_ppg_named_timing_uses_the_executed_relation_branch(tmp_path, pre_scan_us, named_delay, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('"if (de > 20u) { gap = 20u; } else { gap = de; }"\n'
            '"DELTA1 = 100u - gap"\n'
            'DELTA1\n"gap = gap + 3u"\n"DELTA1 = 100u - gap"\nDELTA1*2\nexit\n')
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), {"DE": str(pre_scan_us)}, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [event["duration_token"] for event in events if event["kind"] == "delay"] == ["DELTA1", "DELTA1*2"]
    assert [event["duration"] * 1e6 for event in events if event["kind"] == "delay"] == pytest.approx(
        [named_delay, (named_delay - 3) * 2])


def test_ppg_topspin_duration_multipliers_preserve_scan_timing_and_phase(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('define pulse halfPulse\n"halfPulse = p1/2"\nze\n0u\nrepeat, d1 * 2 id1\n'
            'p1*.5 ph1\nhalfPulse*2 ph1\nd1*.5 lo to repeat times 2\ngosc ph31\nexit\nph1=1\nph31=0\n')
    raw = {"D": "(1..1)\n0.000010", "IN": "(1..1)\n0.000003", "P": "(1..1)\n20",
           "NS": "1", "TD": "4", "DW": "10", "DE": "0"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    tokens = {"d1 * 2", "p1*.5", "halfPulse*2", "d1*.5"}
    multiplied = [event for event in events if event.get("duration_token") in tokens]
    assert [event["duration"] * 1e6 for event in multiplied] == pytest.approx([20, 10, 20, 6.5, 26, 10, 20, 8])
    assert [event["programmed_phase_entry"][0] for event in multiplied if event["kind"] == "rf"] == [90] * 4


def test_ppg_saved_topspin_preprocesses_local_headers_and_retains_source_lines(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    includes = tmp_path / "lists/pp"
    includes.mkdir(parents=True)
    (includes / "timing.incl").write_text('#include "pulse.incl"\n#ifdef LONG\n#define SCALE 3\n#else\n#define SCALE 2\n#endif\n')
    (includes / "pulse.incl").write_text("#define PULSE_WIDTH 17up ; microseconds\nPULSE_WIDTH\n")
    (tmp_path / "acqus").write_text("##$P= (1..1)\n20\n##$ZGOPTNS= <-DLONG -D UNUSED=7>\n")
    (tmp_path / "pulseprogram").write_text(
        "#define WIDTH_SCALE SCALE\n/* local definitions */ #include \\\n<timing.incl>\n"
        "#if 0\n#include <inactive.incl>\n77up\n#endif\n"
        "#include <not-saved.incl>\n"
        "p1*WIDTH_SCALE ph1\nexit\nph1=1\n")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    pulses = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "rf"]
    assert [pulse["duration"] for pulse in pulses] == pytest.approx([17e-6, 60e-6])
    assert [(pulse["source"], pulse["line"]) for pulse in pulses] == [("pulse.incl", 2), ("pulseprogram", 9)]
    assert pulses[1]["programmed_phase_entry"][0] == 90
    notes = "\n".join(viewer.pulseProgramStructure["source_preprocessing_notes"])
    assert "not-saved.incl" in notes and "inactive.incl" not in notes


def test_ppg_saved_topspin_selects_subroutine_name_and_class(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text("##$SUBNAM1= <Prepare>\n##$P= (1..2)\n20 40\n")
    (tmp_path / "stages.incl").write_text(
        "subroutine Prepare:setup() {\n30u\n}\n"
        "subroutine Prepare:pulse(pulse width, any channel)\n{\nsubr Transmit:pulse(width, channel)\n}\n"
        "subroutine Transmit:pulse(pulse width, any channel)\n{\n(width ph1):channel\n}\n"
    )
    (tmp_path / "pulseprogram").write_text(
        '#include "stages.incl"\nsubr <$SUBNAM1>:setup()\nsubr <$SUBNAM1>:pulse(p2, f2)\nexit\nph1=1\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [event["duration"] for event in events] == pytest.approx([30e-6, 40e-6])
    assert [(event["source"], event["line"]) for event in events] == [("stages.incl", 2), ("stages.incl", 10)]
    assert "source_preprocessing_notes" not in viewer.pulseProgramStructure


def test_ppg_nested_subroutine_calls_keep_labels_local(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        'subroutine Skip(any dest)\n{\ngoto dest\n}\n'
        'subroutine Inner(delay width)\n{\nsubr Skip(4)\n99u\n4 width\n}\n'
        'subroutine Outer(delay width)\n{\n4 subr Inner(width)\nlo to 4 times 2\n}\n'
        'subr Outer(10u)\nsubr Outer(20u)\n30u\nexit\n'
    )
    viewer = Preview()
    records = expand_subroutines(program_records(text, tmp_path / "sequence.ppg"))
    viewer.pulseProgramStructure = evaluate_program(records, {}, "sequence.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [event["duration"] for event in events if event["kind"] == "delay"] == pytest.approx(
        [10e-6, 10e-6, 20e-6, 20e-6, 30e-6])


def test_ppg_reports_unset_topspin_subroutine_selector(tmp_path):
    records = program_records('subr <$SUBNAM2>()\n', tmp_path / "sequence")
    with pytest.raises(ValueError, match=r"SUBNAM2.*sequence:1"):
        expand_subroutines(records)


@pytest.mark.parametrize("continuation", [" ", "\\\n    "])
def test_ppg_saved_topspin_macro_newlines_schedule_sequential_events(tmp_path, continuation):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text("##$P= (1..2)\n20 40\n")
    program = tmp_path / "pulseprogram"
    source = (f"#define PREP(a,b) (a ph1):f1 \\n{continuation}10u \\n (b ph2):f2\n"
              "PREP(p1,p2)\n50u\nexit\nph1= 0\nph2= 1\n")
    program.write_text(source)
    source_line = source.splitlines().index("PREP(p1,p2)") + 1
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [event["kind"] for event in events] == ["rf", "delay", "rf", "delay"]
    assert [event["duration"] for event in events] == pytest.approx([20e-6, 10e-6, 40e-6, 50e-6])
    assert [(event["source"], event["line"]) for event in events] == (
        [(program.name, source_line)] * 3 + [(program.name, source_line + 1)]
    )


def test_ppg_macro_newlines_leave_quotes_and_comments_intact(tmp_path):
    text = '"q = symbol\\n" ; literal\\n\n20u \\n 30u ; interleave\\n\n'
    records = program_records(text, tmp_path / "demo.ppg")
    assert [(record["text"], record["line"]) for record in records] == [
        ('"q = symbol\\n" ; literal\\n', 1), ('20u', 2), ('30u ; interleave\\n', 2),
    ]


@pytest.mark.parametrize("origin", ["source", "header", "recorded"])
@pytest.mark.parametrize("continuation", ["", "\\"])
def test_ppg_topspin_joins_wrapped_relations_and_retains_source_lines(tmp_path, origin, continuation):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text("##$CNST= (0..0)\n2\n")
    relation = (f'"if (cnst0 > 1) {{ {continuation}\n'
                f'    d0 = 70u + cn{continuation}\n'
                'st0 * 5u; } else { d0 = 40u; }" ; timing relation\n'
                'd0\nexit\n')
    if origin == "header":
        (tmp_path / "pulseprogram").write_text('#include "timing.incl"\n')
        program = tmp_path / "timing.incl"
    else:
        program = tmp_path / ("pulseprogram" if origin == "source" else "pulseprogram.precomp")
    program.write_text(relation)
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    delay, = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "delay"]
    assert delay["duration"] == pytest.approx(80e-6)
    assert (delay["source"], delay["line"]) == (program.name, 4)


def test_ppg_resolves_topspin_saved_registers_and_fractional_intermediates(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text(
        "##$PULPROG= <demo>\n##$P= (0..2)\n0 20 0\n##$INP= (0..2)\n0 2 0\n"
        "##$IN= (0..2)\n0 0.001 0\n##$CNST= (0..2)\n0 1.5 0\n"
        "##$NS= 2\n##$TD= 8\n##$SW_h= 1000\n"
    )
    (tmp_path / "acqu2s").write_text("##$TD= 10\n##$SW_h= 500\n")
    (tmp_path / "pulseprogram").write_text(
        '"in1 = in1 * cnst1"\n"d1 = in1 + dw"\n"p1 = p1 + inp1"\n'
        'if "td1 == 10 && inf1 > 1m && aq == dw * td" {\n'
        'repeat, d1\n(p1 ph0):f1\nlo to repeat times ns\n}\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [2000, 22] * 2


@pytest.mark.parametrize(("prepare", "dummy", "rf_phases"), [("ze", 2, [180, 270, 0, 90]), ("zd", 0, [0, 90])])
def test_ppg_topspin_go_shows_adc_only_on_real_scans(tmp_path, prepare, dummy, rf_phases):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = f'1 {prepare}\n2 1m\np1 ph1\ngo=2 ph31\nexit\nph1=0 1 2 3\nph31=0 2 0 2\n'
    raw = {"P": "(0..1)\n0 20", "TD": "8", "SW_h": "1000", "DE": "10", "NS": "2", "DS": "2"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "zg"), raw, "zg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [event["programmed_phase_entry"][0] for event in events if event["kind"] == "rf"] == rf_phases
    assert [event["adc_phase"] for event in events if event.get("adc_gate")] == [("ph31", 0), ("ph31", 180)]
    assert [event["adc_gate"] for event in events if event.get("adc_gate")] == pytest.approx([0.004, 0.004])
    assert sum(event.get("topspin_dummy", False) for event in events) == dummy
    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    assert loop["count"] == 2 + dummy
    viewer.ppg_loop_iterations = {loop["selection_key"]: loop["count"] - 1}
    events = viewer.build_full_ppg_schematic_events()
    assert [event["adc_phase"] for event in events if event.get("adc_gate")] == [("ph31", 180)]


def test_ppg_topspin_single_scan_macros_obey_phase_advance(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = 'p1 ph1\ngosc ph1\np1 ph1\ngoscnp ph1\np1 ph1\nexit\nph1=0 1 2 3\n'
    raw = {"P": "(0..1)\n0 20", "TD": "8", "SW_h": "1000", "DE": "10", "NS": "8"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    assert [event["programmed_phase_entry"][0] for event in events if event["kind"] == "rf"] == [0, 90, 90]
    assert [event["adc_phase"] for event in events if event.get("adc_gate")] == [("ph1", 0), ("ph1", 90)]
    assert not any(event["kind"] == "loop" for event in events)


@pytest.mark.parametrize("command", ["go=scan", "gonp=scan", "gosc", "goscnp"])
def test_ppg_topspin_go_uses_the_documented_postscan_delay(tmp_path, command):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = f"zd\nscan, 10u\n{command} ph31\n20u\nexit\nph31=0\n"
    raw = {"NS": "1", "DE": "4", "TD": "5", "DW": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "zg"), raw, "zg", topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(event.get("duration") or 0 for event in events) == pytest.approx((3000 + 10 + 4 + 50 + 1.4 + 20) * 1e-6)


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_recph_latches_each_receiver_across_scans(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ("outer, 1u\n2u recph ph31 recph2 ph30\nscan, 10u\n"
            "(4u adc1 syrec1) (4u adc2 syrec2)\n(aq1) (aq2)\neoscnp2\nrcyc=scan\n"
            "10u ip31\nlo to outer times 2\n4u adc2 ph29\n100u\neoscnp2\nexit\n"
            "ph29=3\nph30=2 1 0\nph31=0 2 1\n")
    raw = {"NS": "3", "TD": "4", "DW": "10", "aq2": "0.00006"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "receiver"), raw, "receiver", topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    if not expand:
        loop = next(event for event in events if event["kind"] == "loop" and event["count"] == 3)
        viewer.ppg_loop_iterations = {loop["selection_key"]: 2}
        events = viewer.build_full_ppg_schematic_events()
    phases = [(event["adc_start"], *event.get("adc_phase", ())) for event in events if event.get("adc_gate")]
    first = [("rx1", "ph31", 0), ("rx2", "ph30", 180)]
    second = [("rx1", "ph31", 90), ("rx2", "ph30", 180)]
    assert phases == (first * 3 + second * 3 if expand else first) + [("rx2", "ph29", 270)]
    settings = [event["receiver_phase_setups"] for event in events if event.get("receiver_phase_setups")]
    assert settings == [((1, "ph31", 0), (2, "ph30", 180))] + (
        [((1, "ph31", 90), (2, "ph30", 180))] if expand else [])


@pytest.mark.parametrize("adc", ["(de adc ph31 syrec) (1u 1u ph30:r):f1", "ACQ_START(ph30,ph31)"])
def test_ppg_topspin_adc_and_rcyc_keep_the_acquisition_wait_single(tmp_path, adc):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (f'ze\n2 1m\np1 ph1\n{adc}\n'
            'aq DWELL_GEN\n100u rcyc=2\nexit\nph1=0 1 2 3\nph31=0 2 0 2\n')
    raw = {"P": "(0..1)\n0 20", "TD": "8", "SW_h": "1000", "DE": "10", "NS": "2", "DS": "2"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "zgadc"), raw, "zgadc")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(event.get("duration") or 0 for event in events) == pytest.approx(0.02352)
    assert [event["duration"] for event in events if event.get("duration_token") == "aq"] == pytest.approx([0.004] * 4)
    gates = [event for event in events if event.get("adc_gate")]
    assert [event["duration"] for event in gates] == [0, 0]
    assert [event["adc_gate"] for event in gates] == pytest.approx([0.004, 0.004])
    assert [event["adc_phase"] for event in gates] == [("ph31", 0), ("ph31", 180)]
    assert sum(event.get("topspin_dummy", False) for event in events) == 2
    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    assert loop["count"] == 4
    viewer.ppg_loop_iterations = {loop["selection_key"]: 3}
    gates = [event for event in viewer.build_full_ppg_schematic_events() if event.get("adc_gate")]
    assert [event["adc_phase"] for event in gates] == [("ph31", 180)]


def test_ppg_topspin_eosc_counts_one_dummy_per_scan_with_multiple_gates(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('ze1\nze2\nrepeat, 1u\nadc1 ph1\naq DWELL_GEN\nadc2 ph1\naq DWELL_GEN\n'
            '100u eoscnp2\n100u eoscnp1\nlo to repeat times 2\nexit\nph1=0 1\n')
    raw = {"TD": "8", "SW_h": "1000", "NS": "2", "DS": "1"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(event.get("topspin_dummy", False) for event in events) == 2
    assert [event["adc_start"] for event in events if event.get("adc_gate")] == ["rx1", "rx2"]


def test_ppg_topspin_receiver_preparation_and_buffers_are_independent(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ("10u zd1\nze2\n10u st2\nsecond, 2u\ngo2=second ph1\ngosc1 ph1\n"
            "10u st02\n10u st\nthird, 2u\ngonp2=third ph1\ngoscnp1 ph1\nexit\nph1=0\n")
    raw = {"NS": "1", "DS": "1", "NBL": "2", "NBL2": "2", "TD": "4", "DW": "10", "DE": "0"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "receiver"), raw, "receiver", topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    acquisitions = [(event["topspin_receiver"], event["adc_memory_buffer"], event["topspin_dummy"])
                    for event in events if event.get("topspin_acquisition")]
    assert acquisitions == [("rx2", 2, True), ("rx2", 2, False), ("rx1", 1, False),
                            ("rx2", 1, True), ("rx2", 1, False), ("rx1", 2, False)]
    assert sum(event.get("duration") or 0 for event in events) == pytest.approx((3048 + 6 * 41.4) * 1e-6)


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_numbered_scan_loop_uses_its_own_dummy_count(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ("ze1\n4u zd2\nfirst, 1u\nadc1 ph1\n(4u adc2 ph1 syrec2)\n150u\neoscnp2\nrcyc1=first\n"
            "exit\nph1=0\n")
    raw = {"NS": "1", "DS": "1", "TD": "4", "DW": "10", "aq2": "0.000060"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "receiver"), raw, "receiver", topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    if not expand:
        loop, = [event for event in events if event["kind"] == "loop"]
        assert loop["count"] == 2
        assert [event["adc_start"] for event in events if event.get("adc_gate")] == ["rx2"]
        viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
        events = viewer.build_full_ppg_schematic_events()
    assert [event["adc_start"] for event in events if event.get("adc_gate")] == (
        ["rx2", "rx1", "rx2"] if expand else ["rx1", "rx2"])


@pytest.mark.parametrize("wait", ["(aq1) (aq2)", "aq2 DWELL_GEN2", "aq2 cpdngs18:f2",
                                  "(aq1 cpdngs17:f1) (aq2 DWELL_GEN2)"])
@pytest.mark.parametrize("start", [
    "ACQ_START1(ph29,ph30) ACQ_START2(ph29,ph31)",
    "(de adc1 ph30 syrec1) (1u 1u ph29:r):f1 (de adc2 ph31 syrec2) (1u 1u ph29:r):f2",
])
def test_ppg_topspin_parallel_receivers_share_one_acquisition_wait(tmp_path, start, wait):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    first, second = tmp_path / "1", tmp_path / "2"
    first.mkdir()
    second.mkdir()
    (first / "acqus").write_text(
        "##$TD= 8\n##$SW_h= 1000\n##$DE= 10\n##$NS= 2\n##$MULEXPNO= (0..1)\n0 2\n"
    )
    (second / "acqus").write_text("##$TD= 24\n##$SW_h= 2000\n")
    (first / "pulseprogram").write_text(
        f'zd\n2 1m\n{start}\n{wait}\neoscnp2\nrcyc=2\nexit\nph30=0 1\nph31=2 3\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(first), None)
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    gates = [event for event in events if event.get("adc_gate")]
    assert [event["adc_start"] for event in gates] == ["rx1", "rx2"] * 2
    assert [event["adc_gate"] for event in gates] == pytest.approx([0.004, 0.006] * 2)
    assert [event["adc_phase"] for event in gates] == [("ph30", 0), ("ph31", 180), ("ph30", 90), ("ph31", 270)]
    wait_token = "aq1, aq2" if wait.startswith("(") else "aq2"
    waits = [event for event in events if event.get("duration_token") == wait_token]
    assert [event["duration"] for event in waits] == pytest.approx([0.006, 0.006])
    if "DWELL_GEN2" in wait or "cpdngs18" in wait:
        expected = ["cpdngs17", "cpdngs18"] if wait.startswith("(") else ["cpdngs18"]
        assert all([control.command for control in event.get("cpd_clock", ())] == expected for event in waits)
    assert sum(event.get("duration") or 0 for event in events) == pytest.approx(0.0170256)
    clock = 0.0
    starts = []
    for event in events:
        if event.get("adc_gate"):
            starts.append(clock)
        clock += event.get("duration") or 0
    assert starts == pytest.approx([0.00401, 0.00401, 0.0110228, 0.0110228])
    (second / "acqus").unlink()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(first), None)
    events = viewer.build_full_ppg_schematic_events()
    missing = [event for event in events if event.get("adc_start") == "rx2"]
    assert len(missing) == 2 and all(event.get("adc_gate") is None for event in missing)
    assert all(event.get("duration") is None for event in events if event.get("duration_token") == wait_token)


def test_ppg_topspin_dwell_delays_use_each_saved_receiver_dataset(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    first, second = tmp_path / "1", tmp_path / "7"
    first.mkdir()
    second.mkdir()
    (first / "acqus").write_text("##$TD= 4\n##$SW_h= 100000\n##$DECIM= 5\n"
                                "##$MULEXPNO= (0..1)\n1 7\n")
    (second / "acqus").write_text("##$TD= 8\n##$DW= 12.5\n##$DWOV= 2.5\n")
    (first / "pulseprogram").write_text(
        "dw1\ndwov1\ndw2\ndwov2\n(dw1 adc1 ph31 syrec1) (dw2 adc2 ph31 syrec2)\naq2\nexit\nph31=0\n")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(first), None)
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    delays = {event["duration_token"]: event["duration"] for event in events if event["kind"] == "delay"}
    assert delays == pytest.approx({"dw1": 5e-6, "dwov1": 1e-6, "dw2": 12.5e-6, "dwov2": 2.5e-6,
                                    "ADC setup": 12.5e-6, "aq2": 100e-6})
    gates = {event["adc_start"]: event["adc_gate"] for event in events if event.get("adc_start")}
    assert gates == pytest.approx({"rx1": 20e-6, "rx2": 100e-6})


def test_ppg_topspin_dwell_receivers_keep_independent_sample_budgets(tmp_path):
    from simview_app.pulse_program.ppg_acquisition import topspin_dwell_windows

    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    program = ("ACQ_START1(ph29,ph30) ACQ_START2(ph29,ph31)\n0u DWELL_HOLD_F2\n"
               "0u START_NEXT_SCAN_F1\n30u\n0u eoscnp1\n0u START_NEXT_SCAN_F2 DWELL_RELEASE_F2\n"
               "15u\n0u DWELL_HOLD_F2\n20u\n0u DWELL_RELEASE_F2\n50u\nexit\nph30=0\nph31=2\n")
    raw = {"DE": "0", "aq1": "0.000020", "aq2": "0.000040"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(program, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    clock = 0.0
    scheduled = []
    for event in viewer.build_full_ppg_schematic_events():
        end = clock + (event.get("duration") or 0)
        scheduled.append((event, clock, end))
        clock = end
    windows = sorted(topspin_dwell_windows(scheduled, viewer.pulseProgramStructure["parameters"]),
                     key=lambda row: row[1])
    assert [(event["adc_start"], round(start * 1e6), round(event["adc_gate"] * 1e6), event["adc_phase"])
            for event, start, _ in windows] == [
        ("rx1", 0, 20, ("ph30", 0)), ("rx2", 30, 15, ("ph31", 180)), ("rx2", 65, 25, None)]


@pytest.mark.parametrize("clause", ["F1QF(id0)", "F1QF(caldel(d0, +in0))"])
def test_ppg_topspin_mc_qf_repeats_fids_and_updates_the_indirect_delay(tmp_path, clause):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = f'ze\n2 1m\nd0\ngo=2 ph31\n1m mc #0 to 2\n{clause}\nexit\nph31=0 2\n'
    raw = {"D": "(0..0)\n0.000005", "IN": "(0..0)\n0.000002", "NS": "2", "TD1": "3",
           "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event["text"] == "d0"] == [5, 5, 7, 7, 9, 9]
    assert [event["adc_phase"] for event in events if event.get("adc_gate")] == [("ph31", 0), ("ph31", 180)] * 3
    viewer.expand_ppg_loops = False
    loops = {event.get("loop_label"): event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop"}
    assert loops["F1"]["count"] == 3 and loops["Scans"]["count"] == 2
    viewer.ppg_loop_iterations = {loops["F1"]["selection_key"]: 2}
    assert [round(event["duration"] * 1e6) for event in viewer.build_full_ppg_schematic_events()
            if event["text"] == "d0"] == [9]


def test_ppg_topspin_mc_f0_keeps_dummy_scans_in_the_first_fid(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = 'ze\n2 1m\ngo=2 ph31\n1m mc #0 to 2 F0(zd)\nexit\nph31=0 2\n'
    raw = {"NS": "2", "DS": "1", "TD0": "3", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(event.get("topspin_dummy", False) for event in events) == 1
    assert [event["adc_phase"] for event in events if event.get("adc_gate")] == [("ph31", 0), ("ph31", 180)] * 3


def test_ppg_topspin_mixed_f0_reuses_the_indirect_fid_position(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('define loopcounter parity\n"parity = 6 / 4"\n"l10 = 0"\nze\n2 1m\nd0\nd9\n'
            'if "l10 % parity == 1" {\n111u\n}\np1 ph1\ngo=2\n'
            '600u mc #0 to 2 F1QF(id0) F0(id9 & iu10 & ip1*2)\nexit\nph1=0\n')
    raw = {"NS": "1", "DS": "1", "TD0": "2", "TD1": "3",
           "D": "(0..9)\n5e-6 @8*(0) 10e-6", "IN": "(0..9)\n2e-6 @8*(0) 3e-6",
           "P": "(1..1)\n20", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(event.get("topspin_dummy", False) for event in events) == 1
    assert [event["adc_fid_index"] for event in events if event.get("adc_gate")] == [0, 0, 1, 1, 2, 2]
    assert sum(event["text"] == "111u" for event in events) == 3
    assert [event["programmed_phase_entry"][0] for event in events if event.get("rf_phase")] == [0, 0, 180, 0, 180, 0, 180]
    delays = [(event["text"], round(event["duration"] * 1e6)) for event in events if event["text"] in {"d0", "d9"}]
    assert delays == list(zip(["d0", "d9"] * 7, [5, 10, 5, 10, 5, 13, 7, 16, 7, 19, 9, 22, 9, 25]))
    viewer.expand_ppg_loops = False
    loops = {event.get("loop_label"): event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop"}
    viewer.ppg_loop_iterations = {loops["F0"]["selection_key"]: 1, loops["F1"]["selection_key"]: 2}
    assert [event["adc_fid_index"] for event in viewer.build_full_ppg_schematic_events() if event.get("adc_gate")] == [2]


def test_ppg_topspin_mc_qf_resets_inner_points_and_obeys_aqseq(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('aqseq 321\nze\n2 1m\nd0\nd1\ngo=2\n1m mc #0 to 2 F1QF(caldel(d0))\n'
            'F2QF(\ncaldel(d1)\n)\nexit\n')
    raw = {"NS": "1", "TD1": "2", "TD2": "3", "D": "(0..1)\n0.000005 0.000010",
           "IN": "(0..1)\n0.000002 0.000003", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    delays = [round(event["duration"] * 1e6) for event in events if event["text"] in {"d0", "d1"}]
    assert delays == [5, 10, 5, 13, 5, 16, 7, 10, 7, 13, 7, 16]


def test_ppg_topspin_reports_an_unsupported_mc_mode(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = "ze\n2 1m\ngo=2\n1m mc #0 to 2 F1PH(ip1, id0)\nexit\n"
    records = program_records(text, tmp_path / "demo")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(records, {"NS": "1"}, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    viewer.build_full_ppg_schematic_events()
    assert "Unsupported mc clause at demo:4" in viewer.execution_status


@pytest.mark.parametrize(("mode", "delays", "phases"), [
    ("2", [5, 6, 7, 8], [0, 90, 0, 90]),
    ("3", [5, 6, 7, 8], [0, 90, 180, 270]),
    ("4", [5, 5, 7, 7], [0, 90, 0, 90]),
    ("5", [5, 5, 7, 7], [0, 90, 180, 270]),
])
@pytest.mark.parametrize("clause", ["F1PH(ip1, id0)", "F1PH(calph(ph1), caldel(d0, +in0))"])
def test_ppg_topspin_mc_phase_sensitive_fids_follow_fnmode(tmp_path, mode, delays, phases, clause):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    first, indirect = tmp_path / "acqus", tmp_path / "acqu2s"
    first.write_text("##$NS= 1\n##$TD= 8\n##$SW_h= 1000\n##$D= (0..0)\n0.000005\n"
                     "##$IN= (0..0)\n0.000002\n##$P= (0..1)\n0 20\n##$DE= 10\n")
    indirect.write_text(f"##$TD= 4\n##$FnMODE= {mode}\n")
    (tmp_path / "pulseprogram").write_text(f'ze\n2 1m\nd0\np1 ph1\ngo=2\n1m mc #0 to 2 {clause}\nexit\nph1=0\n')
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event["text"] == "d0"] == delays
    assert [event["programmed_phase_entry"][0] for event in events if event["kind"] == "rf"] == phases
    per_fid_us = 1000 + 20 + 10 + 4000 + 1.4 + 1000
    assert sum(event.get("duration") or 0 for event in events) == pytest.approx((4 * per_fid_us + sum(delays)) * 1e-6)
    viewer.expand_ppg_loops = False
    loops = {event.get("loop_label"): event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop"}
    viewer.ppg_loop_iterations = {loop["selection_key"]: loop["count"] - 1 for loop in loops.values() if "selection_key" in loop}
    events = viewer.build_full_ppg_schematic_events()
    assert [event["programmed_phase_entry"][0] for event in events if event["kind"] == "rf"] == phases[-1:]


@pytest.mark.parametrize("gradient_duration, expected_duration", [
    ("p1", 20e-6), ("10mp", 10e-3), ("p1*3.33", 66.6e-6), ("gradPulse*3.33", 66.6e-6),
])
def test_ppg_topspin_mc_echo_antiecho_renders_counter_delay_and_gradient(tmp_path, gradient_duration, expected_duration):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text(
        "##$NS= 1\n##$TD= 8\n##$SW_h= 1000\n##$DE= 10\n##$D= (0..0)\n0.000005\n"
        "##$IN= (0..0)\n0.000002\n##$P= (0..1)\n0 20\n##$L= (0..0)\n0\n"
        "##$GPX= (0..0)\n0\n##$GPY= (0..0)\n0\n##$GPZ= (0..0)\n40\n##$GPNAM= (0..0)\n<tiny>\n"
    )
    (tmp_path / "acqu2s").write_text("##$TD= 4\n##$FnMODE= 6\n")
    library = tmp_path / "lists" / "gp"
    library.mkdir(parents=True)
    (library / "EA").write_text("##NPOINTS=2\n##XYDATA= (X++(Y..Y))\n1\n-1\n##END=\n")
    (library / "tiny").write_text("##NPOINTS=3\n##XYDATA= (X++(Y..Y))\n0\n1\n0\n##END=\n")
    (tmp_path / "pulseprogram").write_text(
        'define list<gradient> EA=<EA>\ndefine pulse gradPulse\n"gradPulse = 20u"\n'
        f'ze\n2 1m\nd0\n{gradient_duration}:gp0*EA\n'
        'if "l0 == 1" {\n111u\n}\ngo=2 ph31\n'
        '1m mc #0 to 2 F1EA(calgrad(EA) & calclc(l0, 1), caldel(d0, +in0) & calph(ph31, +180))\n'
        'exit\nph31=0\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event["text"] == "d0"] == [5, 5, 7, 7]
    assert [event["adc_phase"] for event in events if event.get("adc_gate")] == [("ph31", 0)] * 2 + [("ph31", 180)] * 2
    assert sum(event["text"] == "111u" for event in events) == 2
    gradients = [event for event in events if event["kind"] == "gradient"]
    assert [event["gradient_list_indices"]["EA"] for event in gradients] == [0, 1, 0, 1]
    assert [event["compiled_gradient_samples"][2, 1] for event in gradients] == [40, -40, 40, -40]
    assert [event["duration"] for event in gradients] == pytest.approx([expected_duration] * 4)
    viewer.expand_ppg_loops = False
    loops = {event.get("loop_label"): event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop"}
    viewer.ppg_loop_iterations = {loops["Echo / antiecho"]["selection_key"]: 1, loops["F1"]["selection_key"]: 1}
    gradient, = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    assert gradient["compiled_gradient_samples"][2, 1] == -40


@pytest.mark.parametrize("topspin, expected", [
    (False, [2 ** -.5, 1, 2 ** -.5, 0]), (True, [0, 3 ** .5 / 2, 3 ** .5 / 2, 0]),
])
def test_ppg_named_gradient_functions_and_tables(tmp_path, topspin, expected):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    (tmp_path / "tiny").write_text("##NPOINTS=4\n##XYDATA= (X++(Y..Y))\n1\n1\n1\n1\n##END=\n")
    text = ("define list<grad_scalar, 2> step\n"
            "define list<grad_shape, 4> sinp\n"
            "define list<grad_shape> gsh1 = <tiny>\n"
            "1, 100u grad_shape{gsh1()*step*30, sinp()*20, 0}\nstep.inc\nlo to 1 times 2\nexit\n")
    records = program_records(text, tmp_path / "program")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(records, {}, "program", gradient_directories=(tmp_path,), topspin=topspin)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    gradients = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    assert [event["compiled_gradient_samples"][0].tolist() for event in gradients] == [[0] * 4, [30] * 4]
    for event in gradients:
        assert event["compiled_gradient_samples"][1] == pytest.approx([20 * sample for sample in expected], abs=1e-12)
    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    gradient, = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    assert gradient["compiled_gradient_samples"][0].tolist() == [30] * 4


@pytest.mark.parametrize(("topspin", "name", "edge"), [(False, "gauss5", .05), (True, "gauss2.5", .025)])
def test_ppg_documented_gaussian_gradient_shape(tmp_path, topspin, name, edge):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    program = f"define list<grad_shape, 5> {name}\n100u grad_shape{{0, 0, 80*{name}()}}\n"
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(program, tmp_path / "program"),
                                                    {}, "program", topspin=topspin)
    event, = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    assert event["compiled_gradient_samples"][2] == pytest.approx(
        [80 * edge, 80 * edge ** .25, 80, 80 * edge ** .25, 80 * edge])


def test_ppg_topspin_legacy_gradient_list_pointer_commands(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    (tmp_path / "tiny").write_text("##NPOINTS=2\n##XYDATA= (X++(Y..Y))\n1\n1\n##END=\n")
    text = ("define list<grad_scalar> EA = {1, -0.5, 0.25}\n"
            "1, 10up:gp0*EA\n5u igrad EA\nlo to 1 times 3\n"
            "2u zgrad EA\n10up:gp0*EA\nexit\n")
    raw = {"GPNAM": "(0..0)\n<tiny>", "GPX": "(0..0)\n0", "GPY": "(0..0)\n0", "GPZ": "(0..0)\n40"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "program"),
                                                    raw, "program", gradient_directories=(tmp_path,), topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [event["compiled_gradient_samples"][2, 0] for event in events if event["kind"] == "gradient"] == [40, -20, 10, 40]
    assert sum(event["duration"] for event in events) == pytest.approx(57e-6)
    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    assert [event["compiled_gradient_samples"][2, 0] for event in viewer.build_full_ppg_schematic_events()
            if event["kind"] == "gradient"] == [-20, 40]


@pytest.mark.parametrize(("function", "four", "two"), [
    ("sin", [0, 2 ** -.5, 1, 2 ** -.5], [0, 1]),
    ("gauss2.5", [.025, .025 ** (1 / 9), .025 ** (1 / 9), .025], [.025, .025]),
])
def test_ppg_topspin_inline_gradient_function_uses_current_list_entry(tmp_path, function, four, two):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    (tmp_path / "tiny").write_text("##NPOINTS=2\n##XYDATA= (X++(Y..Y))\n0.5\n1\n##END=\n")
    text = (f"1, 10up:gp0*{function}(4)*cnst0\n10up:gp0*{function}(2)\n"
            f"igrad {function}\nlo to 1 times 4\nexit\n")
    raw = {"GPNAM": "(0..0)\n<tiny>", "GPX": "(0..0)\n0", "GPY": "(0..0)\n0", "GPZ": "(0..0)\n40",
           "CNST": "(0..0)\n0.5"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "program"),
                                                    raw, "program", gradient_directories=(tmp_path,), topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    gradients = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    assert [event["compiled_gradient_samples"][2, -1] for event in gradients] == pytest.approx(
        [amplitude for index, value in enumerate(four) for amplitude in (20 * value, 40 * two[index % 2])])
    assert gradients[4]["compiled_gradient_samples"][2] == pytest.approx([10 * four[2], 20 * four[2]])
    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 2}
    gradients = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    assert [event["compiled_gradient_samples"][2, -1] for event in gradients] == pytest.approx([20 * four[2], 40 * two[0]])


def test_ppg_legacy_gradient_axes_accept_sized_waveforms_and_constants(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("10u gc_control\n{\n"
            "EpiD5 grad{(0)-EpiShape2(100,EpiShape2Size) | (0) | (3.125)}\n"
            "EpiD5 grad{(0) | (0) | (0)}\n}\n200u\nexit\n")
    raw = {"EpiD5": "0.00006", "EpiShape2Size": "3", "EpiShape2": "( 4 )\n0 0.25 1 77"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "epiNav.mod"), raw, "epiNav.mod")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    shaped, off = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    assert shaped["gcon_control"] == off["gcon_control"]
    assert shaped["duration"] == off["duration"] == pytest.approx(60e-6)
    assert shaped["compiled_gradient_samples"].tolist() == [[0, -25, -100], [0, 0, 0], [3.125] * 3]
    assert off["compiled_gradient_samples"].tolist() == [[0]] * 3


@pytest.mark.parametrize("prefix_navigator", [False, True])
def test_collapsed_parallel_gradient_loop_keeps_brace_and_leaves_adc_on_the_main_clock(tmp_path, prefix_navigator):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ('define loopcounter dummy = {$PVM_DummyScans}\n'
            'again, 0u gc_control\n{\nloop Echos\n{\n10u grad_ramp{1, 0, 0}\n}\n}\n'
            '10u\n30u dwgen_job0\n"dummy=dummy-1"\nif "dummy>=0"\n{\n0u times.res\ngoto again\n}\nexit\n')
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "epi.mod"),
        {"Echos": "3", "PVM_DummyScans": "1", "PVM_EpiPrefixNavYes": "Yes" if prefix_navigator else "No"},
        "epi.mod")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    gradients = [event for event in events if event["kind"] == "gradient"]
    receivers = [event for event in events if "dwgen_job0" in event["text"]]
    loops = [event for event in events if event["kind"] == "loop" and event["count_token"] == "Echos"]
    assert len(gradients) == (6 if prefix_navigator else 2)
    assert len(receivers) == len(loops) == 2
    assert all("gcon_control" in event for event in gradients)
    assert all("gcon_control" not in event for event in receivers)
    assert [event.get("pv_dummy_scan", False) for event in receivers] == [True, False]
    assert all(event["text"] == "loop Echos" and event["count"] == 3 for event in loops)
    assert all(event["unfolded"] == prefix_navigator for event in loops)


def test_ppg_topspin_legacy_phase_ramp_follows_indirect_loop(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("3, 10m\n2, 5u grad{ (0)+r3d(5.057) | (0)+r2d(5.057) | (3.112) }\n"
            "5m igrad r2d\nlo to 2 times td1\n5m zgrad r2d\n5m igrad r3d\nlo to 3 times td2\nexit\n")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "imgegp3d"),
                                                    {"TD1": "4", "TD2": "2"}, "imgegp3d", topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    gradients = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    samples = [event["compiled_gradient_samples"][:, 0].tolist() for event in gradients]
    assert samples == [[x, y, 3.112] for x in (-5.057, 0) for y in (-5.057, -2.5285, 0, 2.5285)]


@pytest.mark.parametrize("command", ["shim_ramp<dsramp>", "grad_ramp<shims,dsramp>"])
def test_ppg_dynamic_shim_ramps_select_the_current_coil_vector(tmp_path, command):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("define delay dsramp = {$PVM_DynamicShimRisetime}\n"
            '"dsramp = dsramp * 2e-3"\n'
            "define delay dshimdur = {$PVM_DynamicShimEventDuration}\n"
            '"dshimdur = dshimdur * 1e-3"\n'
            "define list<shim_vector> dynamicShim = {$PVM_DynamicShim}\n"
            f"slice, dshimdur {command} {{ dynamicShim[] }}\n"
            "100u grad_ramp<magnet_coord>{20, 0, 0}\n"
            "0u dynamicShim.inc\nlo to slice times 3\nexit\n")
    raw = {"PVM_DynamicShimRisetime": "0.1", "PVM_DynamicShimEventDuration": "0.3",
           "PVM_DynamicShim": "( 2, 4 )\n0 0.1 -0.5 0.6 1 -0.8 -0.2 0.3"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "DynamicShim.mod"),
                                                    raw, "DynamicShim.mod")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    shims = [event for event in events if "shim_vector" in event]
    assert [event["shim_vector"] for event in shims] == [
        [0, .1, -.5, .6], [1, -.8, -.2, .3], [0, .1, -.5, .6]]
    assert [event["duration"] for event in shims] == pytest.approx([300e-6] * 3)
    assert [event["shim_ramp_duration"] for event in shims] == pytest.approx([200e-6] * 3)
    assert [event["gradient_components"] for event in events if event["kind"] == "gradient"] == [("20", "0", "0")] * 3

    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    shim, = [event for event in viewer.build_full_ppg_schematic_events() if "shim_vector" in event]
    assert shim["shim_vector"] == [1, -.8, -.2, .3]


def test_ppg_gradient_shape_duration_relation_updates_each_iteration(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ('"shapeTime = 10u"\n1,\n"shapeTime += 10u"\n'
            '100u grad_shape<shapeTime>{0,0,10}\nlo to 1 times 2\n')
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "program"), {}, "program")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [event["gradient_shape_duration"] for event in events if event["kind"] == "gradient"] == pytest.approx([20e-6, 30e-6])
    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    event, = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    assert event["gradient_shape_duration"] == pytest.approx(30e-6)


@pytest.mark.parametrize("qualifier, expected", [
    ("magnet_coord", [[[10, 40], [5, 20], [0, 0]], [[0, 0], [-10, -40], [2.5, 10]]]),
    ("rps_coord", [[[5, 20], [0, 0], [-10, -40]], [[-10, -40], [-2.5, -10], [0, 0]]]),
])
@pytest.mark.parametrize("declaration", ["define list<grad_vector> vec = {$GradVec}", "define list<grad_vector> vec"])
def test_ppg_applies_sampled_shape_to_selected_gradient_vector(tmp_path, qualifier, expected, declaration):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (f'{declaration}\n'
            f'shot, 100u grad_shape<{qualifier}>{{g0 * GradShape1() * vec[]}}\n'
            'vec.inc\nlo to shot times 3\n')
    parameter = "GradVec" if "$GradVec" in declaration else "vec"
    raw = {parameter: "( 2, 3 )\n1 0.5 0 0 -1 0.25", "GradShape1": "( 2 )\n0.25 1",
           "ACQ_gradient_amplitude": "( 1 )\n40", "ACQ_GradientMatrix": "( 1, 3, 3 )\n0 0 -1 1 0 0 0 -1 0"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "program"), raw, "program")
    viewer.pulseProgramStructure["execute_counted_loops"] = True

    def waveforms():
        return [event["compiled_gradient_samples"].tolist() for event in viewer.build_full_ppg_schematic_events()
                if event["kind"] == "gradient"]

    viewer.expand_ppg_loops = True
    assert waveforms() == [*expected, expected[0]]
    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    assert waveforms() == expected[1:]


def test_ppg_multiline_inline_gradient_vectors(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("define list<grad_vector> fovSat = { 10, 20, 30,\n0, 0, 50,\n50, 20, 0.32 }\n"
            "1, 100u grad_ramp{fovSat[]}\nfovSat.inc\nlo to 1 times 3\n")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "program"), {}, "program")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    gradients = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    actual = [[viewer.resolve_ppg_gradient_component("fovSat[]", axis, list_indices=event["gradient_list_indices"])
               for axis in range(3)] for event in gradients]
    assert actual == [[10, 20, 30], [0, 0, 50], [50, 20, .32]]


@pytest.mark.parametrize("library_name", ["gp", "gp.dexam", "gp.dimag", "gp.dsolids"])
def test_ppg_topspin_recalculates_shaped_and_rectangular_gradient_amplitudes(tmp_path, library_name):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text(
        "##$GPX= (2..2)\n0\n##$GPY= (2..2)\n0\n##$GPZ= (2..2)\n7\n##$GPNAM= (2..2)\n<tiny>\n"
        "##$CNST= (23..23)\n2.5\n##$L= (2..2)\n4\n"
    )
    library = tmp_path / "lists" / library_name
    library.mkdir(parents=True)
    (library / "tiny").write_text("##NPOINTS=3\n##XYDATA= (X++(Y..Y))\n0\n1\n0\n##END=\n")
    (tmp_path / "pulseprogram").write_text(
        '"gpz2=cnst23*l2"\n1 100up:gp2\n"gpz2 += 2.5"\n100u gron2\n100u groff\nlo to 1 times 3\n100up:gp2\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)

    def levels(events):
        return [(event["gradient_command"], event["compiled_gradient_samples"][2, 1]
                 if event["gradient_command"] == "grad_shape" else event["programmed_gradient_targets"][2, 0])
                for event in events if event["kind"] == "gradient" and event["gradient_command"] != "grad_off"]

    viewer.expand_ppg_loops = True
    assert levels(viewer.build_full_ppg_schematic_events()) == [
        ("grad_shape", 10), ("grad_ramp", 12.5), ("grad_shape", 12.5), ("grad_ramp", 15),
        ("grad_shape", 15), ("grad_ramp", 17.5), ("grad_shape", 17.5),
    ]
    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 2}
    assert levels(viewer.build_full_ppg_schematic_events()) == [
        ("grad_shape", 15), ("grad_ramp", 17.5), ("grad_shape", 17.5),
    ]


def test_ppg_topspin_reads_saved_rf_shapes_from_experiment_and_imported_libraries(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    experiment = tmp_path / "experiment"
    local_shapes = experiment / "lists/wave.tomo"
    local_shapes.mkdir(parents=True)
    (experiment / "acqus").write_text("##$P= (1..1)\n20\n##$SPNAM= (2..2)\n<local>\n##$SPNAM4= <shared>\n")
    (experiment / "pulseprogram").write_text("(p1:sp2 ph1):f1\n(p1:sp4 ph1):f1\nexit\nph1=0\n")
    (local_shapes / "local").write_text("##XYPOINTS=(XY..XY)\n50, 90\n100, 180\n##END=\n")
    imported = tmp_path / "imported"
    programs = imported / "pp"
    programs.mkdir(parents=True)
    (imported / "wave.hwt").mkdir()
    (imported / "wave.hwt/shared").write_text("##XYPOINTS=(XY..XY)\n20, 45\n100, 90\n##END=\n")
    (imported / "wave.hwt/local").write_text("##XYPOINTS=(XY..XY)\n20, 45\n100, 90\n##END=\n")
    viewer = Preview()
    structure = viewer.pulseProgramStructure = read_pulse_program_structure(
        str(experiment), None, topspin_include_directories=(programs,))
    pulses = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "rf"]
    assert [pulse["rf_shape"] for pulse in pulses] == ["sp2", "sp4"]
    shapes = [compiled_rf_shape(pulse, structure) for pulse in pulses]
    assert all(shapes)
    assert [shape["amplitude"].tolist() for _, shape in shapes] == [[.5, 1.], [.2, 1.]]
    assert [shape["phase"].tolist() for _, shape in shapes] == [[90., 180.], [45., 90.]]
    assert [pulse["duration"] for pulse in pulses] == pytest.approx([20e-6, 20e-6])


@pytest.mark.parametrize("order", ["312", "321"])
def test_ppg_topspin_mc_nests_two_phase_sensitive_dimensions(tmp_path, order):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (f'aqseq {order}\nze\n2 1m\nd0\nd1\np1 ph1\np2:f2 ph2\ngo=2\n600u mc #0 to 2\n'
            'F1PH(calph(ph1), caldel(d0))\nF2PH(rd0 & ip2, id1)\nexit\nph1=0\nph2=0\n')
    raw = {"NS": "1", "TD1": "4", "TD2": "4", "FnMODE1": "5", "FnMODE2": "5",
           "D": "(0..1)\n0.000005 0.000010", "IN": "(0..1)\n0.000002 0.000003",
           "P": "(0..2)\n0 20 20", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    points = [(fast, slow) if order == "312" else (slow, fast) for slow in range(4) for fast in range(4)]
    for axis, name in enumerate(("ph1", "ph2")):
        assert [event["programmed_phase_entry"][0] for event in events if event.get("rf_phase") == name] == [
            point[axis] * 90 for point in points]
    delays = [round(event["duration"] * 1e6) for event in events if event["text"] in {"d0", "d1"}]
    assert delays == [value for first, second in points for value in (5 + 2 * (first // 2), 10 + 3 * (second // 2))]
    per_fid_us = 1000 + 20 + 20 + 10 + 4000 + 1.4
    assert sum(event.get("duration") or 0 for event in events) == pytest.approx((3600 + 16 * per_fid_us + sum(delays)) * 1e-6)
    viewer.expand_ppg_loops = False
    loops = {event.get("loop_label"): event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop"}
    selected = ("F1", "F1 quadrature", "F2", "F2 quadrature")
    assert set(selected).issubset(loops)
    viewer.ppg_loop_iterations = {loops[name]["selection_key"]: 1 for name in selected}
    events = viewer.build_full_ppg_schematic_events()
    assert [event["programmed_phase_entry"][0] for event in events if event.get("rf_phase")] == [270, 270]


def test_ppg_topspin_mc_combines_qf_and_echo_antiecho_points(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('"l0 = 0"\n"l11 = 2"\nze\n2 1m\nd0\n'
            'if "l0 == 1" {\n111u\n}\necho, 1u\nlo to echo times l11\ngo=2\n'
            '600u mc #0 to 2 F1QF(calclc(l11, 1)) F2EA(calclc(l0, 1), caldel(d0))\nexit\n')
    raw = {"NS": "1", "TD1": "2", "TD2": "4", "FnMODE2": "6", "D": "(0..0)\n0.000005",
           "IN": "(0..0)\n0.000002", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(event.get("adc_gate") is not None for event in events) == 8
    assert sum(event["text"] == "111u" for event in events) == 4
    assert sum(event["text"] == "echo, 1u" for event in events) == 20
    assert [round(event["duration"] * 1e6) for event in events if event["text"] == "d0"] == [5] * 4 + [7] * 4


def test_ppg_topspin_interleaves_inside_the_indirect_point(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('ze\n2 1m\nd0\np1 ph3\np2 ph13\np3 ph4\ngo=2\n'
            '600u mc #0 to 2 F1I(ip3*2, 2, ip13*2, l13)\n'
            'F1PH(ip4, id0)\nexit\nph3=0\nph13=0\nph4=0\n')
    raw = {"NS": "1", "TD1": "16", "FnMODE1": "5", "L": "(13..13)\n2",
           "D": "(0..0)\n0.000005", "IN": "(0..0)\n0.000002",
           "P": "(1..3)\n20 20 20", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(bool(event.get("adc_gate")) for event in events) == 16
    assert [round(event["duration"] * 1e6) for event in events if event["text"] == "d0"] == [5] * 8 + [7] * 8
    assert [event["programmed_phase_entry"][0] for event in events if event.get("rf_phase") == "ph3"] == [0, 180] * 8
    assert [event["programmed_phase_entry"][0] for event in events if event.get("rf_phase") == "ph13"] == [0, 0, 180, 180] * 4
    assert [event["programmed_phase_entry"][0] for event in events if event.get("rf_phase") == "ph4"] == [
        phase for phase in (0, 90, 180, 270) for _ in range(4)]
    viewer.expand_ppg_loops = False
    loops = {event.get("loop_label"): event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop"}
    selected = ("F1 interleave 1", "F1 interleave 2", "Quadrature", "F1")
    assert set(selected).issubset(loops)
    viewer.ppg_loop_iterations = {loops[name]["selection_key"]: 1 for name in selected}
    events = viewer.build_full_ppg_schematic_events()
    assert [event["programmed_phase_entry"][0] for event in events if event.get("rf_phase")] == [180, 180, 270]


@pytest.mark.parametrize("sampling", ["1", "2", "nus-reversed"])
@pytest.mark.parametrize("tppi", [False, True])
def test_ppg_topspin_advanced_sampling_groups_quadrature_at_each_point(tmp_path, sampling, tppi):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    sparse = sampling != "1"
    (tmp_path / "acqus").write_text(
        f"##$FnTYPE= {2 if sparse else 1}\n##$NS= 1\n##$TD= 8\n##$SW_h= 1000\n"
        "##$DE= 10\n##$D= (0..1)\n5e-6 10e-6\n##$IN= (0..1)\n2e-6 3e-6\n##$P= (1..2)\n20 20\n")
    for axis in (2, 3):
        (tmp_path / f"acqu{axis}s").write_text(f"##$TD= 4\n##$NusTD= 8\n##$FnMODE= {3 if axis == 2 and tppi else 4}\n")
    reverse = sampling != "2"
    if sparse:
        (tmp_path / "nuslist").write_text("1 2\n3 0\n0 1\n" if reverse else "2 1\n0 3\n1 0\n")
    order = "aqseq 312\n" if reverse else ""
    (tmp_path / "pulseprogram").write_text(
        order + "ze\n2 1m\nd0\nd1\np1 ph1\np2 ph2\ngo=2\n600u mc #0 to 2\n"
        "F1PH(calph(ph1), caldel(d0))\nF2PH(calphptr(ph2), caldel(d1))\nexit\nph1=0\nph2=0 1\n")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    points = [(1, 2), (3, 0), (0, 1)] if sparse else [(0, 0), (1, 0), (0, 1), (1, 1)]
    events = viewer.build_full_ppg_schematic_events()
    assert sum(bool(event.get("adc_gate")) for event in events) == 4 * len(points)
    delays = [round(event["duration"] * 1e6) for event in events if event["text"] in {"d0", "d1"}]
    phases = [(0, 0), (90, 0), (0, 90), (90, 90)] if reverse else [(0, 0), (0, 90), (90, 0), (90, 90)]
    assert delays == [value for first, second in points for phase_a, _ in phases
                      for value in (5 + 2 * first + (phase_a // 90 if tppi else 0), 10 + 3 * second)]
    assert [event["programmed_phase_entry"][0] for event in events if event.get("rf_phase")] == [
        phase for first, _ in points for phase_a, phase_b in phases
        for phase in ((phase_a + 180 * first if tppi else phase_a) % 360, phase_b)]
    if sparse:
        viewer.expand_ppg_loops = False
        loop = next(event for event in viewer.build_full_ppg_schematic_events() if event.get("loop_label") == "NUS points")
        viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
        assert [round(event["duration"] * 1e6) for event in viewer.build_full_ppg_schematic_events()
                if event["text"] in {"d0", "d1"}] == [11, 10]
        (tmp_path / "nuslist").write_text("4 4\n")
        viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
        viewer.build_full_ppg_schematic_events()
        assert "NUS coordinate outside" in viewer.execution_status
        (tmp_path / "nuslist").unlink()
        viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
        viewer.build_full_ppg_schematic_events()
        assert "Missing or invalid NUS schedule" in viewer.execution_status
        acqus = tmp_path / "acqus"
        acqus.write_text(acqus.read_text() + "##$NUSLIST= <test-coordinates>\n")
        list_folder = tmp_path / "lists" / "vc"
        list_folder.mkdir(parents=True)
        (list_folder / "test-coordinates").write_text("1 0\n" if reverse else "0 1\n")
        viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
        viewer.expand_ppg_loops = True
        assert sum(bool(event.get("adc_gate")) for event in viewer.build_full_ppg_schematic_events()) == 4


@pytest.mark.parametrize(("angles", "total", "expected"), [
    ((30,), 12, [[5, 10], [10, 10 + 20 * 3 ** .5 / 2], [15, 10 + 40 * 3 ** .5 / 2]]),
    ((90,), 6, [[5, 10], [15, 10], [25, 10]]),
    ((0,), 6, [[5, 10], [5, 30], [5, 50]]),
    ((45, 30), 24, [[5, 10, 15], [10, 10 + 20 * (3 / 8) ** .5, 15 + 30 * (3 / 8) ** .5],
                    [15, 10 + 40 * (3 / 8) ** .5, 15 + 60 * (3 / 8) ** .5]]),
    ((45, 45, 45, 45), 96, [[5, 10, 15, 20, 25], [5 + 10 / 2 ** .5, 20, 15 + 30 / 8 ** .5, 30, 37.5],
                           [5 + 20 / 2 ** .5, 30, 15 + 60 / 8 ** .5, 40, 50]]),
])
def test_ppg_topspin_saved_projection_scales_simultaneous_delays(tmp_path, angles, total, expected):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    dimension = len(angles) + 1
    (tmp_path / "acqus").write_text(
        "##$FnTYPE= 3\n##$NS= 1\n##$TD= 8\n##$SW_h= 1000\n##$DE= 10\n"
        "##$D= (0..4)\n5e-6 10e-6 15e-6 20e-6 25e-6\n##$IN= (0..4)\n10e-6 20e-6 30e-6 40e-6 50e-6\n"
        "##$P= (1..5)\n20 20 20 20 20\n")
    for axis in range(1, dimension + 1):
        angle = f"##$ProjAngle= {angles[dimension - axis]}\n" if axis > 1 else ""
        (tmp_path / f"acqu{axis + 1}s").write_text(f"##$TD= {total if axis == dimension else 1}\n##$FnMODE= 4\n{angle}")
    body = "".join(f"d{axis - 1}\np{axis} ph{axis}\n" for axis in range(1, dimension + 1))
    clauses = "".join(f"F{axis}PH(calph(ph{axis}), caldel(d{axis - 1}))\n" for axis in range(1, dimension + 1))
    phases = "".join(f"ph{axis}=0\n" for axis in range(1, dimension + 1))
    (tmp_path / "pulseprogram").write_text(f"ze\n2 1m\n{body}go=2\n600u mc #0 to 2\n{clauses}exit\n{phases}")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(bool(event.get("adc_gate")) for event in events) == total
    pairs = total // len(expected)
    delay_names = {f"d{axis}" for axis in range(dimension)}
    assert [event["duration"] * 1e6 for event in events if event["text"] in delay_names] == pytest.approx(
        [delay for point in expected for _ in range(pairs) for delay in point])
    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event.get("loop_label") == "Projection points")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 2}
    actual = [event["duration"] * 1e6 for event in viewer.build_full_ppg_schematic_events() if event["text"] in delay_names]
    assert actual == pytest.approx(expected[2])


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_mc_calculated_pointers_control_lists_and_phase(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('define list<delay> levels = {$DelayTable}\n'
            'define list<frequency> offsets = {$FrequencyTable}\n'
            'define list<loopcounter> repeats = {1, 2, 3}\n'
            'ze\n2 1m\nlevels levels.inc\nlevels\n1u offsets:f1\np1 ph1\n'
            'echo, 111u\nlo to echo times repeats\ngo=2\n'
            '600u mc #0 to 2 F1QF(calclist(levels, -1) & calclist(repeats) & '
            'calclist(offsets, max(1, 2)) & calphptr(ph1, -1))\n'
            'exit\nph1=0 1 2 3\n')
    raw = {"NS": "1", "TD1": "4", "TD": "8", "SW_h": "1000", "DE": "10",
           "DelayTable": "(0..2)\n5e-6 10e-6 20e-6", "FrequencyTable": "(0..2)\n10 20 30", "P": "(1..1)\n20"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    if not expand:
        loops = {event.get("loop_label"): event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop"}
        viewer.ppg_loop_iterations = {loops["F1"]["selection_key"]: 2}
    events = viewer.build_full_ppg_schematic_events()
    phases = [event["programmed_phase_entry"][0] for event in events if event.get("rf_phase")]
    delays = [round(event["duration"] * 1e6) for event in events if event["text"].startswith("levels")]
    frequencies = [offset[3] for event in events for offset in event.get("frequency_offsets", ())]
    if expand:
        assert phases == [0, 270, 180, 90]
        assert delays == [5, 10, 20, 5, 10, 20, 5, 10]
        assert frequencies == [10, 30, 20, 10]
        assert sum(event["text"] == "echo, 111u" for event in events) == 7
    else:
        assert phases == [180]
        assert delays == [10, 20]
        assert frequencies == [20]
        assert next(event["count"] for event in events if event.get("target") == "echo") == 3


def test_ppg_topspin_sums_live_phase_tables_and_numeric_offsets(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('ze\n2 1m\n(p1 ph1+ph2)\np2:f2 ph1 + ph2 + 22.5\ngo=2\n'
            '600u mc #0 to 2 F1PH(calph(ph1), calph(ph2))\nexit\nph1=3\nph2=0\n')
    raw = {"NS": "1", "TD1": "4", "FnMODE1": "4", "TD": "8", "SW_h": "1000", "DE": "10",
           "P": "(1..2)\n20 25"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    pulses = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "rf"]
    assert [event["rf_channel"] for event in pulses] == [1, 2] * 4
    assert [event["programmed_phase_entry"][0] for event in pulses] == [270, 292.5, 0, 22.5, 0, 22.5, 90, 112.5]


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_explicit_writes_follow_dataset_and_file_pointers(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('ze\nrepeat, 0u\n2 1m\ngo=2 ph31\n600u wr ## if ## zd\n'
            '0u ifp\nlo to repeat times 4\n0u rfp\n0u df #0\nwr #0\n'
            '0u rf #1 3\n0u wr #1\n0u rf #0\n0u wr #0\nexit\nph31=0 2\n')
    raw = {"NS": "1", "DS": "1", "NBL": "2", "MULEXPNO": "(0..15)\n7 11 @14*(0)",
           "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    if not expand:
        loop = next(event for event in viewer.build_full_ppg_schematic_events() if event.get("target") == "repeat")
        viewer.ppg_loop_iterations = {loop["selection_key"]: 2}
    events = viewer.build_full_ppg_schematic_events()
    writes = [write for event in events for write in event.get("topspin_file_writes", ())]
    assert [(write.slot, write.expno, write.first_fid, write.fid_count) for write in writes] == (
        ([(0, 7, 0, 2), (1, 11, 0, 2), (0, 7, 2, 2), (1, 11, 2, 2)] if expand else [(0, 7, 2, 2)])
        + [(0, 7, 2, 2), (1, 11, 6, 2), (0, 7, 0, 2)])
    reference = next(event for event in events if "wr ##" in event["text"])
    assert reference["duration"] == pytest.approx(600e-6)


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_selects_memory_buffers_and_runs_dummy_scans_per_buffer(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('ze\nbuffer, 10u\n2 1m\ngo=2 ph31\n20u st\nlo to buffer times nbl\n'
            '20u st\n20u st0\ngosc ph31\n600u wr #0\nexit\nph31=0 2\n')
    raw = {"NS": "1", "DS": "1", "NBL": "2", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    if not expand:
        loops = {event.get("loop_label") or event.get("target"): event
                 for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop"}
        viewer.ppg_loop_iterations = {loops["buffer"]["selection_key"]: 1, loops["Scans"]["selection_key"]: 1}
    events = viewer.build_full_ppg_schematic_events()
    acquisitions = [(event["adc_memory_buffer"], event["topspin_dummy"])
                    for event in events if event.get("topspin_acquisition")]
    assert acquisitions == ([(1, True), (1, False), (2, True), (2, False), (1, False)]
                            if expand else [(2, False), (1, False)])
    write, = [write for event in events for write in event.get("topspin_file_writes", ())]
    assert (write.first_fid, write.fid_count) == (0, 2)


def test_ppg_topspin_numbered_writes_use_the_receivers_saved_buffer_size(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    first, second = tmp_path / "1", tmp_path / "8"
    first.mkdir()
    second.mkdir()
    (first / "acqus").write_text("##$NBL= 2\n##$TD= 4\n##$DW= 10\n##$MULEXPNO= (0..1)\n1 8\n")
    (second / "acqus").write_text("##$NBL= 3\n##$TD= 4\n##$DW= 10\n")
    (first / "pulseprogram").write_text(
        "ze1\nze2\ngosc1 ph1\ngoscnp2 ph1\n30m wr1 #0 if1 #0 zd1\n30m wr2 #1 if2 #1 zd2\n"
        "30m wr 2 #1\n30m wr #0\nexit\nph1=0\n")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(first), None)
    viewer.expand_ppg_loops = True
    writes = [write for event in viewer.build_full_ppg_schematic_events() for write in event.get("topspin_file_writes", ())]
    assert [(write.receiver, write.expno, write.first_fid, write.fid_count) for write in writes] == [
        (1, 1, 0, 2), (2, 8, 0, 3), (2, 8, 3, 3), (1, 1, 2, 2),
    ]


def test_ppg_topspin_skip_balanced_buffer_switches_in_collapsed_repeat(tmp_path, monkeypatch):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = 'zd\nrepeat, 10u\ngosc ph31\n20u st\ngosc ph31\n20u st\nlo to repeat times 10000\nexit\nph31=0 2\n'
    raw = {"NS": "1", "NBL": "2", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_CONDITIONAL_STEPS", 100)
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event.get("target") == "repeat")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 9999}
    events = viewer.build_full_ppg_schematic_events()
    assert [event["adc_memory_buffer"] for event in events if event.get("adc_gate")] == [1, 2]
    assert "execution limit" not in viewer.execution_status


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_saved_frequency_and_delay_lists_follow_selected_point(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text(
        "##$NS= 1\n##$TD= 8\n##$SW_h= 1000\n##$DE= 10\n##$VDLIST= <steps>\n##$FQ2LIST= <sweep>\n"
        "##$BF1= 400\n##$SFO1= 400\n##$BF2= 100\n##$SFO2= 100.001\n")
    for kind, name, contents in (("vd", "steps", "2m\n300us\n0.01\n"),
                                 ("f2", "sweep", "bf ppm\n10\n20\n30\n")):
        directory = tmp_path / "lists" / kind
        directory.mkdir(parents=True)
        (directory / name).write_text(contents)
    (tmp_path / "pulseprogram").write_text(
        "define list<delay> levels=<$VDLIST>\ndefine list<frequency> offsets=<$FQ2LIST>\n"
        "define list<delay> trim={1u ; settling\n2u\n3u}\n"
        "ze\nrepeat, 10u\nlevels^\ntrim^\n1u offsets:f1\n1u offsets^(receive):f2\n"
        "gosc\nlo to repeat times 3\nexit\n")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = expand
    if not expand:
        loop = next(event for event in viewer.build_full_ppg_schematic_events() if event.get("target") == "repeat")
        viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    events = viewer.build_full_ppg_schematic_events()
    for symbol, full, selected in (("levels", [2000, 300, 10000], [300]), ("trim", [1, 2, 3], [2])):
        assert [event["duration"] * 1e6 for event in events if event["text"].startswith(symbol)] == pytest.approx(
            full if expand else selected)
    offsets = [(role, channel, value) for event in events
               for role, channel, _, value, _ in event.get("frequency_offsets", ())]
    assert [(role, channel) for role, channel, _ in offsets] == [("Tx", "f1"), ("Rx", "f2")] * (3 if expand else 1)
    assert [value for _, _, value in offsets] == pytest.approx(
        [4000, 0, 8000, 1000, 12000, 2000] if expand else [8000, 1000], abs=1e-8)


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_pulse_lists_follow_loops_and_keep_same_line_entries(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    library = tmp_path / "lists/vp"
    library.mkdir(parents=True)
    (library / "pulses").write_text("1m\n60\n120u\n")
    (tmp_path / "acqus").write_text("##$VPLIST= <pulses>\n##$ExcDurList= ( 3 )\n40 60 80\n")
    (tmp_path / "pulseprogram").write_text(
        'define list<pulse> Widths={10 20 ; microseconds\n30}\n'
        'define list<pulse> FileWidths=<$VPLIST>\n'
        'define list<pulse> excLen={$ExcDurList}\n'
        'repeat, Widths^ Widths\n'
        '(FileWidths[1] ph1 pl29):f2\n'
        'excLen:sp0 (currentpower):f1\n'
        '0u excLen.inc\nlo to repeat times 3\n'
        '"Widths.idx = Widths.len - 1"\nWidths ph1\n'
        '"p2 = FileWidths.max"\n(p2 pl1 ph1):f1\nexit\nph1=1\n')
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = expand
    if not expand:
        loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
        viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    events = viewer.build_full_ppg_schematic_events()
    rf = [event for event in events if event["kind"] == "rf"]
    values = [[pulse["duration"] * 1e6 for pulse in event.get("rf_pulses", (event,))] for event in rf]
    expected = [[10, 10], [60], [40], [20, 20], [60], [60], [30, 30], [60], [80]] if expand else [
        [20, 20], [60], [60]]
    for actual, expected_pulses in zip(values, [*expected, [30], [1000]], strict=True):
        assert actual == pytest.approx(expected_pulses)
    assert all(event.get("rf_uses_current_power") and event["rf_channel"] == 1
               for event in rf if event.get("rf_shape") == "sp0")
    assert len([event for event in rf if event.get("rf_shape") == "sp0"]) == (3 if expand else 1)
    assert [event["rf_power_register"] for event in rf if event.get("rf_power_register")] == [
        *(["pl29"] * (3 if expand else 1)), "pl1"]


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_pulse_list_applies_calculated_index_and_reports_missing_duration(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('define list<pulse> Widths={10 25}\n'
            'define list<pulse> Missing=<missing>\n'
            '"Widths.idx = Widths.len - 1"\nWidths\nMissing\nexit\n')
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), {}, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    chosen, unresolved = [event for event in events if event["kind"] == "rf"]
    assert chosen["duration"] == pytest.approx(25e-6)
    assert unresolved["duration"] is None


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_power_lists_latch_the_same_entry_on_both_channels(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    library = tmp_path / "lists/va"
    library.mkdir(parents=True)
    (library / "attenuation").write_text("dB\n-6\n-3\n")
    (tmp_path / "acqus").write_text("##$ExcPowList= ( 2 )\n4 9\n##$VALIST= <attenuation>\n##$P= (1..1)\n20\n")
    (tmp_path / "pulseprogram").write_text(
        'define list<power> ExcPower={$ExcPowList}\n'
        'define list<power> Attenuation=<$VALIST>\n'
        'repeat, 10u ExcPower^:f1 ExcPower:f2\n'
        '(p1 ph1):f1 (p1 ph1):f2\n'
        'lo to repeat times 2\n'
        '10u Attenuation[3]:f2\n'
        '"plw4=12"\n(p1 pl4 ph1):f1 (p1 ph1):f2\n'
        '(p1 ph1):f1\nexit\nph1=0\n')
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = expand
    if not expand:
        loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
        viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    pulses = [pulse for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "rf"
              for pulse in event.get("rf_pulses", (event,))]
    assert [pulse["rf_programmed_power"] for pulse in pulses] == (
        [(4, "W"), (4, "W")] * int(expand) + [(9, "W"), (9, "W"), (12, "W"), (-3, "dB"), (12, "W")])


def test_ppg_fixed_rf_durations_keep_power_and_channel_modifiers(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('define list<power> pwUsr={ Watt 0.03 }\n'
            'define list<power> levels={ Watt $PowerParameters }\n'
            '120up\n100u pl2:f1\n120up\n100u pwUsr:f1\n'
            '120up:sp0(currentpower)\n'
            '(10mp:sp1(currentpower) ph1):f2 (120up:sp1 ph1):f1\n'
            '10u levels:f3\n(0.002sp ph1):f3\n'
            '"cnst1=5"\n100u pl=cnst1[Watt]:f1 pl=-3[dB]:f2\n'
            '120up:f1\n120up:f2\n100u pl=sp1:f1\n120up\n'
            'exit\nph1=1\n')
    raw = {"PLW": "(1..3)\n0.3 30 3", "SPW": "(0..1)\n300 600", "PowerParameters": "( 2 )\n2 5"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    pulses = [pulse for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "rf"
              for pulse in event.get("rf_pulses", (event,))]
    assert [pulse["duration"] * 1e6 for pulse in pulses] == pytest.approx(
        [120, 120, 120, 10000, 120, 2000, 120, 120, 120])
    assert [pulse["rf_channel"] for pulse in pulses] == [1, 1, 1, 2, 1, 3, 1, 2, 1]
    assert [pulse.get("rf_uses_current_power", False) for pulse in pulses] == [
        False, False, True, True, False, False, False, False, False]
    assert [pulse["rf_programmed_power"] for pulse in pulses] == [
        (0.3, "W"), (30, "W"), (0.03, "W"), (30, "W"), (600, "W"), (2, "W"), (5, "W"), (-3, "dB"), (600, "W")]
    assert [pulse["programmed_phase_entry"][0] for pulse in pulses[3:6]] == [90] * 3


def test_ppg_topspin_rf_applies_phcor_to_only_the_corrected_pulse(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text("##$P= (1..1)\n20\n##$PHCOR= (7..8)\n0 2\n##$PH_ref= 15\n")
    (tmp_path / "pulseprogram").write_text(
        "(p1 ph8^:r):f2\n(p1 ph8:r):f2\n(p1 ph8):f2\nexit\nph8=0 1 2 3\n")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    entries = [event["programmed_phase_entry"] for event in viewer.build_full_ppg_schematic_events()
               if event["kind"] == "rf"]
    assert entries == [(2, 1, 4), (92, 2, 4), (90, 2, 4)]


@pytest.mark.parametrize(("expression", "expected"), [
    ("ph31", 195), ("ph31:r", 185), ("ph30:r", 105), ("ph31 ph30:r", 273),
])
def test_ppg_topspin_go_resolves_receiver_reference_phase(tmp_path, expression, expected):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text("##$TD= 4\n##$DW= 10\n##$DE= 1\n##$NS= 1\n"
                                   "##$PHCOR= (30..31)\n3 5\n##$PH_ref= 15\n")
    (tmp_path / "pulseprogram").write_text(f"start, 10u\ngo=start {expression}\nexit\nph30=1\nph31=2\n")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    acquisition, = [event for event in events if event.get("adc_gate")]
    assert acquisition["adc_phase"] == (expression, expected)


@pytest.mark.parametrize("expanded", [True, False])
@pytest.mark.parametrize(("reference", "expected"), [("ph30", 273), ("refList", 240)])
def test_ppg_topspin_explicit_adc_reads_the_reference_phase(tmp_path, expanded, reference, expected):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text("##$TD= 4\n##$DW= 10\n##$DE= 4\n##$NS= 1\n"
                                   "##$PHCOR= (30..31)\n3 5\n##$PH_ref= 15\n")
    setup = f"(de adc ph31 syrec) (1u 1u {reference}:r):f1" if expanded else f"ACQ_START({reference}, ph31)"
    (tmp_path / "pulseprogram").write_text(
        f"define list<phase> refList={{45}}\n{setup}\naq DWELL_GEN\neoscnp\nexit\nph30=1\nph31=2\n")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    acquisition, = [event for event in viewer.build_full_ppg_schematic_events() if event.get("adc_gate")]
    assert acquisition["adc_phase"] == (f"ph31 {reference.casefold()}:r", expected)


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_receiver_reference_uses_phase_pointer_after_counted_loop(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ("define list<phase> Ref={0 45 90 135 180}\nACQ_START(ph30,ph31)\n"
            "repeat, 1u\nref.inc\nlo to repeat times 9\n(2u Ref:r):f1\n"
            "20u\neoscnp\nexit\nph30=0\nph31=0\n")
    raw = {"TD": "10", "DW": "10", "DE": "4", "NS": "1"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "receiver"), raw, "receiver", topspin=True)
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    switches = [event["adc_reference_updates"] for event in viewer.build_full_ppg_schematic_events()
                if event.get("adc_reference_updates")]
    assert switches == [((1, "ref:r", 180.0, 2e-6),)]


def test_ppg_topspin_f0_moves_a_named_delay_pointer(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ("define list<delay> levels={2m 4m 8m}\nze\n2 1m\nlevels\ngo=2\n"
            "600u mc #0 to 2 F0(zd, levels.inc)\nexit\n")
    raw = {"NS": "1", "TD0": "4", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [event["duration"] for event in events if event["text"] == "levels"] == [0.002, 0.004, 0.008, 0.002]


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_relations_read_and_set_timed_list_entries(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('define list<delay> WaitList={1u 20u 30u}\n'
            'define list<frequency> FreqList={100 400 900}\n'
            'define delay LOOP\ndefine delay extra\n"LOOP = FreqList.max*1s"\n"l7=0"\nze\nrepeat, 10u\n'
            '"WaitList.idx = l7 + 1"\n"FreqList.idx = 2 - l7"\n'
            '"extra = WaitList + LOOP"\nLOOP\nextra\n1u FreqList:f1\n1u FreqList[1]:f1\n'
            'gosc\n1u iu7\nlo to repeat times FreqList.len\nexit\n')
    raw = {"NS": "1", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    if not expand:
        loop = next(event for event in viewer.build_full_ppg_schematic_events() if event.get("target") == "repeat")
        viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    events = viewer.build_full_ppg_schematic_events()
    assert [event["duration"] * 1e6 for event in events if event["text"] == "extra"] == pytest.approx(
        [920, 930, 901] if expand else [930])
    assert [offset[3] for event in events for offset in event.get("frequency_offsets", ())] == (
        [900, 400, 400, 400, 100, 400] if expand else [400, 400])


def test_ppg_indexed_frequency_lists_resolve_joined_subroutine_arguments(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ("define list<frequency> sweep_f1 = {$Sweeps[0]}\n"
            "define list<frequency> sweep_f2 = {$Sweeps[1]}\n"
            "subroutine Step(any channel)\n{\n"
            "1u sweep_ channel(receive):channel\n2u sweep_ channel:channel\n1u sweep_ channel.inc\n}\n"
            "start, 1u\nsubr Step(f1)\nsubr Step(f2)\nlo to start times Three\nexit\n")
    raw = {"Sweeps": "( 2, 3 )\n-100 -250 0 25 100 300", "Three": "3"}
    records = expand_subroutines(program_records(text, tmp_path / "demo.ppg"))
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(records, raw, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    changes = [(role, channel, lower, upper) for event in events
               for role, channel, _, lower, upper in event.get("frequency_offsets", ())]
    assert changes == [(role, channel, value, value) for pair in ((-100, -250), (0, 25), (100, 300))
                       for channel, value in zip(("f1", "f2"), pair) for role in ("Rx", "Tx")]


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_direct_frequency_and_runtime_phase_commands(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('"cnst1=0"\nze\nrepeat, 10u\n"cnst1=cnst1+10"\n20u fq=cnst1(bf ppm):f2\n'
            'p1:f1 ph=cnst1+5\n1u ip1+cnst1\np1 ph1\n1u ip1*2\np1 ph1\n1u rp1\np1 ph1\n'
            '1u fq=0:f2\ngosc\nlo to repeat times 2\nexit\nph1=(8) 2\n')
    raw = {"NS": "1", "BF2": "100", "SFO2": "100.001", "P": "(1..1)\n20", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    if not expand:
        loop = next(event for event in viewer.build_full_ppg_schematic_events() if event.get("target") == "repeat")
        viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    events = viewer.build_full_ppg_schematic_events()
    offsets = [offset[3] for event in events for offset in event.get("frequency_offsets", ())]
    assert offsets == pytest.approx([0, 0, 1000, 0] if expand else [1000, 0], abs=1e-8)
    phases = [event["programmed_phase_entry"][0] for event in events if event["kind"] == "rf"]
    assert phases == ([15, 100, 190, 90, 25, 110, 200, 90] if expand else [25, 110, 200, 90])


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_scan_relations_read_and_replace_current_phase_entry(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('ze\n2 1m\n"cnst1=ph1+nsdone*90"\np1 ph=cnst1\n"ph1=(nsdone%8)*30"\np2 ph1\n'
            '10u ipp1\np3 ph1\ngo=2 ph31\nexit\nph1=0 1 2 3\nph31=0\n')
    raw = {"NS": "2", "DS": "1", "P": "(1..3)\n20 25 30", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    if not expand:
        loop = next(event for event in viewer.build_full_ppg_schematic_events() if event.get("loop_label") == "Scans")
        viewer.ppg_loop_iterations = {loop["selection_key"]: 2}
    events = viewer.build_full_ppg_schematic_events()
    phases = [event["programmed_phase_entry"][0] for event in events if event["kind"] == "rf"]
    assert phases == ([180, 330, 0, 90, 0, 180, 0, 30, 0] if expand else [0, 30, 0])
    assert sum(bool(event.get("adc_gate")) for event in events) == (2 if expand else 1)


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_named_phase_lists_and_delay_setups_follow_channel_state(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text(
        "##$NS= 1\n##$TD= 8\n##$SW_h= 1000\n##$DE= 10\n##$PHLIST= <test-phase>\n##$P= (1..1)\n20\n")
    library = tmp_path / "lists" / "phase"
    library.mkdir(parents=True)
    (library / "test-phase").write_text("15\n75\n")
    (tmp_path / "pulseprogram").write_text(
        "define list<phase> prepared=<$PHLIST>\ndefine list<phase> ph3={45\n135}\n"
        "ze\nrepeat, 10u\n(5u prepared^):f2\np1:f2\np1:f3 prepared\np1 ph3\n"
        "1u ip3*16384\np1 ph3\n1u rp3\ngosc\nlo to repeat times 2\np1:f2\nexit\n")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [event["duration"] for event in events if event["text"] == "(5u prepared^):f2"] == pytest.approx(
        [5e-6] * (2 if expand else 1))
    assert [event["programmed_phase_entry"][0] for event in events if event["kind"] == "rf"] == (
        [15, 75, 45, 135, 75, 15, 135, 225, 75] if expand else [15, 75, 45, 135, 75])


def test_ppg_topspin_sequential_and_aligned_rf_trains(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('ze\n5 (p6 ph1 p7 ph2 p6 ph1)\n'
            '(center\n(p1 ph1):f1\n(5u p2 ph2 5u):f2\n(100u)\n)\n'
            '(refalign (p1 ph1):f1 ralign (p2 ph2):f2)\n'
            'gosc\nexit\nph1=0\nph2=1\n')
    raw = {"NS": "1", "P": "(1..7)\n20 30 0 0 0 10 20", "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    rf = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "rf"]
    assert [round(event["duration"] * 1e6) for event in rf] == [40, 100, 30]
    assert [[(pulse["rf_channel"], round(pulse["rf_start_offset"] * 1e6), pulse["programmed_phase_entry"][0])
             for pulse in event["rf_pulses"]] for event in rf] == [
        [(1, 0, 0), (1, 10, 90), (1, 30, 0)], [(1, 40, 0), (2, 35, 90)], [(1, 10, 0), (2, 0, 90)]]


@pytest.mark.parametrize("expand", [True, False])
def test_ppg_topspin_decoupling_stays_active_across_scans_and_hidden_iterations(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('"l0=0"\nze\nrepeat, 10u\nif "l0 == 0" {\n(20u cw ph1):f2\n}\n'
            '10u iu0\np1 ph1\ngosc ph31 cpd3:f3 finally do:f3\n10u cpdngs4:f4\n'
            'lo to repeat times 2\n10u do:f2\n11u\nexit\nph1=0\nph31=0\n')
    raw = {"NS": "1", "CPDPRG": "(0..8)\n<> <> <> <garp> <> <> <> <> <>", "P": "(1..1)\n20",
           "TD": "8", "SW_h": "1000", "DE": "10"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    if not expand:
        loop = next(event for event in viewer.build_full_ppg_schematic_events() if event.get("target") == "repeat")
        viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    events = viewer.build_full_ppg_schematic_events()
    active = lambda event: tuple((state.channel, state.command, state.program) for state in event.get("rf_active", ()))
    assert [active(event) for event in events if event["kind"] == "rf"] == [((2, "cw", None),)] * (2 if expand else 1)
    assert [active(event) for event in events if event.get("adc_gate")] == [
        ((2, "cw", None), (3, "cpd3", "garp"))] * (2 if expand else 1)
    assert all(active(event) == ((2, "cw", None),) for event in events if "cpdngs4" in event["text"])
    assert all(not active(event) for event in events if event["text"] in {"10u do:f2", "11u"})
    if expand:
        opening = next(event for event in events if event["text"] == "(20u cw ph1):f2")
        assert opening["duration"] == pytest.approx(20e-6)


def test_ppg_topspin_scan_decoupling_stops_at_its_programmed_boundary(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ('ze\n1m (cpds1 ph1):f2 (cpds2 ph1):f3\n10u do:f2 do:f3\n'
            'gosc cpd3:f4 cpdhd4:f5\n20u\nexit\nph1=0\n')
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"),
                                                    {"NS": "1", "TD": "8", "SW_h": "1000", "DE": "10"}, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    channels = [tuple(control.channel for control in event.get("rf_active", ())) for event in events]
    assert channels[1:7] == [(2, 3), (), (), (4, 5), (4,), ()]


def test_ppg_topspin_loads_and_resolves_cpd_pulses_for_the_selected_channel(tmp_path):
    from simview_app.pulse_program.ppg_decoupling import cpd_pulse_spans, resolve_cpd_cycle, resumed_cpd_cycle

    library = tmp_path / "lists" / "cpd"
    library.mkdir(parents=True)
    (library / "demo").write_text("1 2u\n2 pcpd:0\npcpd*2:sp2:180\nlo to 2 times 2\njump to 1\n")
    (tmp_path / "acqus").write_text("##$CPDPRG2= <demo>\n##$PCPD= (0..2)\n0 4 10\n##$NS= 1\n")
    (tmp_path / "pulseprogram").write_text("ze\n0u cpds2:f2\n50u\n0u do:f2\nexit\n")
    structure = read_pulse_program_structure(str(tmp_path), None)
    cycle = resolve_cpd_cycle(structure["cpd_program_sources"]["demo"], structure["parameters"], 2)
    assert cycle is not None
    spans = list(cpd_pulse_spans(cycle, 50e-6))
    assert [(round(left * 1e6), round(right * 1e6), pulse.phase, pulse.shape) for left, right, pulse in spans] == [
        (2, 12, 0, None), (12, 32, 180, "sp2"), (32, 42, 0, None), (42, 50, 180, "sp2")]
    resumed = list(cpd_pulse_spans(cycle, 20e-6, elapsed=45e-6))
    assert [(round(left * 1e6), round(right * 1e6)) for left, right, _ in resumed] == [(0, 17), (19, 20)]
    assert len(list(cpd_pulse_spans(cycle, 300.0, limit=7))) == 7
    next_line = resumed_cpd_cycle(cycle, 12e-6)
    left, _, pulse = next(cpd_pulse_spans(next_line, 25e-6))
    assert left == 0 and pulse.phase == 180
    next_cycle = resumed_cpd_cycle(cycle, 62e-6)
    left, _, pulse = next(cpd_pulse_spans(next_cycle, 25e-6))
    assert left == pytest.approx(2e-6) and pulse.phase == 0
    assert resolve_cpd_cycle("bilev \"l5=nsdone%4+1\"\n1 pcpd:0\njump to 1\n",
                             structure["parameters"], 2) is None


def test_ppg_topspin_cpd_power_and_frequency_settings_follow_source_lines(tmp_path):
    from simview_app.pulse_program.ppg_decoupling import cpd_pulse_spans, resolve_cpd_cycle

    for kind in ("cpd", "f1"):
        (tmp_path / "lists" / kind).mkdir(parents=True)
    (tmp_path / "lists/cpd/demo").write_text(
        "0.5u fq=cnst21 pl=pl2\n1 pcpd:0\n2 pcpd:90 fq=fq1\n"
        "lo to 2 times 2\npcpd:sp3:180 pl=sp3 fq=fq1\n"
        "pcpd:270 pl=10[Watt] fq=-125\njump to 1\n")
    (tmp_path / "lists/f1/offsets").write_text("O 100.001\n50\n100\n")
    (tmp_path / "acqus").write_text(
        "##$CPDPRG2= <demo>\n##$FQ1LIST= <offsets>\n##$SFO2= 100\n"
        "##$PCPD2= 10\n##$CNST= (21..21)\n250\n"
        "##$PLW= (2..2)\n4\n##$SPW= (3..3)\n9\n")
    (tmp_path / "pulseprogram").write_text("0u cpds2:f2\n75u\n0u do:f2\nexit\n")
    structure = read_pulse_program_structure(str(tmp_path), None)
    cycle = resolve_cpd_cycle(structure["cpd_program_sources"]["demo"], structure["parameters"], 2,
                              frequency_lists=structure["cpd_frequency_lists"])
    pulses = [pulse for _, _, pulse in cpd_pulse_spans(cycle, 75e-6)]
    assert [pulse.phase for pulse in pulses] == [0, 90, 90, 180, 270, 0, 90, 90]
    assert [pulse.power_watts for pulse in pulses] == [4, 4, 4, 9, 10, 10, 10, 10]
    assert [pulse.frequency_offset_hz for pulse in pulses] == pytest.approx(
        [250, 1050, 1050, 1100, -125, -125, 1050, 1050])


@pytest.mark.parametrize(("body", "expected"), [
    ("go to l31\n1 pcpd:30\n2 pcpd:60\n3 pcpd:90\n4 pcpd:180\njump to 4\n",
     [[30, 60, 90], [60, 90, 180], [90, 180, 180], [30, 60, 90], [60, 90, 180]]),
    ("1 pcpd:0\nlo to 1 times l31\n2 pcpd:180\njump to 2\n",
     [[0, 180, 180], [0, 0, 180], [0, 0, 0], [0, 180, 180], [0, 0, 180]]),
])
def test_ppg_topspin_bilevel_uses_the_current_scan_including_dummies(tmp_path, body, expected):
    from simview_app.pulse_program.ppg_decoupling import cpd_pulse_spans, resolve_cpd_cycle

    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "lists/cpd").mkdir(parents=True)
    source = 'bilev "l31=(nsdone+ds)%3+1"\n' + body
    (tmp_path / "lists/cpd/demo").write_text(source)
    (tmp_path / "acqus").write_text(
        "##$CPDPRG2= <demo>\n##$PCPD2= 10\n##$DS= 2\n##$NS= 3\n##$TD= 4\n##$DW= 10\n")
    (tmp_path / "pulseprogram").write_text("ze\nrepeat, 10u\ngo=repeat cpd2:f2 finally do:f2\nexit\n")
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = True
    controls = [event["rf_active"][0] for event in viewer.build_full_ppg_schematic_events()
                if event.get("topspin_acquisition")]
    assert [control.bilevel_register for control in controls] == [("l31", n) for n in (1, 2, 3, 1, 2)]
    phases = []
    for control in controls:
        cycle = resolve_cpd_cycle(source, viewer.pulseProgramStructure["parameters"], control.channel,
                                  bilevel_register=control.bilevel_register)
        phases.append([pulse.phase for _, _, pulse in cpd_pulse_spans(cycle, 35e-6, limit=3)])
    assert phases == expected

    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 2}
    selected, = [event for event in viewer.build_full_ppg_schematic_events() if event.get("topspin_acquisition")]
    assert selected["rf_active"][0].bilevel_register == ("l31", 3)


def test_ppg_topspin_duration_commands_take_effect_after_the_carrier_delay(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        'repeat, d1 id1\n(p1 ph0):f1\n1u ipu1\nlo to repeat times 3\n'
        'd1 dd1\n1u dpu1\n(p1 ph0):f1\nd1 rd1 rpu1\nd1\n(p1 ph0):f1\nexit\n'
    )
    raw = {"D": "(0..1)\n0 0.000005", "P": "(0..1)\n0 20", "IN": "(0..1)\n0 0.000002", "INP": "(0..1)\n0 3"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), raw, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True

    def durations(events):
        return [round(event["duration"] * 1e6) for event in events if event.get("duration")]

    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    assert durations(events) == [5, 20, 1, 11, 1, 26, 9, 5, 20]
    loop = next(event for event in events if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 2}
    assert durations(viewer.build_full_ppg_schematic_events()) == [9, 26, 1, 11, 1, 26, 9, 5, 20]
    viewer.expand_ppg_loops = True
    assert durations(viewer.build_full_ppg_schematic_events()) == [5, 20, 1, 7, 23, 1, 9, 26, 1, 11, 1, 26, 9, 5, 20]


def test_ppg_fast_forwards_duration_increments_in_a_collapsed_loop(tmp_path, monkeypatch):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = 'repeat, d1 id1 ipu1\n(p1 ph0):f1\nlo to repeat times 10000\nd1\nexit\n'
    raw = {"D": "(0..1)\n0 0.000005", "P": "(0..1)\n0 20", "IN": "(0..1)\n0 0.000002", "INP": "(0..1)\n0 3"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), raw, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_CONDITIONAL_STEPS", 100)
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 9999}
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [20003, 30020, 20005]
    assert "execution limit" not in viewer.execution_status


@pytest.mark.parametrize(("expression", "expected"), [
    ("trunc(-114, 10)", -110), ("round(-1.3, 0.2)", -1.4),
    ("tdmax(2, 9, 3)", 2), ("kronecker_delta(2, 3)", 0),
    ("larger(8u, 5u) / 1u", 8),
    ("cos(0) + acos(1) + asin(0) + atan(0) + tan(0)", 1),
    ("exp(log(E)) + log10(100) + pow(2, 3) + LN10", 15.020866921453091),
])
def test_ppg_topspin_math(expression, expected):
    assert float(numeric_value(expression, {}, {}, {})) == pytest.approx(expected)


@pytest.mark.parametrize("expression", ["sqrt(-1)", "round(1, 0)", "acos(2)", "cos(1, 2)", "random(10, 5)"])
def test_ppg_unsupported_or_invalid_math_remains_unresolved(expression):
    assert numeric_value(expression, {}, {}, {}) is None


def test_ppg_runtime_delay_and_rf_duration_follow_selected_iteration(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        'define delay prepared = {$Recovery}\n"prepared = prepared * 2"\n'
        '"l5 = 0"\nrepeat, 1u\n"l5 += 1"\n'
        'if "l5 % 2 == 0" {\n"d5 = prepared + 1m"\n"p5 = 20u"\n'
        '} else {\n"d5 = prepared + 2ms"\n"p5 = 30u"\n}\n'
        'd5\n(p5 ph0):f1\nlo to repeat times 3\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"),
                                                    {"Recovery": "0.001"}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False

    def durations(events):
        return [round(event["duration"] * 1e6) for event in events if event.get("duration")]

    events = viewer.build_full_ppg_schematic_events()
    key = next(event["selection_key"] for event in events if event["kind"] == "loop")
    assert durations(events) == [1, 4000, 30]
    viewer.ppg_loop_iterations = {key: 1}
    assert durations(viewer.build_full_ppg_schematic_events()) == [1, 3000, 20]
    viewer.expand_ppg_loops = True
    assert durations(viewer.build_full_ppg_schematic_events()) == [1, 4000, 30, 1, 3000, 20, 1, 4000, 30]


@pytest.mark.parametrize("expand", [False, True])
def test_ppg_runtime_delay_assignment_without_branches(tmp_path, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = 'd1\n"d1 += 1u"\nd1\nexit\n'
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"),
                                                    {"D": "(2)\n0 0.000002"}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [2, 3]


@pytest.mark.parametrize("with_calibration", [False, True])
@pytest.mark.parametrize("expand", [False, True])
def test_ppg_topspin_explicit_receiver_preparation_uses_saved_timing(tmp_path, with_calibration, expand):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    hardware = "##$DE1= 4.5\n##$DEPA= 3.5\n##$DERX= 1.5\n##$DEADC= 0\n"
    (tmp_path / "acqus").write_text("##$DE= 9\n" + (hardware if with_calibration else ""))
    (tmp_path / "pulseprogram").write_text(
        'ze\nde\nde1\ndepa\nderx\ndeadc\n"d5=depa+2u"\nd5\n'
        '(de1 adc1 ph31 syrec1) (deadc adc2 ph31 syrec2)\nexit\nph31=0\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    delays = [(event["text"], event.get("duration")) for event in events
              if 2 <= event["line"] <= 8 and event["kind"] == "delay" and event.get("duration_token")]
    assert [name for name, _ in delays] == ["de", "de1", "depa", "derx", "deadc", "d5"]
    expected_us = [9, 4.5, 3.5, 1.5, 0, 5.5] if with_calibration else [9, None, None, None, None, None]
    for (_, duration), expected in zip(delays, expected_us, strict=True):
        if expected is None:
            assert duration is None
        else:
            assert duration == pytest.approx(expected * 1e-6)
    setup = next(event for event in events if event.get("topspin_adc_setup"))
    assert setup["adc_setup_time_unavailable"] == (not with_calibration)
    values = setup["topspin_adc_setup"][1]
    if with_calibration:
        assert setup["duration"] == pytest.approx(4.5e-6)
        assert values == pytest.approx({"de1": 4.5e-6, "deadc": 0.})
    else:
        assert setup["duration"] is None
        assert values == {"de1": None, "deadc": None}


@pytest.mark.parametrize(("expand", "expected"), [
    (False, [1, 10, 40]),
    (True, [1, 10, 10, 10, 40]),
])
def test_ppg_counted_loop_captures_count_on_entry(tmp_path, expand, expected):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        '1u\n"l0 = 3"\nrepeat, 10u\n"l0 = 0"\nlo to repeat times l0\n'
        'if "l0 == 0" goto done\n99u\ndone, 40u\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == expected
    if not expand:
        assert next(event["count"] for event in events if event["kind"] == "loop") == 3


@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("counter", ["0", "l0"])
def test_ppg_zero_count_skips_timing_and_updates(tmp_path, expand, counter):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        '1u\n"l0 = 0"\nskip, 99u\n"l0 += 1"\n'
        f'13u lo to skip times {counter}\n'
        'if "l0 == 0" goto done\n99u\ndone, 40u\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [1, 40]


@pytest.mark.parametrize(("expand", "expected"), [(False, [1, 5]), (True, [1, 1, 5])])
def test_ppg_zero_count_in_nested_loops_with_same_label(tmp_path, expand, expected):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = 'repeat, 99u\nlo to repeat times 0\n1u\nlo to repeat times 2\n5u\nexit\n'
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == expected


def test_ppg_comments_do_not_consume_the_preview_budget(tmp_path, monkeypatch):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    padding = "; comment on the preparation module\n\n" * 150
    text = (
        f"subroutine Prep()\n{{\n{padding}10u\n}}\n"
        '"l0 = 5"\nrepeat, 1u\nsubr Prep()\nlo to repeat times l0\n30u\nexit\n'
    )
    records = expand_subroutines(program_records(text, tmp_path / "demo.ppg", include_blank=True))
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(records, {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_CONDITIONAL_STEPS", 50)
    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_INSTRUCTIONS", 4)
    events = viewer.build_full_ppg_schematic_events()
    assert [event["text"] for event in events if event.get("duration")] == ["repeat, 1u", "10u", "30u"]
    assert next(event["module"] for event in events if event["text"] == "10u") == "Prep"
    assert "limit" not in viewer.execution_status


@pytest.mark.parametrize(("initial", "operation", "comparison", "bound", "count"), [
    (3, "-=", ">=", 0, 4), (3, "-=", ">", 0, 3), (-1, "-=", ">=", 0, 1),
    (0, "+=", "<=", 3, 4), (3, "-=", ">", 0.5, 3), (3, "-=", ">=", 0.5, 3),
])
def test_ppg_backward_counter_is_a_navigable_loop(tmp_path, initial, operation, comparison, bound, count):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        'define list<gradient> Step = {0, 1, 2, 3, 4}\n'
        f'"l0 = {initial}"\nrepeat, 10u grad_ramp{{Step,0,0}}\n'
        f'0u Step.inc\n"l0 {operation} 1"\nif "l0 {comparison} Bound" goto repeat\n'
        '20u grad_ramp{Step,0,0}\nexit\n'
    )
    viewer = Preview()
    records = program_records(text, tmp_path / "demo.ppg")
    viewer.pulseProgramStructure = evaluate_program(records, {"Bound": str(bound)}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False

    def positions(events):
        return [event["gradient_list_indices"]["Step"] for event in events if event["kind"] == "gradient"]

    events = viewer.build_full_ppg_schematic_events()
    loop = next(event for event in events if event["kind"] == "loop")
    assert loop["count"] == count
    assert loop["text"] == f'if "l0 {comparison} Bound" goto repeat'
    assert positions(events) == [0, count]
    if count > 1:
        viewer.ppg_loop_iterations = {loop["selection_key"]: count - 2}
        assert positions(viewer.build_full_ppg_schematic_events()) == [count - 2, count]
    viewer.expand_ppg_loops = True
    assert positions(viewer.build_full_ppg_schematic_events()) == list(range(count + 1))


def test_ppg_does_not_collapse_countdown_with_early_exit(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        '"l0 = 3"\nrepeat, 10u\nif "l0 == 2" goto finish\n'
        '"l0 -= 1"\nif "l0 >= 0" goto repeat\nfinish, 20u\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    assert not any(event.get("selection_key") for event in events)
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [10, 10, 20]


@pytest.mark.parametrize(("shots", "total"), [(4, 7), (10000, 10003)])
@pytest.mark.parametrize("segment_closer", ['lo to segment times 2', '"seg += 1"\nif "seg < 2" goto segment'])
def test_ppg_navigates_shot_loops_with_a_short_final_segment(tmp_path, monkeypatch, shots, total, segment_closer):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        'define list<gradient> Phase = {0, 1, 2, 3, 4, 5, 6, 7}\n'
        f'define loopcounter Total = {{{total}}}\n'
        '"total = 0"\n"seg = 0"\nsegment, 1u\n"shot = 0"\n'
        'acq, 10u grad_ramp{Phase,0,0}\n0u Phase.inc\n'
        '"total += 1"\nif "total >= Total" goto done\n'
        f'"shot += 1"\nif "shot < {shots}" goto acq\n'
        f'{segment_closer}\n'
        'done, 30u grad_ramp{Phase,0,0}\nexit\n'
    )
    viewer = Preview()
    records = program_records(text, tmp_path / "demo.ppg")
    viewer.pulseProgramStructure = evaluate_program(records, {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_CONDITIONAL_STEPS", 150)

    def gradient_indices(events):
        return [event["gradient_list_indices"]["Phase"] for event in events if event["kind"] == "gradient"]

    events = viewer.build_full_ppg_schematic_events()
    initial = next(event for event in events if event.get("target") == "acq")
    assert initial["count"] == shots
    assert "execution limit" not in viewer.execution_status
    outer = next(event for event in events if event.get("target") == "segment")
    viewer.ppg_loop_iterations = {outer["selection_key"]: 1, initial["selection_key"]: shots - 1}
    events = viewer.build_full_ppg_schematic_events()
    last = next(event for event in events if event.get("target") == "acq")
    assert (last["count"], last["iteration"]) == (3, 2)
    assert gradient_indices(events) == [total - 1, total]
    if shots == 4:
        if segment_closer.startswith('"'):
            viewer.ppg_expanded_loops = {outer["selection_key"]: None}
            events = viewer.build_full_ppg_schematic_events()
            assert gradient_indices(events) == [3, 6, 7]
        viewer.expand_ppg_loops = True
        assert gradient_indices(viewer.build_full_ppg_schematic_events()) == list(range(total + 1))


@pytest.mark.parametrize(("initial_bound", "update_bound", "last_phase", "final_phase"), [
    (0, "", 10000, 10001),
    (9997, '"Bound -= 2"\n', 10001, 10003),
])
def test_collapsed_projection_loop_preserves_countdown_and_pointers(
        tmp_path, monkeypatch, initial_bound, update_bound, last_phase, final_phase):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        'define list<gradient> Phase = {0, 1, 2}\n'
        f'"l11 = 1"\n"Bound = {initial_bound}"\nscan, 10u grad_ramp{{Phase,0,0}}\n'
        f'0u Phase.inc\n"l11 -= 1"\nif "l11 >= Bound" goto scan\n{update_bound}'
        'lo to scan times 10000\n20u grad_ramp{Phase,0,0}\nexit\n'
    )
    viewer = Preview()
    records = program_records(text, tmp_path / "demo.ppg")
    viewer.pulseProgramStructure = evaluate_program(records, {}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_CONDITIONAL_STEPS", 100)

    events = viewer.build_full_ppg_schematic_events()
    assert "execution limit" not in viewer.execution_status
    projection_loop = next(event for event in events if event.get("count") == 10000)
    for selected, phase in ((0, 0), (9999, last_phase)):
        viewer.ppg_loop_iterations = {projection_loop["selection_key"]: selected}
        events = viewer.build_full_ppg_schematic_events()
        assert [event["gradient_list_indices"]["Phase"] for event in events if event["kind"] == "gradient"] == [
            phase, final_phase,
        ]


def test_radial_ir_jump_changes_displayed_projection_iterations(tmp_path, monkeypatch):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        'define loopcounter NProjPerInv = {$ProjectionsPerInversion}\n'
        'define list<gradient> IrGradient = {0, 1}\n'
        '"l5 = 0"\n"l20 = 2"\n'
        'rewind,\n0u IrGradient.dec\nlo to rewind times 0\n'
        'projection, 1u\nif "l5 > 0" goto skipFair\n'
        'if "l20 == 1" {\n5000m\n0u IrGradient.inc\n"l20 = l20-1"\n'
        '} else {\nif "l20 > 1"\n{\n"l20 = l20-1"\n}\n}\n'
        '10u grad_ramp{IrGradient,0,0}\n'
        '"l5 = NProjPerInv"\nskipFair, 20u\n"l5 = l5 - 1"\n'
        'lo to projection times 5\n'
    )
    view = Preview()
    view.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "radial_CS.ppg"),
                                                  {"ProjectionsPerInversion": "2"}, "radial_CS.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    view.expand_ppg_loops = False

    def timed(events):
        return [round(event["duration"] * 1e6) for event in events if event["duration"]]

    def gradients(events):
        return [view.resolve_ppg_gradient_component(event["gradient_components"][0],
                list_indices=event["gradient_list_indices"]) for event in events if event["kind"] == "gradient"]

    events = view.build_full_ppg_schematic_events()
    key = next(event["selection_key"] for event in events if event.get("target") == "projection")
    expected = [[1, 10, 20], [1, 20], [1, 5_000_000, 10, 20], [1, 20], [1, 10, 20]]
    for iteration, durations in enumerate(expected):
        view.ppg_loop_iterations = {key: iteration}
        assert timed(view.build_full_ppg_schematic_events()) == durations

    view.ppg_expanded_loops = {key: None}
    events = view.build_full_ppg_schematic_events()
    assert timed(events) == sum(expected, [])
    assert gradients(events) == [0, 1, 1]

    monkeypatch.setattr("simview_app.ppg_loop_navigation.MAX_INSTRUCTIONS", 10)
    events = view.build_full_ppg_schematic_events()
    assert timed(events) == expected[-1]
    assert key not in view.ppg_expanded_loops
    assert "Expansion would exceed" in view.execution_status

    view.expand_ppg_loops = True
    events = view.build_full_ppg_schematic_events()
    assert timed(events) == sum(expected, [])
    assert gradients(events) == [0, 1, 1]


def test_programmed_gradients_use_zero_factors_and_parameter_fields(tmp_path):
    viewer = InteractionMixin()
    text = (
        'define delay dSpoil = {$SliceSpoiler.dur}\n'
        'define delay del\n"del = dSpoil / 2"\n'
        'del\n'
        'dSpoil grad_ramp{7 + MissingList * 0, Spoilers[1][2], SliceSpoiler.ampl}\n'
    )
    raw = {"SliceSpoiler.dur": "0.001", "SliceSpoiler.ampl": "12", "Spoilers": "( 2, 3 )\n1 2 3 4 5 6"}
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"), raw, "demo.ppg")
    delay, ramp = viewer.build_full_ppg_schematic_events()
    assert delay["duration"] == pytest.approx(.0005)
    assert ramp["duration"] == pytest.approx(.001)
    assert [viewer.resolve_ppg_gradient_component(component) for component in ramp["gradient_components"]] == [7, 6, 12]
    assert viewer.resolve_ppg_gradient_component("MissingList * 2") is None
    assert viewer.resolve_ppg_gradient_component("Spoilers[0][3]") is None


@pytest.mark.parametrize("macro", ["ADC_END_INFOTAG", "ADC_END_INFOTAG_"])
def test_ppg_scan_tag_end_preserves_the_programmed_delay(tmp_path, macro):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (f"define delay EndDelay\n\"EndDelay = 14u\"\n"
            f"AQ_(job0) ADC_START_(job0)\n{macro}(job0, EndDelay)\n50u\nexit\n")
    raw = {"ACQ_jobs": "( 1 )\n(200, 1, 0, 0, 0, 1000000, 0, 1, <job0>)"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "program.ppg"), raw, "program.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [event["duration"] for event in events] == pytest.approx([100e-6, 14e-6, 50e-6])
    assert [event["adc_start"] for event in events if "adc_start" in event] == ["job0"]


def test_compiled_program_keeps_saved_receiver_jobs(tmp_path):
    (tmp_path / "_FCube1.output").write_text("Pulse program output\n")
    (tmp_path / "pulseprogram.precomp").write_text("aq_job0 dwgen_job0\n")
    (tmp_path / "method").touch()
    (tmp_path / "acqp").write_text(
        "##$ACQ_jobs_size=1\n##$ACQ_jobs=( 2 )\n(200, 1, 0, 0, 0, 1000000, 0, 1, <job0>)\n"
        "(300, 1, 0, 0, 0, 2000000, 0, 1, <Unused>)\n"
        "##$ACQ_RxFilterInfo=( 2 )\n(76.08, 0, 8, 19.87, 31) (0, 12, 16, 19.87, 31)\n##END=\n"
    )
    structure = read_pulse_program_structure(str(tmp_path), "demo.ppg")
    assert structure["receiver_jobs"]["job0"].duration == pytest.approx(100e-6)
    assert "job1" not in structure["receiver_jobs"] and "unused" not in structure["receiver_jobs"]
    assert structure["parameters"]["ACQ_RxFilterInfo.waitTime"] == [8.]
    assert structure["parameters"]["ACQ_jobs.swh"] == [1e6]


@pytest.mark.parametrize("declared_count", [None, "0"])
def test_ppg_uses_nominal_receiver_time_only_without_a_job_table(tmp_path, declared_count):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    raw = {"PVM_AcquisitionTime": "0.15"}
    if declared_count is not None:
        raw["ACQ_jobs_size"] = declared_count
    records = program_records("10u ADC_START_(job0)\nexit\n", tmp_path / "demo.ppg")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(records, raw, "demo.ppg")
    acquisition, = viewer.build_full_ppg_schematic_events()
    if declared_count is None:
        assert acquisition["adc_gate"] == pytest.approx(150e-6)
    else:
        assert acquisition["adc_gate"] is None


@pytest.mark.parametrize("enabled", [True, False])
def test_ppg_resolves_scan_tags_in_expanded_receiver_subroutine(tmp_path, enabled):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = '''\
subroutine AdcEnd_InfoTag(any job, any adcDel)
{
    if (ACQ_ScanTagsEnabled)
    {
        "adcEndInfoTagDel = adcDel - 0.125u"
        0.125u rcen
        adcEndInfoTagDel eoscnpzbwrif_ job
    }
    else
    {
        adcDel eoscnpzbwrif_ job
    }
}
define delay adcEndInfoTagDel
"info0 = 5"
subr AdcEnd_InfoTag(job0, 130u)
exit
'''
    raw = {"ACQ_ScanTagsEnabled": str(int(enabled))}
    records = expand_subroutines(program_records(text, tmp_path / "program.ppg"), raw)
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(records, raw, "program.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(event["duration"] for event in events) == pytest.approx(130e-6)
    tags = [event["scan_tags"] for event in events if "scan_tags" in event]
    assert tags == ([("job0", (5, None, None, None))] if enabled else [])


def test_compiled_program_listing_keeps_print_message_and_source_position(tmp_path):
    message = 'print "warning: check goto flags; continue"'
    (tmp_path / "_FCube1.output").write_text(f'Pulse program output\n7 "\'demo.ppg\': line 17--->{message}"\n')
    structure = read_pulse_program_structure(str(tmp_path), "demo.ppg")
    assert structure["records"] == [{
        "source": "demo.ppg", "line": 17, "internal_line": 7, "text": "print", "source_text": message,
        "program_message": ("Warning", "check goto flags; continue"),
    }]


@pytest.mark.parametrize("averages", [2, 4])
def test_counted_loop_reads_the_live_average_list(tmp_path, averages):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("define list<loopcounter> avList = {$AverageList}\n"
            "start, 10u\nlo to start times avList\n0u avList.inc\n")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "PRESS.ppg"),
                                                    {"AverageList": f"( 1 )\n{averages}"}, "PRESS.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    loop = next(event for event in events if event["kind"] == "loop")
    assert loop["count"] == averages
    viewer.ppg_expanded_loops = {loop["selection_key"]: None}
    assert sum(event["text"] == "start, 10u" for event in viewer.build_full_ppg_schematic_events()) == averages
    viewer.expand_ppg_loops = True
    assert sum(event["text"] == "start, 10u" for event in viewer.build_full_ppg_schematic_events()) == averages


def test_loop_counter_list_changes_with_outer_iteration(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("define list<loopcounter> avList = {$AverageList}\n"
            "rep, 1u\nsample, 2u\nlo to sample times avList\n"
            "0u avList.inc\nlo to rep times 3\n")
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo.ppg"),
                                                    {"AverageList": "( 2 )\n2 4"}, "demo.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    outer = next(event["selection_key"] for event in events if event.get("target") == "rep")
    for iteration, expected in enumerate((2, 4, 2)):
        viewer.ppg_loop_iterations = {outer: iteration}
        events = viewer.build_full_ppg_schematic_events()
        inner = next(event for event in events if event.get("target") == "sample")
        assert inner["count"] == expected
        viewer.ppg_expanded_loops = {inner["selection_key"]: None}
        events = viewer.build_full_ppg_schematic_events()
        assert sum(event["text"] == "sample, 2u" for event in events) == expected
        viewer.ppg_expanded_loops = {}
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(event["text"] == "sample, 2u" for event in events) == 8


def test_loop_counter_list_store_restore_and_reset(tmp_path):
    text = ('define list<loopcounter> counts = {2, 3, 4}\n'
            '"counts.idx = 2"\n0u counts.store\n'
            'first, 1u\nlo to first times counts\n0u counts.res\n'
            'second, 2u\nlo to second times counts\n0u counts.restore\n'
            'third, 3u\nlo to third times counts\n0u counts.inc\n'
            'fourth, 4u\nlo to fourth times counts\n')
    records = program_records(text, tmp_path / "demo.ppg")
    structure = evaluate_program(records, {}, "demo.ppg")
    expanded, truncated = execute_records(records, structure)
    assert not truncated
    assert [row["text"] for row in expanded if "," in row["text"] and not row["text"].startswith("define")] == (
        ["first, 1u"] * 4 + ["second, 2u"] * 2 + ["third, 3u"] * 4 + ["fourth, 4u"] * 2)


def test_branch_before_overlapping_counted_loop_preserves_its_iteration(tmp_path):
    text = ('start, 1u\nif "1 == 1" goto joined\n9u\njoined, 3u\n'
            'slice, 2u\nlo to start times 2\nlo to slice times 3\nexit\n')
    records = program_records(text, tmp_path / "demo.ppg")
    structure = evaluate_program(records, {}, "demo.ppg")
    expanded, truncated = execute_records(records, structure, instruction_limit=100)

    assert not truncated
    assert sum(row["text"] == "slice, 2u" for row in expanded) == 6
    assert sum(row["text"] == "joined, 3u" for row in expanded) == 4


def test_execution_can_extend_a_live_trace_or_cancel_it(tmp_path):
    records = program_records('first, 1u\nlo to first times 2000\nexit\n', tmp_path / "demo.ppg")
    structure = evaluate_program(records, {}, "demo.ppg")
    expected, _ = execute_records(records, structure, instruction_limit=6000)
    prefixes = []

    def extend(limit, expanded):
        prefixes.append(len(expanded))
        return limit + 1000

    actual, truncated = execute_records(records, structure, instruction_limit=1000, extend_limit=extend)
    assert not truncated
    assert actual == expected
    assert len(prefixes) > 1 and prefixes == sorted(set(prefixes))

    def checkpoint():
        if prefixes:
            raise InterruptedError

    prefixes.clear()
    with pytest.raises(InterruptedError):
        execute_records(records, structure, instruction_limit=1000, extend_limit=extend, checkpoint=checkpoint)


def test_saved_topspin_loop_counter_file_and_list_expressions(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "acqus").write_text("##$PULPROG= <demo>\n##$VCLIST= <echoes>\n")
    lists = tmp_path / "lists" / "vc"
    lists.mkdir(parents=True)
    (lists / "echoes").write_text("0\n3\n5\n")
    (tmp_path / "pulseprogram").write_text(
        'define list<loopcounter> counts = <$VCLIST>\n'
        'first, 1u\nlo to first times counts\n'
        '"selection = counts.len * 2 + 2"\n"counts.idx = selection"\n'
        'second, 2u\nlo to second times counts\n'
        'counts.inc\n"l3 = counts.max - counts.idx"\n'
        'third, 3u\nlo to third times l3\n'
        '"$d0 = counts.idx - 1; counts.idx = $d0"\n'
        'fourth, 4u\nlo to fourth times counts[counts.idx - 1]\nexit\n'
    )
    viewer = Preview()
    viewer.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), None)
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    assert {event["target"]: event["count"] for event in events if event["kind"] == "loop"} == {
        "second": 5, "third": 5, "fourth": 3,
    }
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert [round(event["duration"] * 1e6) for event in events if event.get("duration")] == [2] * 5 + [3] * 5 + [4] * 3


def test_collapsed_loop_uses_the_same_count_expression_as_execution(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        "define loopcounter Bands = {$BandCounts[0]}\n"
        "define loopcounter Echoes = {$EchoImages + 1}\n"
        "define list<delay> WaitTimes = {$WaitTimesValues}\n"
        "slice, WaitTimes\n0u WaitTimes.inc\nlo to slice times NSLICES/Bands * Echoes\n"
    )
    raw = {"BandCounts": "( 2 )\n4 1", "EchoImages": "2", "NSLICES": "8",
           "WaitTimesValues": "( 6 )\n0.00001 0.00002 0.00003 0.00004 0.00005 0.00006"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "flash.ppg"),
                                                    raw, "flash.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = False
    events = viewer.build_full_ppg_schematic_events()
    loop = next(event for event in events if event["kind"] == "loop")
    assert loop["count"] == 6
    assert loop["count_token"] == "NSLICES/Bands * Echoes"
    viewer.ppg_loop_iterations = {loop["selection_key"]: 5}
    events = viewer.build_full_ppg_schematic_events()
    assert next(event["duration"] for event in events if event["text"] == "slice, WaitTimes") == pytest.approx(60e-6)

    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    assert sum(event["text"] == "slice, WaitTimes" for event in events) == 6


def test_rare_echo_iteration_uses_acquisition_phase_table(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        "0u ACQ_spatial_phase_1.store\n"
        "echo1, 0u ACQ_spatial_phase_1.restore\n"
        "echo, 20u grad_ramp{0, ACQ_spatial_phase_1*g4, 0}\n"
        "0u ACQ_spatial_phase_1.inc\n"
        "lo to echo times 3\nlo to echo1 times 2\n"
    )
    raw = {"ACQ_spatial_phase_1": "( 3 )\n0 -.5 .75", "ACQ_gradient_amplitude": "( 5 )\n0 0 0 0 20"}
    view = Preview()
    view.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "dtiRARE.ppg"), raw, "dtiRARE.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    view.expand_ppg_loops = False
    events = view.build_full_ppg_schematic_events()
    key = next(event["selection_key"] for event in events if event.get("target") == "echo")
    for iteration, expected in enumerate((0., -10., 15.)):
        view.ppg_loop_iterations = {key: iteration}
        event = next(event for event in view.build_full_ppg_schematic_events() if event["kind"] == "gradient")
        assert view.resolve_ppg_gradient_component(event["gradient_components"][1], 1,
                                                   list_indices=event["gradient_list_indices"]) == expected

    view.ppg_expanded_loops = {key: None}
    events = view.build_full_ppg_schematic_events()
    phase_levels = [view.resolve_ppg_gradient_component(event["gradient_components"][1], 1,
                                                       list_indices=event["gradient_list_indices"])
                    for event in events if event["kind"] == "gradient"]
    assert phase_levels == [0., -10., 15.]


def test_selective_expansion_counts_the_delay_on_each_loop_close(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = "echo, 100u\n50u lo to echo times 3\n"
    view = Preview()
    view.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "timed.ppg"), {}, "timed.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    view.expand_ppg_loops = False
    loop = next(event for event in view.build_full_ppg_schematic_events() if event["kind"] == "loop")
    view.ppg_expanded_loops = {loop["selection_key"]: None}
    events = view.build_full_ppg_schematic_events()
    assert [event["duration"] for event in events] == pytest.approx([100e-6, 50e-6] * 3)
    assert events[-1]["kind"] == "loop" and events[-1]["unfolded"]


def test_precompiled_diffusion_source_uses_available_method_parameters(tmp_path):
    (tmp_path / "pulseprogram.precomp").write_text(
        '# 10 "DwiHead.mod"\n'
        'define delay DwD2 = {$PVM_DwD2}\n'
        'define list<grad_vector> DwSPD1 = {$PVM_DwSpDir}\n'
        'define list<delay> EpiVd = {$PVM_EpiVdList}\n'
        '# 11 "DtiEpi.ppg"\n'
        'direction, DwD2 grad_ramp<magnet_coord>{100*DwSPD1[]}\n'
        'EpiVd EpiVd.inc\n0u DwSPD1.inc\nlo to direction times 2\n'
    )
    (tmp_path / "method").write_text(
        "##$PVM_DwD2=0.005\n##$PVM_DwSpDir=( 2, 3 )\n0.1 0.2 0.3 -0.5 0.06 -0.25\n"
        "##$PVM_EpiVdList=( 2 )\n0.001 0.002\n"
    )
    view = InteractionMixin()
    view.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), "DtiEpi.ppg")
    gradient, delay, _, _ = view.build_full_ppg_schematic_events()
    assert gradient["duration"] == pytest.approx(0.005)
    assert gradient["phase_encode_indices"] == [0, 1]
    assert delay["duration"] == pytest.approx(0.001)
    assert [view.resolve_ppg_gradient_component("100*DwSPD1[]", axis, 1)
            for axis in range(3)] == pytest.approx([-50., 6., -25.])


def test_idle_live_dti_snapshot_runs_acquisition_path(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    (tmp_path / "pulseprogram.precomp").write_text(
        'if (UnusedModule == On)\n{\ndefine delay OptionalDelay = {$ModuleDelay}\n}\n'
        'start, 1m\nmbBlip19, 0u\n0u mbBlipFactor.inc\nlo to mbBlip19 times PVM_MbEpiSegShift\n'
        'lo to start times Repetitions\nif (ACQ_scan_type != Scan_Experiment)\n{\ngoto start\n}\n'
    )
    (tmp_path / "acqp").write_text("##$ACQ_scan_type=No_Experiment\n")
    (tmp_path / "method").write_text("##$PVM_MbEncNBands=1\n##$Repetitions=2\n")
    view = Preview()
    view.pulseProgramStructure = read_pulse_program_structure(str(tmp_path), "DtiEpi.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    events = view.build_full_ppg_schematic_events()
    assert [event["duration"] for event in events if event["duration"]] == [0.001, 0.001]
    assert view.execution_status.startswith("Preview runs")


@pytest.mark.parametrize(("mode", "setup_dim", "expected"), [
    ("Scan_Experiment", "1", [25, 50]),
    ("Setup_Experiment", "1", [0, 0]),
    ("2", None, [0, 0]),
    ("Setup_Experiment", "2", [25, 50]),
])
def test_ppg_setup_mode_zeros_only_marked_gradient_lists(tmp_path, mode, setup_dim, expected):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("grad_zero_for_gs <PE, Directions>\n"
            "define list<grad_scalar> PE = {$PhaseEncoding}\n"
            "define list<grad_vector> Directions = {0, 0.1, 0, 0, 0.2, 0}\n"
            "line, 100u grad_ramp<magnet_coord>{100*PE, 10, 0}\n"
            "100u grad_shape<magnet_coord>{100*Directions[]}\n"
            "PE.inc Directions.inc\nlo to line times 2\nexit\n")
    raw = {"ACQ_scan_type": mode, "PhaseEncoding": "( 2 )\n0.25 0.5"}
    if setup_dim:
        raw["ACQ_SetupDim"] = setup_dim
    view = Preview()
    view.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "FLASH.ppg"), raw, "FLASH.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    view.expand_ppg_loops = True
    events = view.build_full_ppg_schematic_events()
    ramps = [event for event in events if event.get("gradient_command") == "grad_ramp"]
    assert [view.resolve_ppg_gradient_component("100*PE", 0, list_indices=event["gradient_list_indices"])
            for event in ramps] == expected
    assert [view.resolve_ppg_gradient_component("10", 1, list_indices=event["gradient_list_indices"])
            for event in ramps] == [10, 10]
    waveforms = [event["compiled_gradient_samples"][1, 0]
                 for event in events if event.get("gradient_command") == "grad_shape"]
    assert waveforms == ([10, 20] if expected[0] else [0, 0])
    assert view.pulseProgramStructure["parameters"]["PhaseEncoding"] == [.25, .5]


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("mode", ["1", "Setup_Experiment", "2"])
def test_ppg_setup_goto_previews_one_sequence_cycle(tmp_path, expand, mode):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ("subroutine SetupGoTo(any label)\n{\nif (ACQ_scan_type != Scan_Experiment)\n{\ngoto label\n}\n}\n"
            "10u\nstart, 100u\nsubr SetupGoTo(start)\n"
            "if (ACQ_scan_type == Scan_Experiment)\n{\n200u\n}\nexit\n")
    records = expand_subroutines(program_records(text, tmp_path / "program.ppg"))
    view = Preview()
    view.pulseProgramStructure = evaluate_program(records, {"ACQ_scan_type": mode}, "program.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    view.expand_ppg_loops = expand
    events = view.build_full_ppg_schematic_events()
    durations = [10e-6, 100e-6, 200e-6] if mode == "1" else [10e-6, 100e-6]
    assert [event["duration"] for event in events if event["duration"]] == pytest.approx(durations)
    assert ("one setup cycle" in view.execution_status) == (mode != "1")


def test_ppg_bounded_setup_goto_advances_program_lists(tmp_path):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = ("subroutine SetupGoTo(any label)\n{\nif (ACQ_scan_type != Scan_Experiment)\n{\ngoto label\n}\n}\n"
            "define list<delay> waits = {$WaitList}\n0u waits.res\nfirst, waits\n"
            "0u waits.inc\nsubr SetupGoTo(first)\nexit\n")
    records = expand_subroutines(program_records(text, tmp_path / "program.ppg"))
    view = Preview()
    view.pulseProgramStructure = evaluate_program(
        records, {"ACQ_scan_type": "Setup_Experiment", "WaitList": "( 3 )\n0.00005 0.0001 0.00015"},
        "program.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    view.expand_ppg_loops = True
    view.ppg_setup_cycles = 4
    view.ppg_setup_boundaries = True
    events = view.build_full_ppg_schematic_events()
    assert [event["duration"] for event in events if event["duration"]] == pytest.approx([50e-6, 100e-6, 150e-6, 50e-6])
    assert [event["duration"] for event in events if event.get("setup_boundary")] == [0.] * 4
    assert "4 setup cycles" in view.execution_status


def test_executed_gradient_lists_advance_independently(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        "define list<grad_vector> DwSPD1 = {$Directions}\n"
        "define list<grad_scalar> Scale = {$Scales}\n"
        "define list<grad_shape> Shape = {1, 0.5}\n"
        "0u DwSPD1.dec\n"
        "direction, 100u grad_ramp<magnet_coord>{100*DwSPD1[]}\n"
        "50u grad_shape{0, Scale*Shape(), 0}\n"
        "0u DwSPD1.inc Scale.inc\nlo to direction times 3\n"
    )
    raw = {"Directions": "( 3, 3 )\n0 0 0 0.1 0.2 0.3 0.4 0.5 0.6", "Scales": "( 2 )\n7 11"}
    view = Preview()
    view.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "DtiEpi.ppg"), raw, "DtiEpi.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    events = view.build_full_ppg_schematic_events()
    ramps = [event for event in events if event.get("gradient_command") == "grad_ramp"]
    actual = [[view.resolve_ppg_gradient_component("100*DwSPD1[]", axis,
                list_indices=ramp["gradient_list_indices"]) for axis in range(3)] for ramp in ramps]
    assert actual == [[40., 50., 60.], [0., 0., 0.], [10., 20., 30.]]
    shapes = [event["compiled_gradient_samples"][1].tolist() for event in events
              if event.get("gradient_command") == "grad_shape"]
    assert shapes == [[7., 3.5], [11., 5.5], [7., 3.5]]


def test_source_gradient_shapes_follow_the_builtin_plusminus_list(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        "define list<grad_shape> SliceRamp = {$Samples}\n"
        "slice, 50u grad_shape{0,0,SliceRamp()*plusminus}\n"
        "0u plusminus.inc\nlo to slice times 2\n"
    )
    view = Preview()
    view.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "slice.ppg"),
                                                  {"Samples": "( 2 )\n10 20"}, "slice.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    waveforms = [event["compiled_gradient_samples"][2].tolist() for event in view.build_full_ppg_schematic_events()
                 if event.get("gradient_command") == "grad_shape"]
    assert waveforms == [[10., 20.], [-10., -20.]]

    view.expand_ppg_loops = False
    events = view.build_full_ppg_schematic_events()
    loop = next(event for event in events if event["kind"] == "loop")
    view.ppg_loop_iterations = {loop["selection_key"]: 1}
    events = view.build_full_ppg_schematic_events()
    assert events[0]["compiled_gradient_samples"][2].tolist() == [-10., -20.]


def test_ppg_trajectory_b0_gradients_respect_explicit_coordinates_and_interleaves(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("define list<grad_scalar> PVM_TrajInt1r\n"
            "define list<grad_shape> shape = {0.5, 1}\n"
            "readout, 100u grad_shape<xyzb0, rps_coord>{PVM_TrajInt1r*shape(),0,0,10*PVM_TrajInt1r*shape()}\n"
            "100u grad_shape<xyzb0, magnet_coord>{PVM_TrajInt1r*shape(),0,0,500*shape()}\n"
            "100u grad_shape<xyzb0>{PVM_TrajInt1r*shape(),0,0,500*shape()}\n"
            "PVM_TrajInt1r.inc\nlo to readout times 2\n")
    raw = {"PVM_TrajInt1r": "( 2 )\n20 40", "ACQ_GradientMatrix": "( 1, 3, 3 )\n0 0 -1 1 0 0 0 -1 0",
           "ACQ_grad_matrix": "( 1, 3, 3 )\n1 0 0 0 1 0 0 0 1"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "trajectory.ppg"), raw, "trajectory.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True

    def endpoints():
        return [event["compiled_gradient_samples"][:, -1].tolist() for event in viewer.build_full_ppg_schematic_events()
                if event["kind"] == "gradient"]

    viewer.expand_ppg_loops = True
    assert endpoints() == [[0, 0, -20], [20, 0, 0], [0, 0, -20], [0, 0, -40], [40, 0, 0], [0, 0, -40]]
    viewer.expand_ppg_loops = False
    loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
    viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    assert endpoints() == [[0, 0, -40], [40, 0, 0], [0, 0, -40]]
    for event, b0 in zip([event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"],
                         [[200, 400], [250, 500], [250, 500]], strict=True):
        assert event["b0_samples"].tolist() == b0


@pytest.mark.parametrize("expand", [True, False])
def test_direct_vector_parameter_resolves_magnet_coordinate_ramps(tmp_path, expand):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("0u SlabGrad.res\n"
            "slab, 100u grad_ramp<magnet_coord>{SlabGrad[]}\n"
            "0u SlabGrad.inc\nlo to slab times 2\nexit\n")
    raw = {"SlabGrad": "( 2, 3 )\n4 0 2 0 -7 1",
           "ACQ_grad_matrix": "( 1, 3, 3 )\n0 0 -1 1 0 0 0 -1 0"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "sat.ppg"), raw, "sat.ppg")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = expand
    if not expand:
        loop = next(event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "loop")
        viewer.ppg_loop_iterations = {loop["selection_key"]: 1}
    ramps = [event for event in viewer.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    expected = [[4., 0., 2.], [0., -7., 1.]]
    assert [ramp["programmed_gradient_targets"][:, 0].tolist() for ramp in ramps] == (
        expected if expand else expected[1:])


def test_selected_gradient_matrix_rotates_logical_waveforms_and_ramps(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = (
        "define list<grad_shape> Shape = {7, 11}\n"
        "grad_matrix.res\n"
        "slice, 50u grad_shape{0,0,Shape()}\n"
        "20u grad_ramp<rps_coord>{0,20,0}\n"
        "30u grad_ramp<magnet_coord>{0,20,0}\n"
        "grad_matrix.inc\nlo to slice times 2\n"
    )
    view = Preview()
    view.expand_ppg_loops = False
    raw = {"ACQ_grad_matrix": "( 2, 3, 3 )\n1 0 0 0 1 0 0 0 1  0 0 -1 1 0 0 0 -1 0"}
    view.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "rotation.ppg"),
                                                  raw, "rotation.ppg")
    view.pulseProgramStructure["execute_counted_loops"] = True
    events = view.build_full_ppg_schematic_events()
    assert events[0]["compiled_gradient_samples"].tolist() == [[0., 0.], [0., 0.], [7., 11.]]
    loop = next(event for event in events if event["kind"] == "loop")
    view.ppg_loop_iterations = {loop["selection_key"]: 1}
    events = view.build_full_ppg_schematic_events()
    assert events[0]["compiled_gradient_samples"].tolist() == [[0., 0.], [-7., -11.], [0., 0.]]
    assert events[1]["programmed_gradient_targets"].tolist() == [[20.], [0.], [0.]]
    assert events[2]["programmed_gradient_targets"].tolist() == [[0.], [20.], [0.]]


def test_epi_trajectory_gradient_transform_maps_slice_and_read_onto_read_axis(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = "20u grad_ramp{4,5,6}\n"
    raw = {"ACQ_GradientMatrix": "( 1, 3, 3 )\n0 1 0  0 0 0  0 1 0",
           "PVM_EpiAdjustMode": "3"}
    preview = Preview()
    preview.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "trajectory.ppg"),
                                                     raw, "trajectory.ppg")
    event, = preview.build_full_ppg_schematic_events()
    assert event["programmed_gradient_targets"].tolist() == [[0.], [10.], [0.]]


def test_spatial_profile_gradient_transform_keeps_active_axes(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = "20u grad_ramp{4,5,0}\n"
    raw = {"ACQ_GradientMatrix": "( 1, 3, 3 )\n0 0 1  0 1 0  0 0 0",
           "ACQ_dim": "1", "ACQ_dim_desc": "( 1 )\nSpatial"}
    preview = Preview()
    preview.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "profile.ppg"),
                                                     raw, "profile.ppg")
    event, = preview.build_full_ppg_schematic_events()
    assert event["programmed_gradient_targets"].tolist() == [[0.], [5.], [4.]]


def test_trajectory_prescan_applies_each_masked_gradient_matrix(tmp_path):
    class Preview(ProgramExecutionView, ProgramGradientView, InteractionMixin):
        pass

    text = ("define list<grad_shape> shape = {0.5, 1}\n"
            "profile, 100u grad_shape<xyzb0>{4*shape(),5*shape(),0,6*shape()}\n"
            "grad_matrix.inc\nlo to profile times 2\n")
    raw = {"ACQ_GradientMatrix": "( 2, 3, 3 )\n1 0 0 0 0 0 0 0 0  0 0 0 0 -1 0 0 0 0"}
    preview = Preview()
    preview.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "trajectory.ppg"),
                                                     raw, "trajectory.ppg")
    preview.pulseProgramStructure["execute_counted_loops"] = True
    preview.expand_ppg_loops = True
    profiles = [event for event in preview.build_full_ppg_schematic_events() if event["kind"] == "gradient"]
    assert [event["compiled_gradient_samples"][:, -1].tolist() for event in profiles] == [[4, 0, 0], [0, -5, 0]]
    assert [event["b0_samples"].tolist() for event in profiles] == [[3, 6], [3, 6]]


def test_continued_gradient_instruction_keeps_its_source_line(tmp_path):
    program = "20u grad_ramp<magnet_coord>{1,\n 2,\n 3}\n30u grad_off\n"
    records = program_records(program, tmp_path / "trajectory.ppg")
    assert [record["text"] for record in records] == [
        "20u grad_ramp<magnet_coord>{1, 2, 3}", "30u grad_off",
    ]
    assert [record["line"] for record in records] == [1, 4]


@pytest.mark.parametrize("start", ["START_NEXT_SCAN", "setrtp1|0"])
def test_ppg_parallel_receiver_carrier_and_sgu_power(tmp_path, start):
    class Preview(ProgramExecutionView, InteractionMixin):
        pass

    text = (
        "define list<power> sgu={ dBo $TxLevels }\n"
        "0u sgu.inc\n"
        "ADC_INIT_(job0, ph0, ph0)\n"
        f"(p0 sgu ph1):f1 (aq_job0 {start}):f1\n"
        "0u ADC_END_(job0)\n"
        "exit\nph0=0\nph1=1\n"
    )
    raw = {"P": "( 1 )\n20", "TxLevels": "( 2 )\n-6 -4.5",
           "ACQ_jobs": "( 1 )\n(16, 1, 0, 1, 1, 100000, 0, 1, <job0>)"}
    viewer = Preview()
    viewer.pulseProgramStructure = evaluate_program(program_records(text, tmp_path / "demo"), raw, "demo")
    viewer.pulseProgramStructure["execute_counted_loops"] = True
    viewer.expand_ppg_loops = True
    events = viewer.build_full_ppg_schematic_events()
    event, = (event for event in events if event["kind"] == "rf")
    pulse, = event["rf_pulses"]
    assert pulse["rf_shape"] is None
    assert pulse["rf_programmed_power"] == (-4.5, "dBo")
    assert pulse["duration"] == pytest.approx(20e-6)
    assert event["adc_gate"] == event["duration"] == pytest.approx(80e-6)
    assert event["pv_receiver_action"][0] == "start"
    assert event["adc_phase"] == ("ph0", 0.)
