from pathlib import Path

from simview_app.pulse_program.ppg_source import evaluate_program, program_records
from simview_app.schematic_preview import plan_schematic_events


def test_epi_loop_navigation_without_combined_waveform():
    records = program_records(
        "start, 10u\nloop PVM_EpiEchoCounter\n{\n20u\n}\nlo to start times 2\nexit\n", Path("epi.mod"),
    )
    structure = evaluate_program(records, {"PVM_EpiEchoCounter": "3"}, "echo.ppg")
    structure["execute_counted_loops"] = True
    for expand, copies in ((False, 1), (True, 2)):
        events, _, _, _ = plan_schematic_events(structure, (expand, {}, {}))
        assert sum(event["text"] == "20u" for event in events) == 3 * copies
        assert "expand_epi_loops" not in structure
        if not expand:
            outer, = (event for event in events if "selection_key" in event)
            assert outer["count"] == 2
