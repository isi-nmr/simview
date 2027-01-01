"""Adapt the pulse-program interpreter to the schematic viewer."""

from .pulse_program.ppg_events import ProgramEvents
from .pulse_program.ppg_execution import (
    MAX_INSTRUCTIONS, MODULE_MARKER, execute_records, fold_counter_blocks, fold_linear_counter_loops,
    use_compiled_epi_train,
)
from .pulse_program.ppg_gradients import ProgramGradientView, with_gradient_list_indices
from .pulse_program.ppg_signals import TRIGGER_JUMP, describe_trigger_branch


class ProgramExecutionView:
    """Keep schematic rendering available when a live program cannot be expanded."""

    def select_active_ppg_records(self, records, parameters, compiled_lines=()):
        self.unresolved_condition = None
        live = self.pulseProgramStructure.get("execute_counted_loops")
        if live:
            records = [record for record in records
                       if record["text"].partition(";")[0].strip() or MODULE_MARKER.match(record["text"].lstrip())]
        if live and parameters.get("ACQ_scan_type") in ("No_Experiment", 0):
            # An idle editor has an assembled scan but no active acquisition.
            parameters = {**parameters, "ACQ_scan_type": "Scan_Experiment"}
        collapsed = live and not getattr(self, "expand_ppg_loops", True)
        relation_lists = {*self.pulseProgramStructure.get("loop_counter_lists", ()),
                          *self.pulseProgramStructure.get("timed_relation_lists", ()),
                          *(name for name, _ in self.pulseProgramStructure.get("rf_phase_lists", {}))}
        planned = fold_counter_blocks(records, parameters, relation_lists) if live else records
        selected = super().select_active_ppg_records(planned, parameters, compiled_lines)
        if not live:
            return selected
        selected = fold_linear_counter_loops(selected)
        setup_cycle = any(record.get("setup_cycle_end") for record in selected)
        setup_status = "Preview shows one setup cycle. The scanner repeats it until setup ends."
        if collapsed:
            trigger = next((match for record in selected
                            if (match := TRIGGER_JUMP.fullmatch(record["text"].partition(";")[0].strip()))), None)
            if self.unresolved_condition is not None:
                self.execution_status = f"Schematic preview. Unresolved condition {self.unresolved_condition}."
            elif trigger:
                self.execution_status = f"Schematic preview. {describe_trigger_branch(trigger)}."
            elif setup_cycle:
                self.execution_status = setup_status + " Time measurements cover displayed iterations."
            else:
                self.execution_status = "Time measurements cover displayed iterations. Right-click a loop label to expand it."
            return selected
        try:
            if self.unresolved_condition is not None:
                raise ValueError(f"Unresolved condition {self.unresolved_condition}")
            instruction_limit = getattr(self, "ppg_instruction_limit", MAX_INSTRUCTIONS)
            cycles = getattr(self, "ppg_setup_cycles", 1)
            extend_limit = getattr(self, "ppg_extend_instruction_limit", None)
            record_sink = getattr(self, "ppg_record_sink", None)
            expanded, truncated = execute_records(selected, self.pulseProgramStructure,
                                                  instruction_limit=instruction_limit, setup_cycles=cycles,
                                                  checkpoint=getattr(self, "ppg_execution_checkpoint", None),
                                                  extend_limit=extend_limit,
                                                  trigger_decision=getattr(self, "ppg_trigger_decision", None),
                                                  setup_boundaries=getattr(self, "ppg_setup_boundaries", False),
                                                  record_sink=record_sink)
            if truncated:
                self.execution_status = "Showing the start of the sequence. " + (
                    "Pulse-program execution reached its instruction limit." if extend_limit is not None
                    else f"Preview limit is {instruction_limit:,} instructions.")
            elif setup_cycle:
                self.execution_status = setup_status if cycles == 1 else f"Preview shows {cycles} setup cycles."
            elif expanded is not selected:
                self.execution_status = "Preview runs the counted loops with the current method values."
            else:
                self.execution_status = "Preview uses the current method values."
            return self.bind_executed_gradient_lists(expanded)
        except ValueError as error:
            if getattr(self, "ppg_record_sink", None) is not None:
                raise
            self.execution_status = f"Schematic preview. {error}."
            return (super().select_active_ppg_records(records, parameters, compiled_lines)
                    if planned is not records else selected)

    def bind_executed_gradient_lists(self, records, *, continuation=None):
        structure = self.pulseProgramStructure
        lists = set(structure.get("gradient_scalar_lists", ())) | set(structure.get("gradient_vector_lists", ()))
        lists.update(structure.get("shim_vector_widths", {}))
        if "grad_matrix" in structure["parameters"]:
            lists.add("grad_matrix")
        return with_gradient_list_indices(records, structure["parameters"], lists, continuation=continuation)

    def note_unresolved_ppg_condition(self, expression):
        self.unresolved_condition = expression


class SchematicExecutionView(ProgramExecutionView):
    """Keep the entire EPI train visible even without a combined waveform."""

    def build_full_ppg_schematic_events(self):
        events = super().build_full_ppg_schematic_events()
        structure = self.pulseProgramStructure
        if (structure.get("execute_counted_loops") and use_compiled_epi_train(structure)
                and any(event["kind"] == "loop" and not event["expanded"]
                        and event["source"].casefold() == "epi.mod"
                        and event["count_token"] == "PVM_EpiEchoCounter"
                        and (event["count"] or 0) > 1 for event in events)):
            # The compact interpreter left a single body for the waveform
            # builder, but the renderer could not combine this readout.
            # Retry via ordinary parallel EPI execution on a private copy.
            self.pulseProgramStructure = {**structure, "expand_epi_loops": True}
            try:
                return super().build_full_ppg_schematic_events()
            finally:
                self.pulseProgramStructure = structure
        return events


class ProgramPreview(SchematicExecutionView, ProgramGradientView, ProgramEvents):
    """Expand a program and resolve its gradient waveforms without GUI state."""
