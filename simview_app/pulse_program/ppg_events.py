"""Build schematic and simulation events from selected pulse-program records.

This stage resolves delays, RF and gradient actions, receiver gates and loop
markers. It accepts both complete programs and successive execution windows.
"""

import ast
from bisect import bisect_left
from collections.abc import Collection
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from utils.simUtilsBrkr import build_compiled_epi_waveform

from .ppg_acquisition import (
    ACQUIRE, ADC_END, ADC_GATE, ADC_SETUP, ADC_SWITCH, SCAN_TAG_COUNTERS, TOPSPIN_PRESCAN_ACTIONS,
    TOPSPIN_PULSE_PHASE, attach_receiver_gates, receiver_gain_changes,
)
from .ppg_decoupling import rf_control_actions, rf_control_delay
from .ppg_execution import MAX_INSTRUCTIONS, MODULE_MARKER, independent_channel_blocks
from .ppg_gradients import gradient_binary, indexed_parameter, with_gradient_list_indices
from .ppg_signals import (
    ROTOR_OPERATION, TRIGGER_JUMP, TRIGGER_WAIT, execution_control, nco_reset_labels,
    realtime_output_labels, realtime_update_labels, rotor_trigger_input, trigger_label,
)
from ..ppg_loop_navigation import bind_executed_pointer_positions, rf_shape_list_positions, select_loop_records
from .ppg_loops import (
    ALIAS, ASSIGNMENT, LEADING_DURATION, SHIM_RAMP, collect_ppg_loops, duration_base,
    gradient_duration_option, numeric_value, ppg_frequency_offsets, resolve_loop_count,
)
from .ppg_phases import assign_rf_phases
from .ppg_rf import FIXED_PULSE, rf_trains, schedule_rf_trains, watts_power

_PPG_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_PPG_DELAY_NAME = re.compile(r"[A-Za-z_]\w*")
_PPG_PREDICATE_PARAMETER = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?:\s*\[\s*(?:\d+|[A-Za-z_]\w*)\s*\])*"
_PPG_PREDICATE_NUMBER = re.compile(rf"[-+]?{_PPG_NUMBER}")
_PPG_PREDICATE_OPERAND = rf"{_PPG_PREDICATE_PARAMETER}|{_PPG_PREDICATE_NUMBER.pattern}"
_PPG_PREDICATE = re.compile(
    rf"({_PPG_PREDICATE_OPERAND})(?:\s*(==|!=|[<>](?:\s*=)?)\s*({_PPG_PREDICATE_OPERAND}))?"
)
_PPG_SWITCH_VALUES = {
    "off": 0, "no": 0, "false": 0, "on": 1, "yes": 1, "true": 1,
    "no_experiment": 0, "scan_experiment": 1, "setup_experiment": 2,
}
TIME_LITERAL = re.compile(rf"{_PPG_NUMBER}(?:ns?|us?|ms?|s)?", re.IGNORECASE)
_PPG_GRADIENT_POINT = re.compile(r"\bgrad_(?:ramp|shape|off)\b", re.IGNORECASE)
_PPG_POLARITY_LIST = re.compile(r"\bplusminus\b", re.IGNORECASE)
_PPG_TIME_FACTORS = {"n": 1e-9, "u": 1e-6, "m": 1e-3, "s": 1.0}
_PPG_MAX_GRADIENT_VARIANTS = 9


@lru_cache(maxsize=1024)
def ppg_delay_expression(expression: str) -> ast.Expression:
    if _PPG_DELAY_NAME.fullmatch(expression):
        return ast.Expression(ast.Name(id=expression))
    converted = re.sub(
        rf"(?<![\w.])({_PPG_NUMBER})\s*(ns?|us?|ms?|s)\b",
        lambda match: f"({match[1]}*{_PPG_TIME_FACTORS[match[2][0].casefold()]})",
        expression.strip(), flags=re.IGNORECASE,
    )
    return ast.parse(converted, mode="eval")


@lru_cache(maxsize=1024)
def ppg_gradient_expression(expression: str) -> ast.Expression:
    return ast.parse(expression.replace("[]", "").strip(), mode="eval")


class ProgramEvents:
    """Resolve physical events without importing the Qt viewer."""

    def get_acquisition_window_details(self):
        return [dict(item) for item in self.__dict__.get("acquisitionWindowDetails", ())]

    def build_full_ppg_schematic_events(self) -> list[dict]:
        structure = getattr(self, "pulseProgramStructure", {})
        checkpoint = getattr(self, "ppg_execution_checkpoint", None)
        if checkpoint is not None:
            checkpoint()
        # pulseprogram.precomp is already in compiler/execution order. Do not
        # sort it by source line: included module bodies deliberately jump
        # between files and may revisit the same source location.
        records = list(structure.get("records", []))
        active_records = self.select_active_ppg_records(
            records, {**structure.get("parameters", {}), **structure.get("loop_values", {})},
            structure.get("compiled_lines", ()),
        )
        return self.build_ppg_events_from_records(active_records)

    def build_ppg_events_from_records(self, active_records, *, timing_only=False) -> list[dict]:
        """Render a resolved execution trace or the prefix before a runtime branch."""
        structure = self.pulseProgramStructure
        records = structure.get("records", ())
        checkpoint = getattr(self, "ppg_execution_checkpoint", None)
        loop_aliases = {}
        delay_aliases = {}
        pulse_lists = structure.get("compiled_pulse_lists", {})
        pulse_names = set(pulse_lists)
        delay_names = {"de", *(name.casefold() for name in structure.get("delay_names", []))}
        for record in records:
            code = str(record.get("text", "")).partition(";")[0].strip()
            if alias := ALIAS.fullmatch(code):
                loop_aliases[alias[1]] = alias[2].strip()
            if pulse := re.match(r"define\s+pulse\s+(\w+)\b", code, re.IGNORECASE):
                pulse_names.add(pulse[1].casefold())
            declaration = re.fullmatch(r"define\s+delay\s+(\w+)(?:\s*=\s*(.+))?", code, re.IGNORECASE)
            if declaration:
                name, expression = declaration.groups()
                delay_names.add(name.casefold())
                if expression and "$" not in expression:
                    delay_aliases[name.casefold()] = expression.strip("{} ")
            delay_alias = re.match(
                r'"?\s*([A-Za-z_]\w*)\s*=\s*([^";]+)"?$',
                code,
            )
            if delay_alias:
                name, expression = delay_alias.groups()
                if not re.fullmatch(r"ph\d+", name, re.IGNORECASE):
                    delay_aliases[name.casefold()] = expression.strip()
        loops = collect_ppg_loops(active_records, structure, loop_aliases)
        if structure.get("execute_counted_loops") and not getattr(self, "expand_ppg_loops", True):
            expanded = getattr(self, "ppg_expanded_loops", {})
            try:
                active_records, loops, rejected, truncated = select_loop_records(
                    active_records, loops, structure, loop_aliases, getattr(self, "ppg_loop_iterations", {}),
                    expanded, follow_jumps=getattr(self, "unresolved_condition", None) is None,
                )
            except ValueError as error:
                self.execution_status = f"Schematic preview. {error}."
                active_records, loops, _, _ = select_loop_records(
                    active_records, loops, structure, loop_aliases, getattr(self, "ppg_loop_iterations", {}),
                    {}, follow_jumps=False,
                )
            else:
                for key in rejected:
                    expanded.pop(key, None)
                if truncated:
                    self.execution_status = "Showing the start of the sequence. Conditional preview reached its execution limit."
                elif rejected:
                    self.execution_status = (
                        f"Selected loop stays collapsed. Expansion would exceed the {MAX_INSTRUCTIONS:,}-instruction preview limit."
                    )
        continuation = getattr(self, "ppg_render_continuation", None)
        active_records = bind_executed_pointer_positions(
            active_records, structure, loop_aliases,
            continuation=None if continuation is None else continuation.setdefault("pointers", {}),
        )
        if checkpoint is not None:
            checkpoint()
        frequency_offsets = ppg_frequency_offsets(
            active_records, loops, structure.get("frequency_lists_hz", {}), structure, loop_aliases,
        )

        def is_delay(token: str | None) -> bool:
            if token is None:
                return False
            name = duration_base(token).casefold()
            return bool(TIME_LITERAL.fullmatch(name) or re.fullmatch(r"d\d+", name)
                        or name in delay_names or name in delay_aliases)

        power_lists = structure.get("power_program_lists", {})

        @lru_cache(maxsize=1024)
        def parse_rf_train(code):
            return rf_trains(code, pulse_names, is_delay, pulse_lists, power_lists)

        parse_rf_control = lru_cache(maxsize=1024)(rf_control_actions)
        parse_duration_token = lru_cache(maxsize=1024)(self.get_ppg_duration_token)
        parse_shim_command = lru_cache(maxsize=1024)(SHIM_RAMP.search)

        @lru_cache(maxsize=1024)
        def parse_actions(code):
            jump = TRIGGER_JUMP.fullmatch(code)
            return (ADC_SWITCH.search(code), jump, TRIGGER_WAIT.search(code) if not jump else None,
                    ROTOR_OPERATION.search(code), execution_control(code),
                    tuple(realtime_output_labels(code)), tuple(realtime_update_labels(code)),
                    tuple(nco_reset_labels(code)) if "reset" in code.lower() else ())

        @lru_cache(maxsize=1024)
        def source_is_epi(source):
            return Path(source).name.lower() == "epi.mod"

        @lru_cache(maxsize=1024)
        def instruction_code(text):
            return text.partition(";")[0].strip()

        def loop_event(index: int, *, expanded: bool = False) -> dict:
            loop = loops[index]
            record = active_records[loop["source_record_index"]]
            text = str(record["text"])
            token = parse_duration_token(text)
            duration = (self.resolve_ppg_duration(token, delay_aliases, list_indices=record.get("loop_list_indices"),
                                                  runtime_timing=record.get("runtime_timing"))
                        if token else None)
            return {
                **loop, "kind": "loop", "record_index": index, "expanded": expanded,
                "line": record["line"], "source": record.get("source", ""), "text": record.get("source_text", text),
                "loop_label": record.get("loop_label"),
                "duration": duration,
                "duration_token": token if is_delay(token) else None,
                "rf_active": record.get("rf_active", ()),
                "cpd_clock": record.get("cpd_clock", ()),
            }

        events: list[dict] = []
        module_stack: list[str] = [] if continuation is None else continuation.setdefault("modules", [])
        gradient_order = 0
        epi_readouts: dict[int, tuple[int, dict | None]] = {}
        codes = [instruction_code(record["text"]) for record in active_records]
        for index, record in enumerate(active_records):
            if not source_is_epi(str(record.get("source", ""))):
                continue
            adc_job = re.search(r"\badc_job(\d+)\b", codes[index], re.IGNORECASE)
            if adc_job:
                readout = self.build_ppg_epi_readout(active_records, index, adc_job.group(1), delay_aliases, loop_aliases)
                if readout is not None:
                    epi_readouts[index] = readout
        # Without the original method, both ramp branches may be selected.
        # A compiled waveform or a complete XML readout identifies the selected branch.
        use_resolved_epi_branch = (
            "PVM_EpiRampMode" not in structure.get("parameters", {})
            and any(event is not None for _, event in epi_readouts.values())
        )
        omitted_records = {
            index
            for start, (stop, readout) in epi_readouts.items()
            if use_resolved_epi_branch and readout is None
            for index in range(start, stop + 1)
        }
        # Match the compiler's instruction order before replacing the EPI
        # commands with one readout event. Hardware groff uses no table point.
        point_targets = structure.get("ramped_gradient_targets", ())
        channel_tracks, channel_joins = independent_channel_blocks(codes)
        rotor_input = rotor_trigger_input(codes)
        shim_commands = [parse_shim_command(code) for code in codes]
        polarity_varies = any(re.search(r"\bplusminus\s*\.(?:inc|dec)\b", code, re.IGNORECASE) for code in codes)
        point_records = [
            index for index, code in enumerate(codes) if index not in omitted_records
            and not re.match(r"define\b", code, re.IGNORECASE) and _PPG_GRADIENT_POINT.search(code)
            and not (shim_commands[index] and shim_commands[index][1].casefold() == "grad_ramp")
        ]
        original_points = {index: active_records[index].get("original_record_index", index) for index in point_records}
        point_order = {index: point for point, index in enumerate(dict.fromkeys(original_points.values()))}
        point_indices = ({index: point_order[original] for index, original in original_points.items()}
                         if len(point_order) == len(point_targets) else {})
        waveforms = structure.get("sampled_gradient_points", {})
        b0_points = structure.get("compiled_b0_points", {})
        saved_gradients = structure.get("saved_gradient_source", {})
        saved_pointers = with_gradient_list_indices(
            active_records, saved_gradients["parameters"],
            set(saved_gradients["gradient_scalar_lists"]) | saved_gradients["shim_vector_widths"].keys(),
        ) if saved_gradients else active_records
        shim_context = saved_gradients or structure
        saved_delays = saved_gradients.get("compiled_delays", {})
        gcon_blocks = {}
        for control, code in enumerate(codes):
            if not re.search(r"\bgc_control$", code, re.IGNORECASE):
                continue
            opening = next((i for i in range(control + 1, len(codes)) if codes[i]), None)
            if opening is None or codes[opening] != "{":
                continue
            depth = 1
            for index in range(opening + 1, len(codes)):
                depth += (codes[index] == "{") - (codes[index] == "}")
                if depth == 0:
                    break
                gcon_blocks[index] = control
        epi_readout_end = -1
        receiver_gain_lists = structure.get("receiver_gain_lists", {})
        rf_positions = rf_shape_list_positions(active_records, structure, loop_aliases)
        for record_index, (record, shape_positions) in enumerate(zip(active_records, rf_positions, strict=True)):
            if checkpoint is not None and record_index % 1024 == 0:
                checkpoint()
            list_indices = record.get("loop_list_indices")
            if record_index <= epi_readout_end:
                continue
            if record.get("setup_boundary"):
                events.append({**record, "kind": "flow", "duration": 0.0, "record_index": record_index})
                continue
            if record_index in channel_joins:
                events.append({**record, "kind": "flow", "duration": 0.0, "record_index": record_index,
                               "channel_join": True})
                continue
            if record_index in epi_readouts:
                end_index, readout = epi_readouts[record_index]
                if readout is not None or use_resolved_epi_branch:
                    epi_readout_end = end_index
                    if readout is not None:
                        readout.update(record_index=record_index, end_record_index=end_index)
                        if record.get("pv_dummy_scan"):
                            readout["pv_dummy_scan"] = True
                        events.append(readout)
                        events.extend(
                            loop_event(index, expanded=True)
                            for index in range(record_index + 1, end_index + 1) if index in loops
                        )
                    continue
            if record_index in loops:
                events.append(loop_event(record_index))
                continue
            text = str(record.get("text", "")).strip()
            lowered = text.lower()
            code = codes[record_index]
            shim_ramp = shim_commands[record_index]
            legacy_shim = shim_ramp and shim_ramp[1].casefold() == "grad_ramp"
            if marker := MODULE_MARKER.match(text):
                if marker[1].casefold() == "begin":
                    module_stack.append(marker[2])
                elif module_stack:
                    module_stack.pop()
                continue
            if not text or text.startswith(";") or re.match(r"define\b", lowered) or text in {"{", "}"}:
                continue
            (receiver_switch, trigger_jump, trigger_wait, rotor_operation, control_action,
             outputs, realtime_updates, nco_resets) = parse_actions(code)
            if (not trigger_jump and lowered.startswith(("if", "else", '"'))) or re.match(r"\w+\s*=", text):
                continue
            label_match = re.match(r"([A-Za-z_]\w*)\s*,", text)
            label = label_match.group(1) if label_match else None
            duration_token = parse_duration_token(text)
            subroutine_match = re.search(r"\bsubr\s+(\w+)", text, re.IGNORECASE)
            receiver_phase_setups = record.get("runtime_receiver_phase_setups", ())
            message = record.get("program_message")
            gain_changes = (tuple(receiver_gain_changes(code, receiver_gain_lists, list_indices or {}))
                            if receiver_gain_lists else ())
            rf_commands = parse_rf_control(code)
            trains = parse_rf_train(record.get("rf_track_code", code))
            if phase_setup := record.get("runtime_phase_setup"):
                phase_delays = {token: self.resolve_ppg_duration(
                    token, delay_aliases, list_indices=list_indices, runtime_timing=record.get("runtime_timing"))
                    for token in phase_setup[0]}
                duration_token = max(phase_delays, key=lambda token: (
                    phase_delays[token] is None, phase_delays[token] or 0.0))
                kind = "rf" if trains else "delay"
            elif not legacy_shim and (_PPG_GRADIENT_POINT.search(code) or re.search(r"\bgroff\b", code, re.IGNORECASE)):
                kind = "gradient"
            elif trains or re.search(r"\((?:\s*p\d+\b[^)]*|[^)]*:[^)]*)\)\s*:f\d", text, re.IGNORECASE):
                kind = "rf"
            elif any(command.search(codes[record_index]) for command in (ACQUIRE, ADC_GATE, ADC_END, ADC_SETUP)):
                kind = "acquisition"
            elif record.get("topspin_dwell_actions"):
                kind = "delay" if is_delay(duration_token) else "acquisition"
                if kind == "acquisition":
                    duration_token = None
            elif rf_commands:
                kind = "rf_control"
            elif (receiver_switch or receiver_phase_setups or gain_changes or message or record.get("topspin_adc_delay_group")
                  or trigger_jump or trigger_wait or outputs or realtime_updates or nco_resets or shim_ramp
                  or rotor_operation or control_action):
                kind = "delay"
            elif subroutine_match:
                # pulseprogram.precomp expands the called body immediately
                # after this line. The call itself has no duration or physical
                # waveform and would make disabled modules look active.
                continue
            elif is_delay(duration_token):
                kind = "delay"
            elif record.get("topspin_file_writes"):
                kind = "file_write"
            elif record_index in frequency_offsets:
                kind = "frequency"
            elif re.search(r"\bgoto\b", lowered):
                kind = "flow"
            else:
                continue
            event = {
                "kind": kind, "line": int(record["line"]), "text": text, "label": label,
                "source": str(record.get("source", "")),
                "module": module_stack[-1] if module_stack else None,
                "record_index": record_index,
                "internal_line": record.get("internal_line"),
            }
            if list_indices is not None:
                event["loop_list_indices"] = list_indices
            if record.get("pv_dummy_scan"):
                event["pv_dummy_scan"] = True
            if shim_ramp:
                options = tuple(option.strip() for option in (shim_ramp[2] or "").split(","))
                ramp = gradient_duration_option(options)
                event["shim_ramp_token"] = ramp
                event["shim_ramp_duration"] = (
                    self.resolve_ppg_duration(ramp, delay_aliases, list_indices=list_indices,
                                              runtime_timing=record.get("runtime_timing")) if ramp else None)
                if ramp and event["shim_ramp_duration"] is None:
                    event["shim_ramp_duration"] = saved_delays.get(ramp.casefold())
                expression = shim_ramp[3].strip()
                event.update(shim_source=expression, shim_vector=None)
                if reference := re.fullmatch(r"(\w+)\s*\[\s*\]", expression):
                    name = reference[1]
                    if width := shim_context.get("shim_vector_widths", {}).get(name):
                        values = shim_context["parameters"][name]
                        pointers = (list_indices if list_indices is not None else
                                    saved_pointers[record_index].get("gradient_list_indices", {}))
                        index = pointers.get(name.casefold(), pointers.get(name, 0))
                        row = index % (len(values) // width)
                        event.update(shim_source=f"{name}[{row}]", shim_vector=values[row * width:(row + 1) * width])
                if kind == "delay" and not is_delay(duration_token):
                    duration_token = None
                    event["duration"] = 0.0
            event.update((key, record[key]) for key in ("rf_active", "cpd_clock", "rf_started") if key in record)
            if controls := record.get("topspin_dwell_actions"):
                event["topspin_dwell_actions"] = controls
                if kind == "acquisition" and duration_token is None:
                    event["duration"] = 0.0
            if receiver_phase_setups:
                event["receiver_phase_setups"] = receiver_phase_setups
                if kind == "delay" and not is_delay(duration_token):
                    duration_token = None
                    event["duration"] = 0.0
            if receiver := record.get("topspin_dwell_end"):
                event["topspin_dwell_end"] = receiver
            if phase_setup:
                event["phase_setup"] = tuple((channel, symbol, degrees, phase_delays.get(delay))
                                             for channel, symbol, degrees, delay in phase_setup[1])
                if references := record.get("runtime_receiver_reference"):
                    event["adc_reference_updates"] = tuple((channel, symbol, degrees, phase_delays.get(delay))
                                                           for channel, symbol, degrees, delay in references)
            if writes := record.get("topspin_file_writes"):
                event["topspin_file_writes"] = writes
                if kind == "file_write":
                    duration_token = None
                    event["duration"] = 0.0
            if record.get("topspin_acquisition"):
                event.update(topspin_acquisition=True, topspin_dummy=record.get("topspin_dummy", False),
                             topspin_explicit_adc=record.get("topspin_explicit_adc", False),
                             topspin_dwell_setup=record.get("topspin_dwell_setup", False),
                             topspin_receiver=record.get("topspin_receiver", "job0"),
                             adc_phase_symbol=record.get("topspin_receiver_phase"))
                if parallel_delay := record.get("topspin_adc_delay"):
                    event["topspin_adc_delay"] = parallel_delay
                if "adc_fid_index" in record:
                    event["adc_fid_index"] = record["adc_fid_index"]
                if "adc_memory_buffer" in record:
                    event["adc_memory_buffer"] = record["adc_memory_buffer"]
            if receiver_switch:
                name = receiver_switch[1]
                job = structure.get("receiver_jobs", {}).get(name.casefold())
                event["receiver_switch"] = (job.title or name) if job else name
                if job:
                    event["pv_receiver_action"] = "switch", job
                    if job.receiver_gain is not None:
                        event["receiver_job_gain"] = job.receiver_gain
                if kind == "delay" and (duration_token is None or ADC_SWITCH.fullmatch(duration_token)):
                    duration_token = None
                    event["duration"] = 0.0
            if scan_tag_job := record.get("scan_tag_job"):
                job = structure.get("receiver_jobs", {}).get(scan_tag_job.casefold())
                tags = record.get("runtime_scan_tags", (None,) * len(SCAN_TAG_COUNTERS))
                event["scan_tags"] = ((job.title or scan_tag_job) if job else scan_tag_job, tags)
            if control_action:
                event["execution_control"] = control_action
            if gain_changes:
                event["receiver_gain_changes"] = gain_changes
            if message:
                event.update(program_message=message, text=record["source_text"])
            if realtime_updates:
                event["realtime_updates"] = realtime_updates
            if (trigger_jump or trigger_wait or outputs or realtime_updates or nco_resets or rotor_operation
                    or control_action or gain_changes or message):
                if trigger_jump:
                    target = trigger_jump["target"]
                    if "runtime_trigger_decision" in record:
                        taken = record["runtime_trigger_decision"]
                        event["trigger_branch_taken"] = taken
                        description = f"Branch to {target} {'taken' if taken else 'skipped'}."
                    else:
                        description = f"Branch to {target} depends on the runtime input."
                    event["trigger"] = (*trigger_label(trigger_jump["trigger"]), description)
                elif trigger_wait:
                    event["trigger"] = (*trigger_label(trigger_wait[0]),
                                        "The preview excludes time spent waiting for this input.")
                    if trigger_wait[0].casefold().startswith("trigpe"):
                        event["rising_trigger_input"] = int(trigger_wait[0][-1])
                if outputs:
                    event["realtime_outputs"] = outputs
                if nco_resets:
                    event["nco_resets"] = nco_resets
                if rotor_operation:
                    action, register = rotor_operation.groups()
                    event["rotor_operation"] = ((action or "store").casefold(), register.casefold() if register else None)
                    event["rotor_input"] = rotor_input
                if kind == "delay" and not is_delay(duration_token):
                    duration_token = None
                    event["duration"] = 0.0
            if kind == "rf" and trains:
                scheduled = []
                pulses = []
                for channel, alignment, segments in trains:
                    track = []
                    for is_pulse, token, shape, symbol, power, current_power in segments:
                        duration = self.resolve_ppg_duration(token, delay_aliases, list_indices=list_indices,
                                                             runtime_timing=record.get("runtime_timing"))
                        segment = {"duration": duration}
                        if is_pulse:
                            segment = {**event, "duration_token": token, "duration": duration,
                                       "rf_shape": shape, "rf_channel": channel, "rf_phase": symbol,
                                       "rf_shape_index": shape_positions.get(shape, 0)}
                            if power:
                                segment["rf_power_register"] = power
                            if current_power:
                                segment["rf_uses_current_power"] = True
                            pulses.append(segment)
                        elif symbol:
                            segment["phase_setting_channel"] = channel
                        track.append(segment)
                    scheduled.append((alignment, track))
                event.update(pulses[0])
                if gradient := record.get("parallel_gradient_track"):
                    alignment, token, instruction = gradient
                    gradient_track = {
                        "duration_token": token, "gradient_instruction": instruction,
                        "duration": self.resolve_ppg_duration(token, delay_aliases, list_indices=list_indices,
                                                              runtime_timing=record.get("runtime_timing")),
                        "source": event["source"], "line": event["line"], "text": text,
                        "gradient_list_indices": record.get("gradient_list_indices"),
                        "runtime_gradient_registers": record.get("runtime_gradient_registers"),
                    }
                    scheduled.append((alignment, [gradient_track]))
                    event["parallel_gradient"] = gradient_track
                if len(scheduled) == 1 and len(scheduled[0][1]) == 1:
                    duration_token = event["duration_token"]
                else:
                    event.update(rf_pulses=pulses, rf_trains=scheduled, rf_alignment=scheduled[0][0],
                                 duration=schedule_rf_trains(scheduled))
                    duration_token = None
            elif kind == "rf":
                pulses = []
                for body, channel in re.findall(r"\(([^()]*)\)\s*:f(\d+)\b", codes[record_index], re.IGNORECASE):
                    fields = re.match(rf"\s*(\w+)\s*(?::\s*(\w+)\s*|(sp\w*)\s+)?({TOPSPIN_PULSE_PHASE}|\w+)?",
                                      body, re.IGNORECASE)
                    if fields:
                        pulse_token, shape, shape_list, phase = fields.groups()
                        shape = shape or shape_list
                        shape_name = shape.casefold() if shape else None
                        pulses.append({
                            **event, "duration_token": pulse_token,
                            "duration": self.resolve_ppg_duration(pulse_token, delay_aliases, list_indices=list_indices,
                                                                 runtime_timing=record.get("runtime_timing")),
                            "rf_shape": shape_name, "rf_channel": int(channel),
                            "rf_shape_index": shape_positions.get(shape_name, 0),
                            "rf_phase": phase.casefold().strip().removesuffix("^").rstrip() if phase else None,
                        })
                if pulses:
                    event.update(pulses[0])
                    duration_token = event["duration_token"]
                if len(pulses) > 1:
                    alignment = re.search(r"\(\s*(center|lalign|ralign)\b", codes[record_index], re.IGNORECASE)
                    event.update(rf_pulses=pulses, rf_alignment=alignment[1].casefold() if alignment else "lalign")
                    event["duration"] = max(pulse["duration"] or 0.0 for pulse in pulses) or None
                    duration_token = None
            elif kind == "rf_control":
                command, channel = rf_commands[0]
                event.update(rf_command=command, rf_channel=channel)
                duration_token = duration_token or rf_control_delay(codes[record_index])
                if not is_delay(duration_token):
                    duration_token = None
                    event["duration"] = 0.0
            elif kind == "acquisition" and not duration_token:
                explicit_delays = re.search(r"\)\s*\(([^)]*)\)", text)
                if explicit_delays:
                    values = re.findall(r"\d+(?:\.\d+)?[mun]", explicit_delays.group(1))
                    if values:
                        event["duration"] = sum(
                            self.resolve_ppg_duration(value) or 0.0 for value in values
                        )
            if duration_token:
                event["duration_token"] = duration_token
                resolved_duration = self.resolve_ppg_duration(duration_token, delay_aliases, list_indices=list_indices,
                                                              runtime_timing=record.get("runtime_timing"))
                if shim_ramp and resolved_duration is None:
                    resolved_duration = saved_delays.get(duration_token.casefold())
                if resolved_duration is not None:
                    event["duration"] = resolved_duration
                if re.search(r"\bdwgen_\w+", text, re.IGNORECASE):
                    event["adc_gate"] = structure.get("adc_gate_durations", {}).get(duration_token.casefold())
            if wait := record.get("topspin_wait_label"):
                event.update(duration_token=wait, text=record["source_text"])
            if adc_setup := record.get("topspin_adc_delay_group"):
                group, delays = adc_setup
                resolved = {delay: 0.0 if delay is None else self.resolve_ppg_duration(
                    delay, delay_aliases, list_indices=list_indices, runtime_timing=record.get("runtime_timing"))
                    for delay in delays}
                known = [duration for duration in resolved.values() if duration is not None]
                event.update(duration=max(known, default=None), duration_token="ADC setup", text=record["source_text"],
                             topspin_adc_setup=(group, resolved), adc_setup_time_unavailable=len(known) != len(resolved))
            if (channel := record.get("topspin_prescan_receiver")) and event.get("duration") is not None:
                actions = []
                timing = record.get("runtime_timing", {})
                for delay in TOPSPIN_PRESCAN_ACTIONS:
                    if delay == "deadc" and record.get("topspin_dummy"):
                        continue
                    remaining = timing.get(delay, structure["parameters"].get(delay))
                    if isinstance(remaining, (int, float)) and 0 <= remaining <= event["duration"]:
                        actions.append((delay, remaining))
                if actions:
                    event["topspin_prescan"] = channel, actions
            if kind == "rf":
                registers = record.get("runtime_power_registers", structure["parameters"])
                channel_power = dict(record.get("runtime_rf_power", {}))
                for pulse in event.get("rf_pulses", (event,)):
                    channel = pulse.get("rf_channel")
                    if channel is None:
                        continue
                    if selector := pulse.get("rf_power_register"):
                        channel_power[channel] = watts_power(registers.get(f"plw{selector[2:]}"))
                    shape = pulse.get("rf_shape")
                    if shape in power_lists:
                        unit, levels = power_lists[shape]
                        position = pulse["rf_shape_index"]
                        pulse["rf_shape"] = None
                        power = (levels[position % len(levels)], unit) if levels else None
                    elif shape and not pulse.get("rf_uses_current_power"):
                        power = watts_power(registers.get(f"spw{shape[2:]}")) if re.fullmatch(r"sp\d+", shape) else None
                    else:
                        initial = watts_power(structure["parameters"].get(f"plw{channel}"))
                        power = channel_power.get(channel, initial)
                    if power is not None:
                        pulse["rf_programmed_power"] = power
            if record_index in gcon_blocks:
                event["gcon_control"] = gcon_blocks[record_index]
            if kind == "gradient":
                instruction = re.search(
                    r"\b(grad_(?:ramp|shape|off)|groff)\b(?:\s*<([^>]+)>)?(?:\s*\{([^}]*)\})?",
                    codes[record_index], re.IGNORECASE,
                )
                command, options, body = instruction.groups()
                event.update(
                    gradient_command=command.casefold(),
                    gradient_options=tuple(option.strip() for option in options.split(",")) if options else (),
                    gradient_components=tuple(component.strip() for component in body.split(",")) if body else (),
                )
                if "gradient_list_indices" in record:
                    event["gradient_list_indices"] = record["gradient_list_indices"]
                if "runtime_gradient_registers" in record:
                    event["runtime_gradient_registers"] = record["runtime_gradient_registers"]
                if override := gradient_duration_option(event["gradient_options"]):
                    key = "gradient_shape" if event["gradient_command"] == "grad_shape" else "gradient_ramp"
                    event[f"{key}_token"] = override
                    event[f"{key}_duration"] = self.resolve_ppg_duration(
                        override, delay_aliases, list_indices=list_indices, runtime_timing=record.get("runtime_timing"),
                    )
                if re.match(r"(?:\w+\s*,\s*)?grad_ramp\b", text, re.IGNORECASE):
                    event["duration"] = 0.0
                if original := record.get("topspin_rectangular_gradient"):
                    event["text"] = original
                if record.get("topspin_shaped_gradient"):
                    event["topspin_shaped_gradient"] = True
                event["gradient_order"] = gradient_order
                gradient_order += 1
                point = point_indices.get(record_index)
                if saved_gradients:
                    event["saved_gradient_indices"] = saved_pointers[record_index].get("gradient_list_indices")
                if point in b0_points and "xyzb0" in {option.casefold() for option in event["gradient_options"]}:
                    event["b0_samples"] = b0_points[point]
                if point is not None:
                    if point_targets[point] is not None:
                        event["compiled_ramped_target"] = point_targets[point]
                    if point in waveforms and "grad_shape" in lowered:
                        event["compiled_gradient_samples"] = waveforms[point]
                    if not polarity_varies and _PPG_POLARITY_LIST.search(codes[record_index]):
                        self.select_fixed_ppg_gradient_polarity(event)
            if record_index in frequency_offsets:
                event["frequency_offsets"] = frequency_offsets[record_index]
            events.append(event)
        if checkpoint is not None:
            checkpoint()
        if not timing_only:
            assign_rf_phases(events, active_records, structure.get("rf_phase_lists", {}),
                             aliases=structure.get("rf_phase_aliases", {}),
                             parameters=structure.get("parameters", {}),
                             resolve_pulses=structure.get("execute_counted_loops", False),
                             continuation=None if continuation is None else continuation.setdefault("phases", {}))
        if channel_tracks:
            for event in events:
                if track := channel_tracks.get(event["record_index"]):
                    event["channel_track"] = track
        attach_receiver_gates(events, structure, continuation=continuation)
        if timing_only:
            return events
        return self.annotate_ppg_gradient_variants(
            events, active_records, structure.get("parameters", {}), structure.get("gradient_vector_lists", ()),
        )

    @staticmethod
    def select_fixed_ppg_gradient_polarity(event: dict) -> None:
        """Keep the initial plusminus entry on axes with a compiled polarity pair."""
        components = event["gradient_components"]
        if len(components) not in {3, 4}:
            return
        axes = [axis for axis, component in enumerate(components[:3]) if _PPG_POLARITY_LIST.search(component)]
        targets = event.get("compiled_ramped_target")
        if targets is not None:
            event["compiled_ramped_target"] = tuple(
                values[:1] if axis in axes and values.size == 2 and values[0] == -values[1] else values
                for axis, values in enumerate(targets)
            )
        waveform = event.get("compiled_gradient_samples")
        if waveform is not None and waveform.ndim == 3 and waveform.shape[1] == 2:
            # The compiler emits both entries even when no active PPG instruction
            # advances the list. Other axes may independently sweep a list.
            fixed_axes = [axis for axis in axes if np.array_equal(waveform[axis, 0], -waveform[axis, 1])]
            if fixed_axes:
                selected = waveform.copy()
                selected[fixed_axes, 1] = selected[fixed_axes, 0]
                event["compiled_gradient_samples"] = (
                    selected[:, 0] if np.array_equal(selected[:, 0], selected[:, 1]) else selected
                )

    def build_ppg_epi_readout(
        self, records: list[dict], start_index: int, job: str,
        delay_aliases: dict[str, str], loop_aliases: dict[str, str],
    ) -> tuple[int, dict | None] | None:
        """Use the compiled EPI block, with a complete XML occurrence as a fallback."""
        start_record = records[start_index]
        source = str(start_record["source"])
        count_token = None
        for end_index in range(start_index + 1, len(records)):
            record = records[end_index]
            code = str(record["text"]).partition(";")[0].strip()
            if record.get("source") != source or re.search(r"\badc_job\d+\b", code, re.IGNORECASE):
                return None
            loop = re.fullmatch(r"loop\s+(\w+)", code, re.IGNORECASE)
            if loop:
                count_token = loop.group(1)
            if re.search(rf"\beoscnpzbwrif_job{job}\b", code, re.IGNORECASE):
                break
        else:
            return None

        structure = self.pulseProgramStructure
        event = {
            "kind": "epi_readout", "source": source, "line": start_record["line"],
            "text": start_record["text"],
            "count": resolve_loop_count(count_token, structure, loop_aliases) if count_token else None,
        }
        compiled = build_compiled_epi_waveform(structure, records[start_index:end_index + 1])
        if compiled is not None:
            return end_index, {**event, **compiled, "start": 0.0}

        timeline = getattr(self, "pulseProgramTimeline", None)
        if timeline is None or len(timeline) != 2:
            return end_index, None
        times, internal_lines = map(np.asarray, timeline)
        if times.ndim != 1 or times.shape != internal_lines.shape:
            return end_index, None
        mapping = getattr(self, "pulseProgramLineMapping", {})
        source_lines = {
            line: item["line"] for line, item in mapping.items()
            if Path(str(item.get("source", ""))).name == Path(source).name and "line" in item
        }
        start_lines = [line for line, source_line in source_lines.items() if source_line == start_record["line"]]
        end_lines = [line for line, source_line in source_lines.items() if source_line == record["line"]]
        starts = np.sort(times[np.isin(internal_lines, start_lines)])
        ends = np.unique(times[np.isin(internal_lines, end_lines)])
        if not starts.size or not ends.size:
            return end_index, None
        delay_token = self.get_ppg_duration_token(str(record["text"]))
        end_delay = (self.resolve_ppg_duration(delay_token, delay_aliases, runtime_timing=record.get("runtime_timing"))
                     if delay_token else None)
        windows = [
            (float(window["start"]), float(window["end"]))
            for window in self.get_acquisition_window_details()
        ]
        previous_end = -np.inf
        for end_time in ends:
            occurrence_index = starts.searchsorted(previous_end, side="right")
            previous_end = end_time
            if occurrence_index == starts.size or starts[occurrence_index] >= end_time:
                continue
            start = float(starts[occurrence_index])
            end = float(end_time) + (end_delay or 0.0)
            readout_windows = [(left, right) for left, right in windows if start <= left < right <= end]
            if readout_windows:
                return end_index, {
                    **event, "start": start, "duration": end - start, "acquisition_windows": readout_windows,
                }
        return end_index, None

    @staticmethod
    def representative_gradient_indices(values: Collection[list[float] | np.ndarray], count: int) -> list[int]:
        candidates = [0, count - 1]
        for array in values:
            samples = array[:count]
            candidates.extend((int(np.argmin(samples)), int(np.argmax(samples))))
        candidates.extend(np.linspace(0, count - 1, _PPG_MAX_GRADIENT_VARIANTS, dtype=int).tolist())
        return sorted(list(dict.fromkeys(candidates))[:_PPG_MAX_GRADIENT_VARIANTS])

    @classmethod
    def annotate_ppg_gradient_variants(
        cls, events: list[dict], records: list[dict], parameters: dict, vector_lists: Collection[str] = (),
    ) -> list[dict]:
        """Select iterations for gradient lists advanced by a compiled loop."""
        candidates = [event for event in events
                      if event["kind"] == "gradient" and "loop_list_indices" not in event]
        if not candidates:
            return events
        indices = [event["record_index"] for event in candidates]
        for loop in reversed(events):
            count = loop.get("count")
            start = loop.get("start_record_index")
            if loop["kind"] != "loop" or not isinstance(count, int) or count <= 1 or start is None:
                continue
            stop = loop["record_index"]
            matching = candidates[bisect_left(indices, start):bisect_left(indices, stop)]
            if not matching:
                continue
            advanced = {
                name for record in records[start:stop]
                for name in re.findall(r"\b([A-Za-z_]\w*)\.inc\b", record["text"].partition(";")[0])
            }
            gradients = [
                (event, set(re.findall(r"\b[A-Za-z_]\w*\b", event["text"].partition(";")[0])))
                for event in matching
            ]
            names = {
                name for _, symbols in gradients for name in symbols
                if name in advanced or (loop["target"] == "echo" and name.startswith("ACQ_spatial_phase_"))
            }
            lists = {
                name: values for name in sorted(names)
                if isinstance(values := parameters.get(name), list) and len(values) > 1
            }
            if not lists:
                continue
            components = [axis for name, values in lists.items()
                          for axis in ([values[i::3] for i in range(3)] if name in vector_lists else [values])]
            sample_count = min(count, *(len(axis) for axis in components))
            samples = cls.representative_gradient_indices(components, sample_count)
            for event, symbols in gradients:
                indexed_lists = symbols & lists.keys()
                if indexed_lists:
                    event["phase_encode_indices"] = samples
                    event["indexed_gradient_lists"] = indexed_lists
        return events

    def evaluate_ppg_condition(self, expression: str, parameters: dict) -> bool | None:
        expression = expression.strip()
        depth = 0
        first_closing = None
        operators = {}
        for token in re.finditer(r"\(|\)|\|\||&&", expression):
            if token[0] == "(":
                depth += 1
            elif token[0] == ")":
                depth -= 1
                if depth < 0:
                    return None
                if depth == 0 and first_closing is None:
                    first_closing = token.end()
            elif depth == 0:
                operators.setdefault(token[0], token)
        if depth:
            return None
        if operator := operators.get("||", operators.get("&&")):
            decisive = operator[0] == "||"
            left = self.evaluate_ppg_condition(expression[:operator.start()], parameters)
            if left is decisive:
                return decisive
            right = self.evaluate_ppg_condition(expression[operator.end():], parameters)
            if right is decisive:
                return decisive
            return None if left is None or right is None else not decisive
        if expression.startswith("(") and first_closing == len(expression):
            return self.evaluate_ppg_condition(expression[1:-1], parameters)
        if expression.startswith("!"):
            value = self.evaluate_ppg_condition(expression[1:], parameters)
            return None if value is None else not value
        match = _PPG_PREDICATE.fullmatch(expression)
        if not match:
            return None
        left_name, operator, right_token = match.groups()

        def operand(token, *, literal=False):
            if _PPG_PREDICATE_NUMBER.fullmatch(token):
                return float(token)
            if "[" not in token:
                return parameters.get(token, token if literal else None)
            dimensions = getattr(self, "pulseProgramStructure", {}).get("parameter_dimensions", {})
            try:
                node = ast.parse(token, mode="eval").body
                return indexed_parameter(node, parameters, dimensions, lambda index: (
                    index.value if isinstance(index, ast.Constant) else parameters[ast.unparse(index)]
                ))
            except (IndexError, KeyError, SyntaxError, TypeError, ValueError):
                return None

        left = operand(left_name)
        if left is None or isinstance(left, list):
            return None
        method_enums = getattr(self, "pulseProgramStructure", {}).get("enum_values", {})
        left_enum = method_enums.get(left_name)
        if operator is None:
            if left_enum is not None:
                return left_enum != 0
            if isinstance(left, (int, float)):
                return left != 0
            return str(left).strip("<> ").lower() not in {
                "", "0", "0.0", "off", "no", "false", "none",
            }
        operator = re.sub(r"\s+", "", operator)
        right = operand(right_token, literal=True)
        if right is None or isinstance(right, list):
            return None
        right_enum = method_enums.get(right_token)
        if left_enum is not None:
            if right_enum is not None:
                left, right = left_enum, right_enum
            elif isinstance(right, (int, float)):
                left = left_enum
        elif right_enum is not None and isinstance(left, (int, float)):
            right = right_enum
        enum_values = {
            "PVM_DiffPrepMode": {
                "spinecho": 0.0,
                "stimulatedecho": 1.0,
                "double spinecho": 2.0,
                "doublespinecho": 2.0,
            },
            "PVM_WsMode": {"no suppression": 0.0, "nosuppression": 0.0, "chess": 1.0, "vapor": 2.0},
        }
        if left_enum is None and left_name in enum_values and isinstance(left, str):
            normalized_enum = re.sub(r"[_-]+", " ", left.strip("<> ").lower())
            left = enum_values[left_name].get(normalized_enum, enum_values[left_name].get(normalized_enum.replace(" ", ""), left))
        try:
            left, right = (
                float(_PPG_SWITCH_VALUES.get(str(value).strip("<> ").casefold(), value)) for value in (left, right)
            )
        except (TypeError, ValueError):
            if operator not in ("==", "!="):
                return None
            left, right = str(left).strip("<>"), str(right).strip("<>")
        return {
            "==": left == right, "!=": left != right, ">": left > right,
            "<": left < right, ">=": left >= right, "<=": left <= right,
        }[operator]

    @staticmethod
    def compiled_ppg_branches(statements: list[dict], compiled_lines: Collection[int]) -> dict[str, bool]:
        """Use emitted instruction references to resolve compile-time branches."""
        if not compiled_lines:
            return {}
        code = [str(record["text"]).partition(";")[0].strip() for record in statements]
        meaningful = [index for index, text in enumerate(code) if text]
        emitted = [index for index, record in enumerate(statements) if record.get("internal_line") in compiled_lines]
        blocks = {}
        openings = []
        for index in meaningful:
            if code[index] == "{":
                openings.append(index)
            elif code[index] == "}" and openings:
                blocks[openings.pop()] = index

        def has_instructions(start: int, stop: int) -> bool:
            index = bisect_left(emitted, start + 1)
            return index < len(emitted) and emitted[index] < stop

        choices: dict[str, set[bool]] = {}
        for index, following in zip(meaningful, meaningful[1:]):
            match = re.fullmatch(r"if\s*\((.*)\)", code[index], re.IGNORECASE)
            if not match or following not in blocks:
                continue
            end = blocks[following]
            alternate = bisect_left(meaningful, end + 1)
            else_start = meaningful[alternate + 1] if alternate + 1 < len(meaningful) else -1
            then_compiled = has_instructions(following, end)
            else_compiled = (
                else_start in blocks and code[meaningful[alternate]].lower() == "else"
                and has_instructions(else_start, blocks[else_start])
            )
            if then_compiled != else_compiled:
                key = re.sub(r"\s+", "", match[1])
                choices.setdefault(key, set()).add(then_compiled)
        return {key: next(iter(values)) for key, values in choices.items() if len(values) == 1}

    def select_active_ppg_records(
        self, records: list[dict], parameters: dict, compiled_lines: Collection[int] = (),
    ) -> list[dict]:
        """Select one basic if/else path using resolved method parameters."""
        selected: list[dict] = []
        active_stack = [{"active": True, "condition": True, "parent": True}]
        pending_condition: bool | None = None
        last_closed: dict | None = None
        statements = []
        for record in records:
            code = str(record["text"]).partition(";")[0].strip()
            combined = re.fullmatch(r"(\})\s*(else)\s*(\{)?", code, re.IGNORECASE)
            opener = re.fullmatch(r'(if\s*(?:\(.*\)|"[^"]+")|else|loop\s+\w+)\s*(\{)', code, re.IGNORECASE)
            parts = (combined or opener).groups() if combined or opener else ()
            if parts:
                statements.extend({**record, "text": part} for part in parts if part)
            else:
                statements.append(record)
        compiled_branches = self.compiled_ppg_branches(statements, compiled_lines)
        codes = [record["text"].partition(";")[0].strip() for record in statements]
        meaningful = [index for index, code in enumerate(codes) if code]
        blocks = {}
        openings = []
        for index in meaningful:
            if codes[index] == "{":
                openings.append(index)
            elif codes[index] == "}" and openings:
                blocks[openings.pop()] = index
        timing_names = {match[1].casefold() for code in codes
                        if (match := re.match(r"define\s+(?:delay|pulse)\s+(\w+)", code, re.IGNORECASE))}
        structure = getattr(self, "pulseProgramStructure", {})
        pulse_lists = structure.get("compiled_pulse_lists", {})
        pulse_names = set(pulse_lists)
        pulse_names.update(match[1].casefold() for code in codes
                           if (match := re.match(r"define\s+pulse\s+(\w+)", code, re.IGNORECASE)))
        delay_names = timing_names | {"de", *(name.casefold() for name in structure.get("delay_names", ()))}
        def starts_delay(token):
            name = duration_base(token).casefold() if token else ""
            return bool(name in delay_names or TIME_LITERAL.fullmatch(name) or re.fullmatch(r"d\d+", name))

        def scheduling_instruction(code, local_counters):
            if not code or re.match(r"(?:[{}]|(?:define|if|else|subroutine)\b)", code, re.IGNORECASE):
                return False
            assignment = re.match(r'"\s*(\w+)\s*=', code)
            return not assignment or assignment[1].casefold() not in timing_names | local_counters

        def branch_has_instructions(index):
            position = bisect_left(meaningful, index + 1)
            if position >= len(meaningful) or (start := meaningful[position]) not in blocks:
                return True
            stop = blocks[start]
            alternate = bisect_left(meaningful, stop + 1)
            if (alternate + 1 < len(meaningful) and codes[meaningful[alternate]].casefold() == "else"
                    and meaningful[alternate + 1] in blocks):
                stop = blocks[meaningful[alternate + 1]]
            body = codes[start + 1:stop]
            local_counters = {match[1].casefold() for code in body
                              if (match := re.match(r"define\s+loopcounter\s+(\w+)", code, re.IGNORECASE))}
            return any(scheduling_instruction(code, local_counters) for code in body)

        runtime_parameters = dict(parameters)
        static_parameters = None
        initial_aliases = {}
        initial_temporaries = {}
        for index, (record, text) in enumerate(zip(statements, codes, strict=True)):
            if_match = re.match(r"if\s*\((.*)\)\s*$", text, re.IGNORECASE)
            if if_match:
                expression = if_match[1]
                evaluated = compiled_branches.get(re.sub(r"\s+", "", expression))
                if evaluated is None:
                    evaluated = self.evaluate_ppg_condition(expression, static_parameters if static_parameters is not None
                                                            else runtime_parameters)
                if evaluated is None and active_stack[-1]["active"] and branch_has_instructions(index):
                    self.note_unresolved_ppg_condition(expression)
                # Unknown runtime conditions use the primary branch only;
                # importantly, they never include both if and else bodies.
                pending_condition = True if evaluated is None else evaluated
                continue
            quoted = re.fullmatch(r'if\s+"([^"]+)"', text, re.IGNORECASE)
            if quoted:
                expression = quoted[1]
                evaluated = self.evaluate_ppg_condition(expression, runtime_parameters)
                if evaluated is None and active_stack[-1]["active"] and branch_has_instructions(index):
                    self.note_unresolved_ppg_condition(expression)
                pending_condition = True if evaluated is None else evaluated
            if re.match(r"else\b", text, re.IGNORECASE):
                pending_condition = not bool(last_closed and last_closed["condition"])
                continue
            if text == "{":
                condition = True if pending_condition is None else pending_condition
                parent_active = bool(active_stack[-1]["active"])
                active_stack.append({
                    "active": parent_active and condition,
                    "condition": condition,
                    "parent": parent_active,
                })
                pending_condition = None
                last_closed = None
                if active_stack[-1]["active"]:
                    selected.append(record)
                continue
            if text == "}":
                if len(active_stack) > 1:
                    last_closed = active_stack.pop()
                    if last_closed["active"]:
                        selected.append(record)
                continue
            if active_stack[-1]["active"]:
                selected.append(record)
                if static_parameters is None and not structure.get("topspin_source"):
                    if (starts_delay(self.get_ppg_duration_token(text)) or ADC_SETUP.search(text)
                            or ADC_GATE.search(text) or _PPG_GRADIENT_POINT.search(text)
                            or rf_trains(text, pulse_names, starts_delay, pulse_lists)):
                        static_parameters = runtime_parameters.copy()
                    elif declaration := ALIAS.fullmatch(text):
                        initial_aliases[declaration[1]] = declaration[2].strip()
                    elif preamble_assignment := ASSIGNMENT.fullmatch(text):
                        name, operator, value = preamble_assignment.groups()
                        expression = f"{name} {operator} ({value})" if operator else value
                        if record.get("relation_start"):
                            initial_temporaries.clear()
                        scope = initial_temporaries if "relation_start" in record else {}
                        number = numeric_value(expression, runtime_parameters, initial_aliases, scope)
                        if number is not None:
                            try:
                                if name.startswith("$"):
                                    initial_temporaries[name] = int(bool(number)) if name.startswith("$b") else number
                                else:
                                    runtime_parameters[name] = float(number)
                            except OverflowError:
                                runtime_parameters.pop(name, None)
                            continue
                assignment = re.fullmatch(r'"(\w+)\s*=\s*([+-]?\d+|\w+)"', text)
                if assignment:
                    name, value = assignment.groups()
                    resolved = runtime_parameters.get(value, value)
                    try:
                        runtime_parameters[name] = float(resolved)
                    except (ValueError, TypeError):
                        runtime_parameters.pop(name, None)
        return selected

    def note_unresolved_ppg_condition(self, expression: str) -> None:
        """Hook for source execution to report unresolved executable branches."""

    def resolve_ppg_gradient_component(
        self, expression: str, axis_index: int = 0, phase_encode_index: int = 0, *,
        indexed_lists: Collection[str] = (),
        list_indices: dict[str, int] | None = None,
        registers: dict[str, float | None] | None = None,
    ) -> float | None:
        """Resolve simple PPG gradient arithmetic from method/acqp parameters."""
        structure = getattr(self, "pulseProgramStructure", {})
        parameters = structure.get("parameters", {})
        vector_lists = structure.get("gradient_vector_lists", ())
        list_indices = list_indices or {}
        try:
            tree = ppg_gradient_expression(expression)
        except SyntaxError:
            return None

        def evaluate(node: ast.AST) -> float:
            if isinstance(node, ast.Expression): return evaluate(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return float(node.value)
            if isinstance(node, ast.Name):
                value = registers[node.id] if registers and node.id in registers else parameters.get(node.id)
                if isinstance(value, (int, float)): return float(value)
                if isinstance(value, list) and value:
                    if node.id in vector_lists:
                        row = list_indices[node.id] % (len(value) // 3) if node.id in list_indices else phase_encode_index
                        value_index = 3 * row + axis_index
                    elif node.id in list_indices:
                        value_index = list_indices[node.id] % len(value)
                    elif node.id in indexed_lists or node.id.startswith("ACQ_spatial_phase_"):
                        value_index = phase_encode_index
                    elif node.id.startswith("PVM_EncGenValues"):
                        value_index = 0
                    else:
                        value_index = axis_index
                    if value_index < len(value) and isinstance(value[value_index], (int, float)):
                        return float(value[value_index])
                raise ValueError
            if isinstance(node, ast.Attribute):
                value = parameters.get(ast.unparse(node))
                if isinstance(value, (int, float)):
                    return float(value)
            if isinstance(node, ast.Subscript):
                return indexed_parameter(node, parameters, structure.get("parameter_dimensions", {}), evaluate)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                value = evaluate(node.operand)
                return value if isinstance(node.op, ast.UAdd) else -value
            if isinstance(node, ast.BinOp):
                return gradient_binary(node, evaluate)
            raise ValueError
        try:
            return evaluate(tree)
        except (IndexError, ValueError, ZeroDivisionError):
            return None

    def get_ppg_duration_token(self, text: str) -> str | None:
        """Return the duration field preceding a PPG action."""
        match = LEADING_DURATION.match(text.partition(";")[0].strip())
        return match.group(1) if match else None

    def resolve_ppg_duration(
        self, token: str, aliases: dict[str, str] | None = None, *, list_indices: dict | None = None,
        runtime_timing: dict | None = None,
    ) -> float | None:
        """Resolve a PPG delay token to seconds using the output D array."""
        token = token.strip()
        if fixed := FIXED_PULSE.fullmatch(token):
            seconds = float(fixed[1]) * _PPG_TIME_FACTORS[fixed[2].casefold()]
            return max(0.0, seconds) if np.isfinite(seconds) else None
        structure = getattr(self, "pulseProgramStructure", {})
        parameters = structure.get("parameters", {})
        compiled_delays = structure.get("compiled_delays", {})
        runtime_timing = runtime_timing or {}
        if _PPG_DELAY_NAME.fullmatch(token):
            name = token.casefold()
            if name in runtime_timing or name in compiled_delays:
                seconds = runtime_timing.get(name, compiled_delays.get(name))
                return max(0.0, float(seconds)) if seconds is not None and np.isfinite(seconds) else None
        duration_lists = structure.get("compiled_delay_lists", {})
        if pulse_lists := structure.get("compiled_pulse_lists"):
            duration_lists = {**duration_lists, **pulse_lists}
        list_indices = list_indices or {}
        aliases = {name.casefold(): value for name, value in (aliases or {}).items()}
        resolving = set()

        def evaluate(node: ast.AST) -> float:
            if isinstance(node, ast.Expression): return evaluate(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return float(node.value)
            if isinstance(node, ast.Name):
                name = node.id.casefold()
                if name in runtime_timing:
                    value = runtime_timing[name]
                    if value is None:
                        raise ValueError
                    return value
                if name in compiled_delays:
                    return float(compiled_delays[name])
                if name in duration_lists:
                    values = duration_lists[name]
                    if not values:
                        raise ValueError
                    return float(values[list_indices.get(name, 0) % len(values)])
                if name in aliases:
                    if name in resolving:
                        raise ValueError
                    resolving.add(name)
                    try:
                        return evaluate(ppg_delay_expression(aliases[name]))
                    finally:
                        resolving.remove(name)
                value = parameters.get(node.id)
                if value is None:
                    value = next(
                        (candidate for key, candidate in parameters.items() if key.casefold() == name),
                        None,
                    )
                if value is None and node.id.startswith("ACQ_spatial_phase_"):
                    return 0.0
                if isinstance(value, (int, float)): return float(value)
                raise ValueError
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                values = duration_lists.get(node.value.id.casefold(), parameters.get(node.value.id))
                index = evaluate(node.slice)
                if isinstance(values, list) and index.is_integer() and 0 <= index < len(values):
                    return float(values[int(index)])
                raise ValueError
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                value = evaluate(node.operand)
                return value if isinstance(node.op, ast.UAdd) else -value
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                left, right = evaluate(node.left), evaluate(node.right)
                if isinstance(node.op, ast.Add): return left + right
                if isinstance(node.op, ast.Sub): return left - right
                if isinstance(node.op, ast.Mult): return left * right
                return left / right
            raise ValueError
        try:
            duration = evaluate(ppg_delay_expression(token))
            return max(0.0, duration) if np.isfinite(duration) else None
        except (SyntaxError, ValueError, ZeroDivisionError):
            return None
