"""Recognize external triggers, rotor timing and real-time outputs in Bruker pulse programs."""

import math
import re

TRIGGER = r"trig[pn][el][1-4]"
TRIGGER_JUMP = re.compile(
    rf"^(?:\w+\s*,\s*)?if\b\s*(?P<paren>\(\s*)?(?P<trigger>{TRIGGER})(?(paren)\s*\))"
    r"\s+goto\s+(?P<target>\w+)$", re.I,
)
TRIGGER_WAIT = re.compile(rf"\b(?:{TRIGGER}|grad_sync)\b", re.I)
TRIGGER_CONDITIONS = {"pe": "Rising edge", "ne": "Falling edge", "pl": "High level", "nl": "Low level"}
ROTOR_HEADER = re.compile(r"spincnt_use([1-4])", re.I)
ROTOR_OPERATION = re.compile(r"\b(?:spincnt_(measure|start|wait)|store_spinrate_(d(?:[1-5]\d|6[0-3]|[0-9])))\b", re.I)
EXECUTION_CONTROL = re.compile(
    r"(?<![^\s,])(suspend|autosuspend|calcsuspend|calcautosuspend|stop_calc|resume_calc)(?!\S|\s*,)", re.I,
)
EXECUTION_CONTROL_ACTIONS = {
    "suspend": "Pause acquisition if the operator has issued a suspend request.",
    "autosuspend": "Pause acquisition automatically.",
    "calcsuspend": "Stop precalculation and pause acquisition if the operator has issued a suspend request.",
    "calcautosuspend": "Stop precalculation and pause acquisition automatically.",
    "stop_calc": "Stop precalculating later instructions so interactive parameter changes can take effect.",
    "resume_calc": "Resume precalculating later instructions.",
}
REALTIME_UPDATE_MACRO = re.compile(r"(\w+\s*,\s*)?update_dyn_pars_30u\s*(?:;.*)?", re.I)
REALTIME_UPDATE_COMMAND = re.compile(r"\b(switch_realtime_tables|update_interactive_parameters|block_?request)\b", re.I)
REALTIME_UPDATE_LABELS = {
    "switch_realtime_tables": ("Real-time tables", "Switch", "Apply the pending values from the real-time tables."),
    "update_interactive_parameters": ("Interactive parameters", "Update",
                                      "Apply pending interactive settings during setup."),
    "blockrequest": ("Receiver transaction", "Request", "Request the next receiver transaction."),
}
PROGRAM_PRINT = re.compile(
    r'(?P<prefix>(?:\w+\s*,\s*)?(?:[\w.+*/-]+\s+)?)print\s+"(?P<message>(?:[^"\\]|\\.)*)"\s*(?:;.*)?',
    re.I,
)
PROGRAM_MESSAGE_LEVEL = re.compile(r"(error|warning)\b\s*:?\s*", re.I)
PROGRAM_MESSAGE_FILE = re.compile(r"file:\s*(\S+)(?:\s+(.*))?", re.I)


def realtime_update_records(record):
    """Expand a literal UPDATE_DYN_PARS_30u using the timing in MRI.include."""
    if not (macro := REALTIME_UPDATE_MACRO.fullmatch(record["text"])):
        yield record
        return
    for instruction in ((macro[1] or "") + "29.8u switch_realtime_tables",
                        "0.1u update_interactive_parameters", "0.1u blockrequest"):
        yield {**record, "text": instruction, "source_text": record["text"]}


def realtime_update_labels(code):
    for command in REALTIME_UPDATE_COMMAND.findall(code):
        symbol = command.casefold()
        yield REALTIME_UPDATE_LABELS["blockrequest" if symbol == "block_request" else symbol]


def program_message_record(record):
    """Keep the text of a print command separate from executable tokens."""
    text = record["text"]
    if not (match := PROGRAM_PRINT.fullmatch(text)):
        return record
    message = match["message"].strip()
    if output := PROGRAM_MESSAGE_FILE.fullmatch(message):
        destination, body = output.groups()
        details = ("File output", f"Destination · {destination}\n{body or ''}".rstrip())
    elif level := PROGRAM_MESSAGE_LEVEL.match(message):
        details = (level[1].capitalize(), message[level.end():])
    else:
        details = ("Information", message)
    return {**record, "text": match["prefix"] + "print", "source_text": text, "program_message": details}


def execution_control(code):
    """Return the operator-facing description and whether runtime can pause here."""
    if match := EXECUTION_CONTROL.search(code):
        command = match[1].casefold()
        description = EXECUTION_CONTROL_ACTIONS[command]
        pauses = command.endswith("suspend")
        if pauses:
            description += "\nThe preview continues with the loaded parameters and excludes the wait for resume."
        return command, description, pauses


RECEIVER_MACROS = {
    "start_next_scan": (0, True), "dwell_hold": (1, True), "dwell_release": (1, False),
    "rec_blk": (26, False), "rec_unblk": (26, True),
}
CONTROLLER_MACROS = {
    "lockh_on": (0, True), "lockh_off": (0, False),
    "shim_xy_ramp_on": (1, True), "shim_xy_ramp_off": (1, False),
    "hs_on": (2, True), "hs_off": (2, False),
    "homospoil_on": (2, True), "homospoil_off": (2, False),
    "interleave_incr_on": (47, True), "interleave_incr_off": (47, False), "rcp_hppr_mode": (47, True),
    **{f"ttl{channel}_{level}": (channel + 5, level == "low")
       for channel in range(1, 5) for level in ("high", "low")},
}
CONTROLLER_OUTPUTS = {
    0: ("Lock hold", "Off", "On", "Control the field-frequency lock hold."),
    1: ("Shim XY ramp", "Off", "On", "Control the XY shim ramp signal."),
    2: ("Homospoil", "Off", "On", "Control the homospoil gradient output."),
    47: ("HPPR mode select", "Cleared", "Set", "Control the receiver preamplifier mode selection signal."),
    **{channel + 5: (f"TTL output {channel}", "High", "Low", "Set the TTL output level.")
       for channel in range(1, 5)},
}
RTP_BIT = r"([|^])\s*(\d{1,2})\b"
RTP_COMMAND = re.compile(
    rf"\b(?:setrtp(?P<channel>[0-8])(?P<bits>(?:\s*{RTP_BIT})+)"
    rf"|(?P<receiver_macro>{'|'.join(RECEIVER_MACROS)})(?:_f(?P<receiver>[1-8]))?"
    rf"|(?P<controller_macro>{'|'.join(CONTROLLER_MACROS)}))\b", re.I,
)
RTP_BIT_COMMAND = re.compile(RTP_BIT)
NCO_RESET = re.compile(r"(?<![\w.])(reset(?:1[0-2]|[1-9])?)((?:\s*:\s*f[1-8]\b)+)(?!\s*:)", re.I)
NCO_CHANNEL = re.compile(r"f[1-8]", re.I)
NCO_RESET_ACTIONS = {
    "reset": "Set the accumulator and NCO1–3 to 0°",
    "reset1": "Set NCO1 to 0°",
    "reset2": "Set NCO2 to 0°",
    "reset3": "Set NCO3 to 0°",
    "reset4": "Copy NCO2 phase to NCO3",
    "reset5": "Copy NCO1 phase to NCO3",
    "reset6": "Copy NCO1 phase to NCO2",
    "reset7": "Copy NCO2 phase to NCO3 and NCO1 phase to NCO2",
    "reset8": "Copy NCO1 phase to NCO2 and NCO3",
    "reset9": "Copy accumulator phase to NCO1",
    "reset10": "Copy accumulator phase to NCO1 and NCO2",
    "reset11": "Copy NCO2 phase to NCO3 and accumulator phase to NCO1 and NCO2",
}
NCO_RESET_ACTIONS["reset12"] = NCO_RESET_ACTIONS["reset"]


def trigger_label(command):
    command = command.casefold()
    if command == "grad_sync":
        return "Gradient clock", "Rising edge"
    return f"Trigger input {command[-1]}", TRIGGER_CONDITIONS[command[4:6]]


def describe_trigger_branch(match):
    return f"Runtime trigger {match['trigger']} determines the branch to {match['target']}"


def rotor_trigger_input(codes):
    return next((int(match[1]) for code in codes if (match := ROTOR_HEADER.fullmatch(code))), None)


def nominal_rotor_period(parameters):
    rate = parameters.get("MASR", parameters.get("MASRATE"))
    if isinstance(rate, (int, float)) and math.isfinite(rate) and rate > 0:
        period = 1.0 / rate
        if math.isfinite(period):
            return period
    return None


class RotorSynchronization:
    """Schedule the known interval without inventing a rotor trigger edge."""

    def __init__(self, parameters, trigger_input):
        self.trigger_input = trigger_input
        self.period = nominal_rotor_period(parameters)
        self.periods = parameters.get("SPINCNT")
        self.countdown = None
        if trigger_input and isinstance(self.periods, (int, float)) and 0 <= self.periods < math.inf:
            if self.periods == 0:
                self.countdown = 0.0
            elif self.periods == int(self.periods) and self.period is not None:
                self.countdown = self.periods * self.period
                if not math.isfinite(self.countdown):
                    self.countdown = None
        self.deadline = None

    def extra_wait(self, event, start):
        action, _ = event.get("rotor_operation", (None, None))
        if action == "wait":
            self.deadline = None
            return self.countdown
        if action == "start":
            self.deadline = None if self.countdown is None else start + self.countdown
        elif self.deadline is not None and event.get("rising_trigger_input") == self.trigger_input:
            remaining = self.deadline - start
            self.deadline = None
            if remaining >= -1e-12:
                return max(0.0, remaining)
        elif event["kind"] == "loop" and not event.get("expanded") and event.get("count") != 1:
            # Later trigger timing cannot be calculated through omitted iterations.
            self.deadline = None
        return None


def realtime_bits(code):
    """Yield the channel, bit and action of each raw or symbolic real-time output."""
    if '"' in code or code.startswith("#"):
        return
    for command in RTP_COMMAND.finditer(code):
        if bits := command["bits"]:
            for operation, index in RTP_BIT_COMMAND.findall(bits):
                yield int(command["channel"]), int(index), operation == "|"
        elif macro := command["receiver_macro"]:
            bit, enabled = RECEIVER_MACROS[macro.casefold()]
            yield int(command["receiver"] or "1"), bit, enabled
        else:
            bit, enabled = CONTROLLER_MACROS[command["controller_macro"].casefold()]
            yield 0, bit, enabled


def realtime_output_labels(code):
    for channel, bit, enabled in realtime_bits(code):
        if channel == 0 and bit in CONTROLLER_OUTPUTS:
            name, cleared, set_value, description = CONTROLLER_OUTPUTS[bit]
            yield name, set_value if enabled else cleared, description
        elif channel and bit == 26:
            yield (f"Receiver f{channel}", "Unblanked" if enabled else "Blanked",
                   "Control the analog receiver path.")


def nco_reset_labels(code):
    for command, channels in NCO_RESET.findall(code.casefold()):
        for channel in NCO_CHANNEL.findall(channels):
            yield channel, command, NCO_RESET_ACTIONS[command]


def signal_actions(code, rotor_input, trigger_decision=None):
    """Describe the real-time effects of a single instruction, including conditional branches."""
    actions = {}
    if jump := TRIGGER_JUMP.fullmatch(code):
        target = jump["target"]
        if trigger_decision is None:
            description = f"Branch to {target} depends on the runtime input."
        else:
            actions["trigger_branch_taken"] = trigger_decision
            description = f"Branch to {target} {'taken' if trigger_decision else 'skipped'}."
        actions["trigger"] = (*trigger_label(jump["trigger"]), description)
    elif wait := TRIGGER_WAIT.search(code):
        actions["trigger"] = (*trigger_label(wait[0]), "The preview excludes time spent waiting for this input.")
        if wait[0].casefold().startswith("trigpe"):
            actions["rising_trigger_input"] = int(wait[0][-1])
    if operation := ROTOR_OPERATION.search(code):
        action, register = operation.groups()
        actions["rotor_operation"] = ((action or "store").casefold(), register.casefold() if register else None)
        actions["rotor_input"] = rotor_input
    if control := execution_control(code):
        actions["execution_control"] = control
    if outputs := tuple(realtime_output_labels(code)):
        actions["realtime_outputs"] = outputs
    if updates := tuple(realtime_update_labels(code)):
        actions["realtime_updates"] = updates
    if "reset" in code.lower() and (resets := tuple(nco_reset_labels(code))):
        actions["nco_resets"] = resets
    return actions
