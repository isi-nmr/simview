"""Recognize external triggers and real-time outputs in Bruker pulse programs."""

import re

TRIGGER = r"trig[pn][el][1-4]"
TRIGGER_JUMP = re.compile(
    rf"^(?:\w+\s*,\s*)?if\b\s*(?P<paren>\(\s*)?(?P<trigger>{TRIGGER})(?(paren)\s*\))"
    r"\s+goto\s+(?P<target>\w+)$", re.I,
)
TRIGGER_WAIT = re.compile(rf"\b(?:{TRIGGER}|grad_sync)\b", re.I)
TRIGGER_CONDITIONS = {"pe": "Rising edge", "ne": "Falling edge", "pl": "High level", "nl": "Low level"}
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
