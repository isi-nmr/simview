"""Recognize external trigger and TTL instructions in Bruker pulse programs."""

import re

TRIGGER = r"trig[pn][el][1-4]"
TRIGGER_JUMP = re.compile(
    rf"^(?:\w+\s*,\s*)?if\b\s*(?P<paren>\(\s*)?(?P<trigger>{TRIGGER})(?(paren)\s*\))"
    r"\s+goto\s+(?P<target>\w+)$", re.I,
)
TRIGGER_WAIT = re.compile(rf"\b(?:{TRIGGER}|grad_sync)\b", re.I)
TTL_OUTPUT = re.compile(r"\b(?:ttl([1-4])_(high|low)|setrtp0\s*([|^])\s*([6-9]))\b", re.I)
TRIGGER_CONDITIONS = {"pe": "Rising edge", "ne": "Falling edge", "pl": "High level", "nl": "Low level"}


def trigger_label(command):
    command = command.casefold()
    if command == "grad_sync":
        return "Gradient clock", "Rising edge"
    return f"Trigger input {command[-1]}", TRIGGER_CONDITIONS[command[4:6]]


def describe_trigger_branch(match):
    return f"Runtime trigger {match['trigger']} determines the branch to {match['target']}"


def ttl_labels(code):
    for channel, level, operation, bit in TTL_OUTPUT.findall(code):
        if bit:
            channel = str(int(bit) - 5)
            level = "High" if operation == "^" else "Low"
        yield f"TTL output {channel}", level.capitalize()
