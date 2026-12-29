"""Normalize brace-delimited pulse-program blocks for preview and execution."""

from bisect import bisect_right
import re
from typing import NamedTuple

from .ppg_loops import QUOTED_CONDITION

CONDITION = re.compile(r"if\s*\((.*)\)", re.I)
QUOTED_BLOCK = re.compile(QUOTED_CONDITION, re.I)
_COMBINED = re.compile(r"(\})\s*(else)\s*(\{)?", re.I)
_OPENER = re.compile(r'(if\s*(?:\(.*\)|"[^"]+")|else|loop\s+\w+)\s*(\{)', re.I)


class Branch(NamedTuple):
    opening: int
    closing: int
    else_opening: int | None
    else_closing: int | None


class ProgramBlocks:
    def __init__(self, records):
        self.records = []
        self.codes = []
        for record in records:
            code = record["text"].partition(";")[0].strip()
            parts = _COMBINED.fullmatch(code) or _OPENER.fullmatch(code)
            if not parts:
                self.records.append(record)
                self.codes.append(code)
                continue
            for part in filter(None, parts.groups()):
                self.records.append({**record, "text": part})
                self.codes.append(part)

        # Keep blank lines and source references, but skip them when associating
        # braces with a preceding condition or its optional else clause.
        openings = []
        blocks = {}
        statements = [index for index, code in enumerate(self.codes) if code]
        for index in statements:
            if self.codes[index] == "{":
                openings.append(index)
            elif self.codes[index] == "}" and openings:
                blocks[openings.pop()] = index
        following = dict(zip(statements, statements[1:]))
        self.branches = {}
        for index, start in following.items():
            if start not in blocks:
                continue
            end = blocks[start]
            alternate = following.get(end)
            other = following.get(alternate) if alternate is not None and self.codes[alternate].lower() == "else" else None
            self.branches[index] = Branch(start, end, other, blocks.get(other))

    def compiled_choices(self, compiled_lines):
        """Use emitted instruction references to resolve unambiguous compile-time branches."""
        if not compiled_lines:
            return {}
        emitted = [index for index, record in enumerate(self.records) if record.get("internal_line") in compiled_lines]

        def has_instructions(start, stop):
            i = bisect_right(emitted, start)
            return i < len(emitted) and emitted[i] < stop

        choices = {}
        for index, (opening, closing, other, end) in self.branches.items():
            if not (match := CONDITION.fullmatch(self.codes[index])):
                continue
            then_compiled = has_instructions(opening, closing)
            else_compiled = end is not None and has_instructions(other, end)
            if then_compiled != else_compiled:
                key = re.sub(r"\s+", "", match[1])
                choices.setdefault(key, set()).add(then_compiled)
        return {key: next(iter(values)) for key, values in choices.items() if len(values) == 1}

    def schedules_instructions(self, index, timing_names):
        if index not in self.branches:
            return True
        branch = self.branches[index]
        body = self.codes[branch.opening + 1:branch.else_closing or branch.closing]
        local_counters = {match[1].casefold() for code in body
                          if (match := re.match(r"define\s+loopcounter\s+(\w+)", code, re.I))}
        for code in body:
            if not code or re.match(r"(?:[{}]|(?:define|if|else|subroutine)\b)", code, re.I):
                continue
            assignment = re.match(r'"\s*(\w+)\s*=', code)
            if not assignment or assignment[1].casefold() not in timing_names | local_counters:
                return True
        return False
