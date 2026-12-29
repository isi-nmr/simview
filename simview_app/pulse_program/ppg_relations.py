"""Translate quoted TopSpin relations to the pulse program's control flow."""

import re

from .ppg_expressions import RELATION_TEMPORARY
from .ppg_loops import ASSIGNMENT, COUNTER_INDEX_ASSIGNMENT


QUOTED_RELATION = re.compile(r'"([^"]*)"\s*(?:;.*)?')
CONTROL = re.compile(r"(?:if|while)\b")
ELSE = re.compile(r"else\b")
PARENTHESES = re.compile(r"[()]")
STATEMENT = re.compile(r"[^;{}]+")


class Relation:
    def __init__(self, expression, index):
        self.remaining = expression.strip()
        self.prefix = f"__simview_relation_{index}"
        self.labels = 0
        # A separate entry keeps scratches intact on a backward jump.
        self.instructions = [f"{self.label()},"]

    def label(self):
        self.labels += 1
        return f"{self.prefix}_{self.labels}"

    def consume(self, length):
        self.remaining = self.remaining[length:].lstrip()

    def take(self, token):
        if self.remaining.startswith(token):
            self.consume(len(token))
            return True
        return False

    def condition(self):
        if not self.take("("):
            raise ValueError("Missing relation condition")
        depth = 1
        for token in PARENTHESES.finditer(self.remaining):
            depth += 1 if token[0] == "(" else -1
            if depth == 0:
                expression = self.remaining[:token.start()].strip()
                self.consume(token.end())
                if expression:
                    return expression
                break
        raise ValueError("Malformed relation condition")

    def statement(self):
        if self.take(";"):
            return
        if self.take("{"):
            while not self.take("}"):
                self.statement()
            return
        if control := CONTROL.match(self.remaining):
            self.consume(control.end())
            expression = self.condition()
            skipped = self.label()
            if control[0] == "while":
                start = self.label()
                self.instructions.append(f"{start},")
            self.instructions.append(f'if "!({expression})" goto {skipped}')
            self.statement()
            if control[0] == "while":
                self.instructions.append(f"goto {start}")
            elif alternate := ELSE.match(self.remaining):
                self.consume(alternate.end())
                end = self.label()
                self.instructions.extend((f"goto {end}", f"{skipped},"))
                self.statement()
                skipped = end
            self.instructions.append(f"{skipped},")
            return
        if statement := STATEMENT.match(self.remaining):
            assignment = f'"{statement[0].strip()}"'
            if ASSIGNMENT.fullmatch(assignment) or COUNTER_INDEX_ASSIGNMENT.fullmatch(assignment):
                self.consume(statement.end())
                self.take(";")
                self.instructions.append(assignment)
                return
        raise ValueError("Unsupported relation statement")


def relation_records(record, index):
    """Normalize a relation call before interpreting semicolons as PPG comments."""
    text = record["text"]
    relation = QUOTED_RELATION.fullmatch(text)
    if not relation:
        yield record
        return
    expression = relation[1].strip()
    if ";" not in expression and not (CONTROL.match(expression) or RELATION_TEMPORARY.search(expression)):
        yield record
        return
    compiled = Relation(expression, index)
    try:
        while compiled.remaining:
            compiled.statement()
    except (ValueError, RecursionError):
        yield {**record, "unsupported_relation": True}
        return
    for offset, instruction in enumerate(compiled.instructions):
        yield {**record, "text": instruction, "source_text": text, "relation_start": offset == 0}
