"""Evaluate pulse-program relations and normalize time literals without executing source code."""

import ast
from collections import ChainMap
from fractions import Fraction
from functools import lru_cache
import math
import operator
import re

from .ppg_timed_lists import UNSIGNED_NUMBER

TIMING_LITERAL = re.compile(rf"(?<![\w.])({UNSIGNED_NUMBER})\s*(ns?|us?|ms?|s)\b", re.I)
TIMING_UNITS = {"n": "1e-9", "u": "1e-6", "m": "1e-3", "s": "1"}
RELATION_TEMPORARY = re.compile(r"\$([db][0-9])\b")
RELATION_TEMPORARY_PREFIX = "_ppg_temporary_"
OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
UNARY_OPERATIONS = {ast.Invert: lambda value: Fraction(not value), ast.UAdd: operator.pos, ast.USub: operator.neg}
COMPARISONS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
               ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def relation_trunc(value, base=None):
    if base is None:
        return int(value)
    return math.trunc(float(value / base)) * base


def relation_round(value, base):
    multiples = float(value / base)
    whole = math.trunc(multiples)
    if abs(multiples - whole) >= 0.5:
        whole += 1 if multiples > 0 else -1
    return whole * base


def kronecker_delta(left, right):
    if left.denominator != 1 or right.denominator != 1:
        raise ValueError("kronecker_delta requires integer arguments")
    return int(left == right)


NUMERIC_CONSTANTS = {
    "DEG": 180 / math.pi, "E": math.e, "LN10": math.log(10), "PI": math.pi, "RAD": math.pi / 180,
}
NUMERIC_FUNCTIONS = {
    "abs": (abs, (1,)), "trunc": (relation_trunc, (1, 2)),
    "max": (max, (2,)), "larger": (max, (2,)), "min": (min, (2,)), "round": (relation_round, (2,)),
    "tdmax": (lambda base, budget, increment: min(base, budget / increment), (3,)),
    "kronecker_delta": (kronecker_delta, (2,)), "pow": (math.pow, (2,)),
    **{name: (getattr(math, name), (1,))
       for name in ("acos", "asin", "atan", "cos", "exp", "log", "log10", "sin", "sqrt", "tan")},
}


def expand_time_units(expression):
    return TIMING_LITERAL.sub(lambda m: f"({m[1]}*{TIMING_UNITS[m[2][0].casefold()]})", expression)


@lru_cache(maxsize=1024)
def numeric_expression(expression):
    if "~" in expression:
        raise ValueError("Unsupported bitwise operator")
    expression = expand_time_units(expression)
    # Python's unary ~ has the precedence of the PPG logical ! operator.
    expression = re.sub(r"!(?!=)", "~", expression)
    expression = re.sub(r"([<>])\s+=", r"\1=", expression)
    expression = RELATION_TEMPORARY.sub(lambda match: RELATION_TEMPORARY_PREFIX + match[1], expression)
    expression = expression.translate(str.maketrans("{}", "()")).replace("&&", " and ").replace("||", " or ")
    return ast.parse(expression.strip(), mode="eval").body


def _number(value):
    if type(value) is Fraction:
        return value
    if type(value) not in (int, float):
        raise ValueError
    return Fraction(value)


def numeric_value(expression, parameters, aliases, runtime):
    def indexed_value(entries, index):
        if not isinstance(entries, (list, tuple)) or index.denominator != 1 or not 0 <= index < len(entries):
            raise ValueError
        return _number(entries[int(index)])

    def evaluate(node, active=()):
        if isinstance(node, ast.Name):
            name = node.id
            if name.startswith(RELATION_TEMPORARY_PREFIX):
                name = "$" + name[len(RELATION_TEMPORARY_PREFIX):]
            if name not in runtime and name in aliases and name not in active:
                return evaluate(numeric_expression(aliases[name]), (*active, name))
            return _number(values[name])
        if isinstance(node, ast.Constant):
            return _number(node.value)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mod):
                # Remainder follows truncation toward zero, including negative operands.
                left, right = evaluate(node.left, active), evaluate(node.right, active)
                return left - int(left / right) * right
            return OPERATIONS[type(node.op)](evaluate(node.left, active), evaluate(node.right, active))
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            name = node.value.id
            entries = values.get(f"{name}.entries", values.get(name))
            return indexed_value(entries, evaluate(node.slice, active))
        if isinstance(node, ast.Attribute):
            base = node.value
            if isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name):
                entries = values.get(f"{base.value.id}.{node.attr}")
                return indexed_value(entries, evaluate(base.slice, active))
            if isinstance(base, ast.Name) and node.attr in {"idx", "len", "max"}:
                return _number(values[f"{base.id}.{node.attr}"])
            raise ValueError
        if isinstance(node, ast.BoolOp):
            combine = all if isinstance(node.op, ast.And) else any
            return Fraction(combine(evaluate(operand, active) for operand in node.values))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            compare = COMPARISONS[type(node.ops[0])]
            return Fraction(compare(evaluate(node.left, active), evaluate(node.comparators[0], active)))
        if isinstance(node, ast.UnaryOp):
            apply = UNARY_OPERATIONS[type(node.op)]
            return apply(evaluate(node.operand, active))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            function, arities = NUMERIC_FUNCTIONS[node.func.id]
            if len(node.args) not in arities:
                raise ValueError
            return Fraction(function(*(evaluate(argument, active) for argument in node.args)))
        raise ValueError

    values = ChainMap(runtime, parameters, NUMERIC_CONSTANTS)
    try:
        return evaluate(numeric_expression(expression))
    except (KeyError, SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def integer_value(expression, parameters, aliases, runtime):
    value = numeric_value(expression, parameters, aliases, runtime)
    return int(value) if value is not None and value.denominator == 1 else None
