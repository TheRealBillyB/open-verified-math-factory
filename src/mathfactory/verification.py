"""Safe candidate parsing and symbolic comparison utilities."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import sympy as sp

_INTEGER_RE = re.compile(r"[+-]?\d+")
_RATIONAL_TEXT_RE = re.compile(r"[+-]?\d+(?:\.\d+)?(?:/[+-]?\d+)?")
_MAX_INPUT_LENGTH = 10_000
_MAX_RATIONAL_TEXT_LENGTH = 10_000
_MAX_AST_NODES = 256
_MAX_INTEGER_BITS = 4096
_MAX_EXPONENT = 64
_MAX_TERM_BOUND = 10_000
_MAX_DEGREE = 64
_MAX_VALUE_BITS = 8192
_MAX_CONSTANT_EXPONENT_FUNCTION_BITS = 12

_SYMBOLS = {
    "x": sp.Symbol("x"),
    "y": sp.Symbol("y"),
    "z": sp.Symbol("z"),
    "t": sp.Symbol("t"),
    "n": sp.Symbol("n"),
    "s": sp.Symbol("s"),
}
_CONSTANTS = {
    "pi": sp.pi,
    "E": sp.E,
    "I": sp.I,
}
_FUNCTIONS = {
    "sqrt": (sp.sqrt, 1),
    "sin": (sp.sin, 1),
    "cos": (sp.cos, 1),
    "tan": (sp.tan, 1),
    "exp": (sp.exp, 1),
    "log": (sp.log, 1),
    "Abs": (sp.Abs, 1),
}


class CandidateParseError(ValueError):
    """Raised when a candidate answer is not in its declared format."""


@dataclass(frozen=True, slots=True)
class _ParsedExpression:
    expression: sp.Expr
    term_bound: int
    degree: int
    value_bits: int


def candidate_answer_sha256(candidate: str) -> str:
    return hashlib.sha256(candidate.encode()).hexdigest()


def problem_fingerprint(problem: str) -> str:
    return hashlib.sha256(problem.encode()).hexdigest()


def steps_fingerprint(steps: Sequence[str] | None) -> str | None:
    if steps is None:
        return None
    payload = json.dumps(list(steps), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def parse_exact_int(candidate: str) -> int:
    value = candidate.strip()
    if len(value) > 10_000 or not _INTEGER_RE.fullmatch(value):
        raise CandidateParseError("expected an exact integer")
    try:
        return int(value)
    except ValueError as exc:
        raise CandidateParseError("exact integer is too large") from exc


def parse_exact_rational(candidate: str) -> Fraction:
    value = candidate.strip()
    if len(value) > _MAX_RATIONAL_TEXT_LENGTH or not _RATIONAL_TEXT_RE.fullmatch(value):
        raise CandidateParseError("expected an exact rational")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise CandidateParseError("expected an exact rational") from exc


def bounded_fraction_or_none(value: object) -> Fraction | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if len(stripped) > _MAX_RATIONAL_TEXT_LENGTH or not _RATIONAL_TEXT_RE.fullmatch(stripped):
        return None
    try:
        return Fraction(stripped)
    except (ValueError, ZeroDivisionError):
        return None


def parse_json_answer(candidate: str) -> Any:
    if len(candidate) > 1_000_000:
        raise CandidateParseError("JSON answer is too large")
    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, TypeError) as exc:
        raise CandidateParseError("expected valid JSON") from exc


def _check_budget(term_bound: int, degree: int, value_bits: int) -> None:
    if term_bound > _MAX_TERM_BOUND or degree > _MAX_DEGREE or value_bits > _MAX_VALUE_BITS:
        raise CandidateParseError("expression exceeds the safe complexity budget")


def _parse_ast_node(node: ast.AST) -> _ParsedExpression:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise CandidateParseError("only exact integer literals are supported")
        if abs(node.value).bit_length() > _MAX_INTEGER_BITS:
            raise CandidateParseError("integer literal is too large")
        value_bits = max(1, abs(node.value).bit_length())
        return _ParsedExpression(sp.Integer(node.value), 1, 0, value_bits)

    if isinstance(node, ast.Name):
        if node.id in _SYMBOLS:
            return _ParsedExpression(_SYMBOLS[node.id], 1, 1, 1)
        if node.id in _CONSTANTS:
            return _ParsedExpression(_CONSTANTS[node.id], 1, 0, 16)
        raise CandidateParseError(f"unsupported name: {node.id}")

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _parse_ast_node(node.operand)
        value_bits = operand.value_bits + int(isinstance(node.op, ast.USub))
        _check_budget(operand.term_bound, operand.degree, value_bits)
        expression = (
            operand.expression
            if isinstance(node.op, ast.UAdd)
            else -operand.expression
            if operand.expression.is_Number
            else sp.Mul(-1, operand.expression, evaluate=False)
        )
        return _ParsedExpression(
            expression,
            operand.term_bound,
            operand.degree,
            value_bits,
        )

    if isinstance(node, ast.BinOp):
        left = _parse_ast_node(node.left)
        right = _parse_ast_node(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            term_bound = left.term_bound + right.term_bound
            degree = max(left.degree, right.degree)
            value_bits = max(left.value_bits, right.value_bits) + 1
            _check_budget(term_bound, degree, value_bits)
            expression = (
                sp.Add(left.expression, right.expression, evaluate=False)
                if isinstance(node.op, ast.Add)
                else sp.Add(
                    left.expression,
                    sp.Mul(-1, right.expression, evaluate=False),
                    evaluate=False,
                )
            )
        elif isinstance(node.op, ast.Mult):
            term_bound = left.term_bound * right.term_bound
            degree = left.degree + right.degree
            value_bits = left.value_bits + right.value_bits
            _check_budget(term_bound, degree, value_bits)
            expression = sp.Mul(left.expression, right.expression, evaluate=False)
        elif isinstance(node.op, ast.Div):
            term_bound = left.term_bound * right.term_bound
            degree = left.degree + right.degree
            value_bits = left.value_bits + right.value_bits + 1
            _check_budget(term_bound, degree, value_bits)
            if right.expression.is_number:
                try:
                    if sp.simplify(right.expression) == 0:
                        raise CandidateParseError("division by zero")
                except CandidateParseError:
                    raise
                except Exception:
                    pass
            expression = sp.Mul(
                left.expression,
                sp.Pow(right.expression, -1, evaluate=False),
                evaluate=False,
            )
        elif isinstance(node.op, ast.Pow):
            if not right.expression.is_Integer:
                if right.expression in _SYMBOLS.values() and left.expression.is_Integer:
                    value_bits = left.value_bits + right.value_bits + 1
                    _check_budget(1, 1, value_bits)
                    expression = sp.Pow(
                        left.expression,
                        right.expression,
                        evaluate=False,
                    )
                    return _ParsedExpression(expression, 1, 1, value_bits)
                raise CandidateParseError("only constant integer exponents are supported")
            exponent = int(right.expression)
            if abs(exponent) > _MAX_EXPONENT:
                raise CandidateParseError("exponent exceeds the safe limit")
            if exponent == 0:
                term_bound = 1
                degree = 0
                value_bits = 1
            else:
                term_bound = left.term_bound ** abs(exponent)
                degree = left.degree * abs(exponent)
                value_bits = max(1, left.value_bits) * abs(exponent) + 1
            _check_budget(term_bound, degree, value_bits)
            expression = sp.Pow(left.expression, exponent, evaluate=False)
        else:
            raise CandidateParseError("unsupported arithmetic operator")
        return _ParsedExpression(expression, term_bound, degree, value_bits)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise CandidateParseError("unsupported function call")
        function_name = node.func.id
        if function_name == "Rational":
            if len(node.args) != 2:
                raise CandidateParseError("Rational expects two integer arguments")
            numerator = _parse_ast_node(node.args[0])
            denominator = _parse_ast_node(node.args[1])
            if not numerator.expression.is_Integer or not denominator.expression.is_Integer:
                raise CandidateParseError("Rational expects integer arguments")
            value_bits = numerator.value_bits + denominator.value_bits + 1
            _check_budget(1, 0, value_bits)
            try:
                expression = sp.Rational(
                    int(numerator.expression),
                    int(denominator.expression),
                )
            except (ValueError, ZeroDivisionError) as exc:
                raise CandidateParseError("invalid rational literal") from exc
            return _ParsedExpression(expression, 1, 0, value_bits)

        if function_name not in _FUNCTIONS:
            raise CandidateParseError(f"unsupported function: {function_name}")
        function, arity = _FUNCTIONS[function_name]
        if len(node.args) != arity:
            raise CandidateParseError(f"{function_name} expects {arity} argument(s)")
        arguments = [_parse_ast_node(argument) for argument in node.args]
        term_bound = max(
            (argument.term_bound for argument in arguments),
            default=1,
        )
        degree = max((argument.degree for argument in arguments), default=0)
        argument_bits = max(
            (argument.value_bits for argument in arguments),
            default=1,
        )
        if function_name == "exp":
            if any(
                not argument.expression.free_symbols
                and argument.value_bits > _MAX_CONSTANT_EXPONENT_FUNCTION_BITS
                for argument in arguments
            ):
                raise CandidateParseError("constant exponential argument is too large")
            if any(argument.expression.free_symbols for argument in arguments):
                value_bits = argument_bits + 16
            elif argument_bits > 16:
                value_bits = _MAX_VALUE_BITS + 1
            else:
                value_bits = ((1 << argument_bits) * 1443) // 1000 + 1
        elif function_name == "sqrt":
            value_bits = argument_bits // 2 + 1
        else:
            value_bits = argument_bits + 1
        _check_budget(term_bound, degree, value_bits)
        return _ParsedExpression(
            function(*(argument.expression for argument in arguments)),
            term_bound,
            degree,
            value_bits,
        )

    raise CandidateParseError("unsupported expression syntax")


def parse_sympy_expression(candidate: str) -> sp.Expr:
    """Parse an exact expression through a strict AST whitelist.

    The parser intentionally avoids Python eval and SymPy's eval-based parser.
    It also bounds integer size, expression-tree size, exponents, and expansion
    complexity so untrusted RLVR candidates cannot request enormous computations.
    """

    value = candidate.strip()
    if not value or len(value) > _MAX_INPUT_LENGTH:
        raise CandidateParseError("empty or excessively long SymPy expression")
    if "\x00" in value:
        raise CandidateParseError("invalid null byte in expression")

    try:
        tree = ast.parse(value.replace("^", "**"), mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise CandidateParseError("invalid expression syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        raise CandidateParseError("expression has too many syntax nodes")
    return _parse_ast_node(tree.body).expression


def expressions_equivalent(left: sp.Expr, right: sp.Expr) -> bool:
    """Return True only when SymPy can establish exact equivalence."""

    try:
        if left == right:
            return True
        difference = sp.expand(left - right)
        if difference == 0:
            return True
        simplified = sp.simplify(difference)
        if simplified == 0:
            return True
        equals_zero = simplified.equals(0)
        return equals_zero is True
    except Exception:
        return False


def expression_is_zero(expression: sp.Expr) -> bool:
    """Fast exact zero check with cheaper rewrites before full simplification."""

    try:
        if expression == 0:
            return True
        if sp.cancel(expression) == 0:
            return True
        if sp.factor(expression) == 0:
            return True
        return expressions_equivalent(expression, sp.Integer(0))
    except Exception:
        return False


def matrices_equivalent(left: sp.MatrixBase, right: sp.MatrixBase) -> bool:
    """Compare matrices element-by-element using exact symbolic equivalence."""

    if left.shape != right.shape:
        return False
    return all(
        expressions_equivalent(left[index], right[index]) for index in range(left.rows * left.cols)
    )


def matrix_from_json(candidate: str, *, rows: int, columns: int = 1) -> sp.Matrix:
    value = parse_json_answer(candidate)
    if not isinstance(value, list) or len(value) != rows:
        raise CandidateParseError(f"expected a {rows}x{columns} JSON matrix")

    normalized: list[list[sp.Expr]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != columns:
            raise CandidateParseError(f"expected a {rows}x{columns} JSON matrix")
        converted: list[sp.Expr] = []
        for item in row:
            if isinstance(item, bool) or not isinstance(item, (int, str)):
                raise CandidateParseError("matrix entries must be exact integers or expressions")
            if isinstance(item, int) and abs(item).bit_length() > _MAX_INTEGER_BITS:
                raise CandidateParseError("matrix integer entry is too large")
            converted.append(
                parse_sympy_expression(item) if isinstance(item, str) else sp.Integer(item)
            )
        normalized.append(converted)
    return sp.Matrix(normalized)
