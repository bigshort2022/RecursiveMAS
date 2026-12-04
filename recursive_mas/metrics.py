"""Strict answer policy for rescorable generation receipts; no backend imports."""

from dataclasses import dataclass
from fractions import Fraction
import re
from typing import Callable, Literal, TypeVar


STRICT_POLICY = "strict-exact-v1"
ParseStatus = Literal["ok", "missing", "malformed", "ambiguous", "unsupported", "limit_exceeded"]

_MAX_RESPONSE = 32_768
_MAX_EXPRESSION = 1_024
_MAX_TOKENS = 256
_MAX_DEPTH = 32
_MAX_DIGITS = 128
_MAX_EXPONENT = 256
_MAX_BITS = 4_096

_FINAL = re.compile(r"^[ \t]*(?:final[ \t]+)?(?:answer|choice)[ \t]*:", re.IGNORECASE | re.MULTILINE)
_GOLD_SEPARATOR = re.compile(r"^[ \t]*####[ \t]*", re.MULTILINE)
_BOX = re.compile(r"\\boxed\b")
_DELIMITERS = {"$$": "$$", "$": "$", r"\(": r"\)", r"\[": r"\]"}
_DELIMITER_ENDS = {end: begin for begin, end in _DELIMITERS.items()}
_CHOICE = re.compile(r"(?:([A-Za-z])|\(([A-Za-z])\)|\[([A-Za-z])\])\.?")
_CHOICE_BEFORE_BOX = re.compile(
    r"(?<!\w)(?:[A-Za-z]|\([A-Za-z]\)|\[[A-Za-z]\])\.?\s*(?:[,/;|]|\bor\b|\band\b)$",
    re.IGNORECASE,
)
_CHOICE_SEPARATOR = re.compile(r"\s*(?:[,/;|]|\bor\b|\band\b)\s*|\s+", re.IGNORECASE)
_INTEGER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_NUMBER = rf"(?:{_INTEGER}(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_TOKEN = re.compile(
    rf"(?P<number>{_NUMBER})|(?P<space>\s+)|(?P<operator>\\(?:[dt]?frac|times|cdot|div)\b|[+−*/^(){{}}×÷-])|(?P<unsupported>.)"
)
_OPERATORS = {r"\dfrac": r"\frac", r"\tfrac": r"\frac", r"\times": "*", r"\cdot": "*",
              r"\div": "/", "×": "*", "÷": "/", "−": "-"}
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class Score:
    correct: bool
    prediction_status: ParseStatus
    gold_status: ParseStatus


class _ParseFailure(Exception):
    def __init__(self, status: ParseStatus):
        self.status = status


def _single_match(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    matches = pattern.finditer(text)
    first = next(matches, None)
    if first is not None and next(matches, None) is not None:
        raise _ParseFailure("ambiguous")
    return first


def _unbox(text: str, start: int, marker_end: int, *, declared: bool) -> str:
    if start and text[start - 1] == "\\":
        raise _ParseFailure("malformed")
    pos = marker_end
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos == len(text) or text[pos] != "{":
        raise _ParseFailure("malformed")
    begin = pos + 1
    depth = 1
    for end in range(begin, len(text)):
        if text[end] == "{":
            depth += 1
            if depth > _MAX_DEPTH:
                raise _ParseFailure("limit_exceeded")
        elif text[end] == "}":
            depth -= 1
            if depth == 0:
                break
    else:
        raise _ParseFailure("malformed")
    prefix = text[:start].strip()
    if declared and prefix and prefix not in _DELIMITERS:
        raise _ParseFailure("ambiguous")
    suffix = text[end + 1:].strip()
    if suffix.endswith("."):
        suffix = suffix[:-1].rstrip()
    opening = next((mark for mark in _DELIMITERS if prefix.endswith(mark)), None)
    before = prefix[:-len(opening)].rstrip() if opening else prefix
    if _CHOICE_BEFORE_BOX.search(before):
        raise _ParseFailure("ambiguous")
    if before.endswith(("+", "-", "−", "*", "/", "^", "×", "÷", r"\times", r"\cdot", r"\div")):
        raise _ParseFailure("malformed")
    answer = text[begin:end].strip()
    if suffix != _DELIMITERS.get(opening, "") or not answer:
        raise _ParseFailure("malformed")
    return answer


def _extract(text: str | None, *, gsm_gold: bool) -> str:
    if text is None:
        raise _ParseFailure("missing")
    if len(text) > _MAX_RESPONSE:
        raise _ParseFailure("limit_exceeded")
    text = text.strip()
    if not text:
        raise _ParseFailure("missing")
    label = _single_match(_FINAL, text)
    separator = _single_match(_GOLD_SEPARATOR, text) if gsm_gold else None
    if label is not None and separator is not None:
        raise _ParseFailure("ambiguous")
    declaration = label or separator
    box = _single_match(_BOX, text)
    if declaration is not None:
        if box is not None and box.start() < declaration.end():
            raise _ParseFailure("ambiguous")
        start = declaration.end()
    else:
        start = 0
    if box is not None:
        answer = _unbox(text[start:], box.start() - start, box.end() - start,
                        declared=declaration is not None)
    else:
        answer = text[start:].strip()
        for begin, end in _DELIMITERS.items():
            if answer.startswith(begin):
                if answer.endswith(end + "."):
                    answer = answer[:-1].rstrip()
                if len(answer) < len(begin) + len(end) or not answer.endswith(end):
                    raise _ParseFailure("malformed")
                answer = answer[len(begin):-len(end)]
                break
        else:
            if answer.endswith(tuple(_DELIMITER_ENDS)):
                raise _ParseFailure("malformed")
    answer = answer.strip()
    if len(answer) > _MAX_EXPRESSION:
        raise _ParseFailure("limit_exceeded")
    if not answer:
        raise _ParseFailure("missing")
    return answer


def _checked(value: Fraction) -> Fraction:
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > _MAX_BITS:
        raise _ParseFailure("limit_exceeded")
    return value


def _number(literal: str) -> Fraction:
    normalized = literal.replace(",", "").lower()
    mantissa, sep, exponent = normalized.partition("e")
    if (len(mantissa) - ("." in mantissa) > _MAX_DIGITS
            or sep and abs(int(exponent)) > _MAX_EXPONENT):
        raise _ParseFailure("limit_exceeded")
    return Fraction(normalized)


class _Arithmetic:
    def __init__(self, text: str):
        self._tokens = _TOKEN.finditer(text)
        self._count = 0
        self.token = ""
        self.is_number = False
        self._advance()

    def _advance(self) -> None:
        for match in self._tokens:
            kind = match.lastgroup
            if kind == "space":
                continue
            self._count += 1
            if self._count > _MAX_TOKENS:
                raise _ParseFailure("limit_exceeded")
            if kind == "unsupported":
                raise _ParseFailure("unsupported")
            token = match[0]
            self.token = _OPERATORS.get(token, token)
            self.is_number = kind == "number"
            return
        self.token = ""
        self.is_number = False

    def _group(self, opening: str, closing: str, depth: int) -> Fraction:
        if self.token != opening:
            raise _ParseFailure("malformed")
        self._advance()
        value = self._sum(depth + 1)
        if self.token != closing:
            raise _ParseFailure("malformed")
        self._advance()
        return value

    def _signed_power(self, depth: int) -> Fraction:
        if depth > _MAX_DEPTH:
            raise _ParseFailure("limit_exceeded")
        token = self.token
        if token in ("+", "-"):
            self._advance()
            value = self._signed_power(depth + 1)
            return -value if token == "-" else value
        if self.is_number:
            value = _number(token)
            self._advance()
        elif token == "(":
            value = self._group("(", ")", depth)
        elif token == r"\frac":
            self._advance()
            numerator = self._group("{", "}", depth)
            denominator = self._group("{", "}", depth)
            value = _checked(numerator / denominator)
        else:
            raise _ParseFailure("malformed")
        if self.token == "^":
            self._advance()
            exponent = (self._group("{", "}", depth) if self.token == "{"
                        else self._signed_power(depth + 1))
            if exponent.denominator != 1:
                raise _ParseFailure("unsupported")
            power = exponent.numerator
            bits = max(value.numerator.bit_length(), value.denominator.bit_length())
            if abs(power) > _MAX_EXPONENT or (bits - 1) * abs(power) >= _MAX_BITS:
                raise _ParseFailure("limit_exceeded")
            if not value and power == 0:
                raise _ParseFailure("malformed")
            value = _checked(value ** power)
        return value

    def _product(self, depth: int) -> Fraction:
        value = self._signed_power(depth)
        while self.token in ("*", "/"):
            operator = self.token
            self._advance()
            right = self._signed_power(depth)
            value = _checked(value * right if operator == "*" else value / right)
        return value

    def _sum(self, depth: int) -> Fraction:
        value = self._product(depth)
        while self.token in ("+", "-"):
            operator = self.token
            self._advance()
            right = self._product(depth)
            value = _checked(value + right if operator == "+" else value - right)
        return value

    def parse(self) -> Fraction:
        try:
            value = self._sum(0)
        except ZeroDivisionError as exc:
            raise _ParseFailure("malformed") from exc
        if self.token:
            raise _ParseFailure("malformed")
        return value


def _choice(text: str, choices: str) -> str:
    match = _CHOICE.fullmatch(text)
    if match:
        label = match[match.lastindex].upper()
        if label in choices:
            return label
        raise _ParseFailure("unsupported")
    parts = _CHOICE_SEPARATOR.split(text)
    if len(parts) > 1 and all(_CHOICE.fullmatch(part) for part in parts):
        raise _ParseFailure("ambiguous")
    if text.startswith(("(", "[")) or text.endswith((")", "]")):
        raise _ParseFailure("malformed")
    raise _ParseFailure("unsupported")


def _parse(text: str | None, parse_value: Callable[[str], _T], *, gsm_gold: bool = False) -> tuple[ParseStatus, _T | None]:
    try:
        return "ok", parse_value(_extract(text, gsm_gold=gsm_gold))
    except _ParseFailure as exc:
        return exc.status, None


def _score(prediction: str | None, gold: str | None, parse_value: Callable[[str], _T], *, gsm_gold: bool = False) -> Score:
    prediction_status, predicted = _parse(prediction, parse_value)
    gold_status, expected = _parse(gold, parse_value, gsm_gold=gsm_gold)
    return Score(prediction_status == gold_status == "ok" and predicted == expected,
                 prediction_status, gold_status)


def score_math(prediction: str | None, gold: str | None) -> Score:
    """Compare exact rationals with no tolerance or symbolic fallback.

    Accept one literal answer, terminal \\boxed{...}, or labeled final answer;
    a gold answer may also use a GSM8K #### line. Expressions support signed
    integers, grouped commas, decimal/scientific notation, parentheses, + - * /,
    integer powers, and LaTeX fractions and multiplication/division operators.
    Equations, roots, units, implicit multiplication, and arbitrary LaTeX are
    outside the policy. Work is capped by input, token, depth, and size budgets.
    """
    return _score(prediction, gold, lambda text: _Arithmetic(text).parse(), gsm_gold=True)


def score_choice(prediction: str | None, gold: str | None, *, choices: str = "ABCD") -> Score:
    """Require one allowed letter, optionally wrapped, boxed, or final-labeled."""
    if not choices or not all("A" <= char <= "Z" for char in choices) or len(set(choices)) != len(choices):
        raise ValueError("choices must contain distinct uppercase ASCII letters")
    return _score(prediction, gold, lambda text: _choice(text, choices))
