"""Exact arithmetic over a small finite-support polynomial ring, not a CAS."""
from fractions import Fraction
import re

from .metrics import _checked, _MAX_DEPTH, _MAX_EXPONENT, _MAX_TOKENS, _NUMBER, _number, _OPERATORS, _ParseFailure

_TOKEN = re.compile(rf'{_NUMBER}|\\[A-Za-z]+|[A-Za-z]|[+−*/^(){{}}×÷-]|[^\s]')
_NUMERAL = re.compile(_NUMBER)
_TERMS = 64
_SYMBOL_POWER = 32
_RADICAND = 1_000_000
_ONE = {(): Fraction(1)}


def constant(value):
    return {(): Fraction(value)} if value else {}


def key(poly):
    return tuple(sorted(poly.items()))


def add(a, b, sign=1):
    result = dict(a)
    for term, coef in b.items():
        value = _checked(result.get(term, 0) + sign * coef)
        if value:
            result[term] = value
        else:
            result.pop(term, None)
    if len(result) > _TERMS:
        raise _ParseFailure('limit_exceeded')
    return result


def mul(a, b):
    result = {}
    for left, x in a.items():
        for right, y in b.items():
            exponents = dict(left)
            for symbol, exponent in right:
                exponents[symbol] = exponents.get(symbol, 0) + exponent
            factor = _checked(x * y)
            for symbol, exponent in exponents.items():
                if symbol == 'i':
                    factor *= (-1) ** (exponent // 2)
                    exponents[symbol] %= 2
                elif symbol.startswith('#'):
                    factor *= int(symbol[1:]) ** (exponent // 2)
                    exponents[symbol] %= 2
                elif abs(exponent) > _SYMBOL_POWER:
                    raise _ParseFailure('limit_exceeded')
            term = tuple(sorted((symbol, exponent) for symbol, exponent in exponents.items() if exponent))
            coef = _checked(result.get(term, 0) + factor)
            if coef:
                result[term] = coef
            else:
                result.pop(term, None)
            if len(result) > _TERMS:
                raise _ParseFailure('limit_exceeded')
    return result


def rational(poly):
    if len(poly) > int(() in poly):
        raise _ParseFailure('unsupported')
    return poly.get((), Fraction(0))


def scale(poly, factor):
    return {term: _checked(coef * factor) for term, coef in poly.items()} if factor else {}


def inverse(poly):
    if not poly:
        raise _ParseFailure('malformed')
    if len(poly) != 1:
        raise _ParseFailure('unsupported')
    (term, coef), = poly.items()
    factors = []
    for symbol, exponent in term:
        if symbol == r'\pi':
            exponent = -exponent
        elif symbol == 'i':
            coef = -coef
        elif symbol.startswith('#'):
            coef *= int(symbol[1:])
        else:
            raise _ParseFailure('unsupported')
        factors.append((symbol, exponent))
    return {tuple(factors): _checked(1 / coef)}


def power(poly, exponent):
    if abs(exponent) > _MAX_EXPONENT:
        raise _ParseFailure('limit_exceeded')
    if not exponent and not poly:
        raise _ParseFailure('malformed')
    if exponent < 0:
        poly, exponent = inverse(poly), -exponent
    result = _ONE
    while exponent:
        if exponent & 1:
            result = mul(result, poly)
        exponent //= 2
        if exponent:
            poly = mul(poly, poly)
    return result


def root(number):
    if number < 0:
        raise _ParseFailure('unsupported')
    if not number:
        return {}
    n = number.numerator * number.denominator
    if n > _RADICAND:
        raise _ParseFailure('limit_exceeded')
    outside, factors, divisor = 1, [], 2
    while divisor * divisor <= n:
        exponent = 0
        while n % divisor == 0:
            n //= divisor
            exponent += 1
        if exponent & 1:
            factors.append((f'#{divisor}', 1))
        outside *= divisor ** (exponent // 2)
        divisor += 1
    if n > 1:
        factors.append((f'#{n}', 1))
    return {tuple(sorted(factors)): Fraction(outside, number.denominator)}


def _letter(token):
    return len(token) == 1 and token.isascii() and token.isalpha()


class Arithmetic:
    """Bounded exact expressions. Notation that is unresolved between readings is unsupported:
    a numeral with an exponent part (2e+1 is 20 or 2e + 1) and adjacent letters (a word or a product)."""

    def __init__(self, text):
        self.tokens = [_OPERATORS.get(t, t) for t in _TOKEN.findall(text)]
        if len(self.tokens) > _MAX_TOKENS:
            raise _ParseFailure('limit_exceeded')
        if (any(_NUMERAL.fullmatch(t) and t.strip('0123456789.,') for t in self.tokens)
                or any(_letter(a) and _letter(b) for a, b in zip(self.tokens, self.tokens[1:]))):
            raise _ParseFailure('unsupported')
        self.pos = 0

    @property
    def token(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else ''

    def take(self):
        token = self.token
        if not token:
            raise _ParseFailure('malformed')
        self.pos += 1
        return token

    def group(self, opening, closing, depth):
        if self.take() != opening:
            raise _ParseFailure('malformed')
        value = self.sum(depth + 1)
        if self.take() != closing:
            raise _ParseFailure('malformed')
        return value

    def fraction_argument(self, depth):
        if self.token == '{':
            return self.group('{', '}', depth)
        token = self.token
        if not token or not token.isascii() or not token.isdecimal():
            raise _ParseFailure('unsupported')
        # TeX's unbraced command argument is a single token, not a whole numeral.
        if len(token) == 1:
            self.take()
        else:
            self.tokens[self.pos] = token[1:]
        return constant(int(token[0]))

    def mixed(self, whole, depth):
        """TeX mixed number: an integer immediately followed by a proper fraction of integer literals."""
        self.take()
        start = self.pos
        part = mul(self.fraction_argument(depth), inverse(self.fraction_argument(depth)))
        literal = all(t.isdecimal() or t in '{}' for t in self.tokens[start:self.pos])
        if not whole.isdecimal() or not literal or self.token == '^' or not 0 < rational(part) < 1:
            raise _ParseFailure('ambiguous')
        return constant(int(whole) + rational(part))

    def signed(self, depth, exponent=False, mixed=True):
        """One signed atom. An unbraced exponent is a single digit (TeX's one-token argument);
        a mixed number is never read inside an exponent or as a divisor."""
        if depth > _MAX_DEPTH:
            raise _ParseFailure('limit_exceeded')
        token = self.token
        if token in ('+', '-'):
            self.take()
            return scale(self.signed(depth + 1, exponent, mixed), -1 if token == '-' else 1)
        if _NUMERAL.fullmatch(token):
            numeral = self.take()
            if exponent and len(numeral) > 1:
                raise _ParseFailure('ambiguous')
            is_mixed = self.token == r'\frac' and mixed and not exponent
            value = self.mixed(numeral, depth) if is_mixed else constant(_number(numeral))
        elif token == '(':
            value = self.group('(', ')', depth)
        elif token == r'\frac':
            self.take()
            numerator = self.fraction_argument(depth)
            denominator = self.fraction_argument(depth)
            value = mul(numerator, inverse(denominator))
        elif token == r'\sqrt':
            self.take()
            value = root(rational(self.fraction_argument(depth)))
        elif token == r'\pi' or token and len(token) == 1 and token.isascii() and token.isalpha():
            value = {((self.take(), 1),): Fraction(1)}
        else:
            raise _ParseFailure('unsupported' if token else 'malformed')
        if self.token == '^':
            self.take()
            if self.token in ('+', '-'):
                raise _ParseFailure('unsupported')
            power_of = rational(self.group('{', '}', depth) if self.token == '{' else self.signed(depth + 1, True))
            if power_of.denominator != 1:
                raise _ParseFailure('unsupported')
            value = power(value, power_of.numerator)
        return value

    @staticmethod
    def implicit_factor(token):
        return token in ('(', r'\sqrt', r'\frac', r'\pi') or (
            len(token) == 1 and token.isascii() and token.isalpha()
        )

    def product(self, depth):
        value = self.signed(depth)
        while token := self.token:
            if token in ('*', '/'):
                self.take()
                rhs = self.signed(depth, mixed=token != '/')
                if token == '/' and self.implicit_factor(self.token):
                    raise _ParseFailure('ambiguous')
                value = mul(value, rhs if token == '*' else inverse(rhs))
            elif self.implicit_factor(token):
                value = mul(value, self.signed(depth))
            else:
                break
        return value

    def sum(self, depth=0):
        value = self.product(depth)
        while self.token in ('+', '-'):
            sign = -1 if self.take() == '-' else 1
            value = add(value, self.product(depth), sign)
        return value

    def _whole(self, rule, leftover):
        try:
            value = rule()
        except ZeroDivisionError as exc:
            raise _ParseFailure('malformed') from exc
        if self.token:
            raise _ParseFailure(leftover)
        return value

    def parse(self):
        return self._whole(self.sum, 'malformed')

    def term(self):
        """One signed product term, as a unit or currency marker binds; a trailing +/- is not its operand."""
        return self._whole(lambda: self.product(0), 'ambiguous')

    def argument(self):
        """One function argument: a braced or parenthesized group, or a single unpowered atom.

        Nothing may follow it, so a power after the argument, as in cot(2)^2, is refused as ambiguous.
        """
        def one():
            if self.token in ('{', '('):
                return self.group(self.token, '}' if self.token == '{' else ')', 0)
            start = self.pos
            value = self.signed(0)
            if '^' in self.tokens[start:self.pos]:
                raise _ParseFailure('ambiguous')
            return value
        return self._whole(one, 'ambiguous')
