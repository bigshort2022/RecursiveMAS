"""Opt-in bounded exact MATH scorer; v1 byte identity remains unchanged."""
from fractions import Fraction
import re

from . import math_symbols as sym
from .metrics import _MAX_DEPTH, _MAX_EXPRESSION, Score, _ParseFailure, _parse

POLICY = 'strict-math-v2'
SOLUTION_SET = 'solution_set'
INTERVAL = 'interval'
_WORDS = re.compile(r'[A-Za-z]+(?: [A-Za-z]+){0,5}|\([A-Z]\)')
_TEXT = re.compile(r'\\(?:text|mbox)\{([^{}]{1,64})\}')
_UNIT_TAIL = re.compile(r'\\(?:text|mbox)\{([^{}]{1,40})\}(?:\^(?:([23])|\{([23])\}))?\s*$')
_RADIX = re.compile(r'([+-]?[0-9]+)_\{?([0-9]{1,2})\}?')
_DEGREE = re.compile(r'\^\s*(?:\\circ|\{\s*\\circ\s*\})\s*$')
_PERCENT = re.compile(r'\s*\\?%\s*$')
_ENUMERATION = re.compile(r'\bEnter\s+(?:all\s+(?:the\s+)?|the\s+)?(?:[a-z]+\s+){0,2}'
                          r'(?:solutions|roots|values|integers|zeros),\s+separated\s+by\s+commas\b')
_ROOT_REQUEST = re.compile(r'\bFind\s+(?:all\s+(?:the\s+)?|the\s+)(?:(?:real|integer|complex|rational)\s+)?'
                           r'(?:roots|solutions|zeros)\s+(?:of|to)\b')
_INTERVAL_REQUEST = re.compile(r'\binterval\s+notation\b')
_ORDER_REQUEST = re.compile(r'\bin\s+(?:(?:increasing|decreasing|ascending|descending)\s+)?order\b'
                            r'|\bfrom\s+(?:least|smallest)\s+to\s+(?:greatest|largest)\b'
                            r'|\bfrom\s+(?:greatest|largest)\s+to\s+(?:least|smallest)\b', re.IGNORECASE)
_ARRAY = re.compile(r'\\begin\{(p?matrix|bmatrix|Bmatrix)\}(.+)\\end\{\1\}', re.DOTALL)
_MEMBERSHIP = re.compile(r'([A-Za-z])\s*\\in(?![A-Za-z])\s*(.+)', re.DOTALL)
_PAIR_LIMIT = 24
_GROUPED = re.compile(r'[0-9],[0-9]{3}(?![0-9])')
_UNITS = {
    'degree': ('degree', 1), 'degrees': ('degree', 1),
    'inch': ('inch', 1), 'inches': ('inch', 1), 'square inches': ('inch', 2),
    'cm': ('cm', 1), 'feet': ('foot', 1), 'foot': ('foot', 1),
    'cent': ('cent', 1), 'cents': ('cent', 1),
}


def _parts(text, separator, *, grouping=True):
    chunks = []
    depth = start = i = 0
    while i < len(text):
        if depth == 0 and text.startswith(separator, i):
            if grouping and separator == ',' and i and _GROUPED.match(text, i - 1):
                raise _ParseFailure('ambiguous')
            chunks.append(text[start:i].strip())
            if len(chunks) >= _PAIR_LIMIT:
                raise _ParseFailure('limit_exceeded')
            i += len(separator)
            start = i
            continue
        char = text[i]
        if char in '([{':
            depth += 1
        elif char in ')]}':
            depth -= 1
        if depth < 0:
            raise _ParseFailure('malformed')
        if depth > _MAX_DEPTH:
            raise _ParseFailure('limit_exceeded')
        i += 1
    if depth:
        raise _ParseFailure('malformed')
    chunks.append(text[start:].strip())
    if not all(chunks):
        raise _ParseFailure('malformed')
    return chunks


def _format(text):
    text = re.sub(r'\\(?:left|right)(?=\s*[()\[\]])\s*', '', text)
    text = re.sub(r'(?<=\d),[ \t]*\\![ \t]*(?=\d{3}(?:\D|$))', '', text)
    return text.replace('π', r'\pi ').replace('±', r'\pm').replace('°', r'^\circ')

def _scalar(text):
    return 'scalar', sym.key(sym.Arithmetic(text).parse())


def _term(text):
    return 'scalar', sym.key(sym.Arithmetic(text).term())


def _encloses(text):
    level = 0
    for i, char in enumerate(text):
        level += int(char == '(') - int(char == ')')
        if level == 0:
            return i == len(text) - 1
    return False


def _endpoint(text):
    if text in (r'-\infty', r'\infty', r'+\infty'):
        return ('infinity', -1 if text.startswith('-') else 1)
    return _scalar(text)


def _bound_order(bound):
    if bound[0] == 'infinity':
        return bound[1], Fraction(0)
    return 0, sym.rational(dict(bound[1]))


def _interval(text):
    if text[:1] not in ('(', '[') or text[-1:] not in (')', ']'):
        raise _ParseFailure('unsupported')
    ends = _parts(text[1:-1], ',', grouping=False)
    if len(ends) != 2:
        raise _ParseFailure('unsupported')
    left, right = map(_endpoint, ends)
    lower_closed, upper_closed = text[0] == '[', text[-1] == ']'
    if (left[0] == 'infinity' and (left[1] != -1 or lower_closed)
            or right[0] == 'infinity' and (right[1] != 1 or upper_closed)):
        raise _ParseFailure('malformed')
    if left[0] == 'scalar' and right[0] == 'scalar':
        order = _sign(sym.add(dict(right[1]), dict(left[1]), -1))
    else:
        order = 1
    if order < 0 or order == 0 and not (lower_closed and upper_closed):
        raise _ParseFailure('malformed')
    return left, right, lower_closed, upper_closed


_PI = (Fraction(314159265358979, 10**14), Fraction(314159265358980, 10**14))


def _sign(poly):
    """Exact sign when every term shares one sign or the value is a + b*r for one square root or pi r."""
    constant = poly.get((), Fraction(0))
    rest = {term: coef for term, coef in poly.items() if term}
    if all(symbol.startswith('#') or symbol == r'\pi' for term in rest for symbol, _ in term):
        signs = {coef > 0 for coef in rest.values()} | ({constant > 0} if constant else set())
        if len(signs) == 1:
            return 1 if signs.pop() else -1
        if not signs:
            return 0
    if len(rest) != 1:
        raise _ParseFailure('unsupported')
    (term, coef), = rest.items()
    if len(term) != 1 or term[0][1] != 1:
        raise _ParseFailure('unsupported')
    symbol = term[0][0]
    if symbol.startswith('#'):
        if constant == 0 or (constant > 0) == (coef > 0):
            return 1 if coef > 0 else -1
        larger = coef * coef * int(symbol[1:]) - constant * constant
        return (larger > 0) - (larger < 0) if coef > 0 else (larger < 0) - (larger > 0)
    if symbol == r'\pi':
        signs = {(value > 0) - (value < 0) for value in (constant + coef * bound for bound in _PI)}
        if len(signs) == 1 and 0 not in signs:
            return signs.pop()
    raise _ParseFailure('unsupported')


def _intervals(pieces):
    rows = [_interval(piece) for piece in pieces]
    if len(rows) == 1:
        return 'intervals', tuple(rows)
    merged = []
    for left, right, lc, rc in sorted(rows, key=lambda row: (_bound_order(row[0]), not row[2])):
        if merged:
            old_left, old_right, old_lc, old_rc = merged[-1]
            lower, old_upper = _bound_order(left), _bound_order(old_right)
            if lower < old_upper or lower == old_upper and (old_rc or lc):
                upper = _bound_order(right)
                if upper > old_upper:
                    merged[-1] = old_left, right, old_lc, rc
                elif upper == old_upper:
                    merged[-1] = old_left, right, old_lc, old_rc or rc
                continue
        merged.append((left, right, lc, rc))
    return 'intervals', tuple(merged)


def _set(text):
    values = set()
    for item in _parts(text, ','):
        if item.count(r'\pm') > 1:
            raise _ParseFailure('ambiguous')
        signs = ('+', '-') if r'\pm' in item else ('+',)
        for sign in signs:
            values.add(_scalar(item.replace(r'\pm', sign)))
    return 'set', frozenset(values)


def _matrix(body):
    rows = tuple(tuple(_scalar(value) for value in _parts(row, '&')) for row in _parts(body, r'\\'))
    if any(len(row) != len(rows[0]) for row in rows):
        raise _ParseFailure('malformed')
    return 'matrix', rows


def _equation(left, right):
    polynomial = sym.add(sym.Arithmetic(left).parse(), sym.Arithmetic(right).parse(), -1)
    monomials = {_variables(term) for term in polynomial} - {()}
    if not monomials:
        raise _ParseFailure('unsupported')
    lead = min(monomials)
    coefficient = {tuple(f for f in term if f not in lead): value
                   for term, value in polynomial.items() if _variables(term) == lead}
    return 'equation', sym.key(sym.mul(polynomial, sym.inverse(coefficient)))


def _variables(term):
    return tuple(factor for factor in term if factor[0] not in ('i', r'\pi') and not factor[0].startswith('#'))


def _answer(raw, kind=None, *, declared=True):
    text = _format(raw)
    if len(text) > _MAX_EXPRESSION:
        raise _ParseFailure('limit_exceeded')
    if matrix := _ARRAY.fullmatch(text):
        return _matrix(matrix[2])
    if member := _MEMBERSHIP.fullmatch(text):
        intervals = _intervals(_parts(member[2], r'\cup'))
        return intervals if kind == INTERVAL else ('membership', member[1], intervals)
    if (text.startswith(r'\{') and text.endswith(r'\}') or r'\pm' in text) and kind == INTERVAL:
        raise _ParseFailure('ambiguous')
    if text.startswith(r'\{') and text.endswith(r'\}'):
        return _set(text[2:-2])
    if r'\pm' in text:
        return _set(text)
    if (r'\cup' in text or text.startswith('[') or text.endswith(']') or r'\infty' in text
            or kind == INTERVAL and text.startswith('(')):
        return _intervals(_parts(text, r'\cup'))
    if text.startswith('(') and text.endswith(')') and _encloses(text):
        items = _parts(text[1:-1], ',')
        if len(items) > 1:
            return 'ordered', tuple(map(_scalar, items))
    if radix := _RADIX.fullmatch(text):
        digits, base = radix.groups()
        if ('{' in text) != ('}' in text) or not 2 <= int(base) <= 10 or len(digits) > 128:
            raise _ParseFailure('unsupported')
        try:
            return 'radix', int(base), int(digits, int(base))
        except ValueError as exc:
            raise _ParseFailure('malformed') from exc
    if label := _TEXT.fullmatch(text):
        value = ' '.join(label[1].split())
        if not _WORDS.fullmatch(value):
            raise _ParseFailure('unsupported')
        return 'text', value
    if re.fullmatch(r'[A-Z][a-z]+(?: [A-Z][a-z]+){0,3}|\([A-Z]\)', text):
        return 'text', text
    if text.startswith(r'\$'):
        return 'quantity', 'USD', 1, _term(text[2:])
    if percent := _PERCENT.search(text):
        return 'scalar', sym.key(sym.scale(sym.Arithmetic(text[:percent.start()]).term(), Fraction(1, 100)))
    if degree := _DEGREE.search(text):
        return 'quantity', 'degree', 1, _term(text[:degree.start()])
    if unit := _UNIT_TAIL.search(text):
        name = ' '.join(unit[1].lower().split())
        if name not in _UNITS:
            raise _ParseFailure('unsupported')
        dimension, default = _UNITS[name]
        exponent = unit[2] or unit[3]
        if exponent and default != 1:
            raise _ParseFailure('ambiguous')
        return 'quantity', dimension, int(exponent) if exponent else default, _term(text[:unit.start()].strip())
    if re.match(r'\\cot(?![A-Za-z])', text):
        return 'cot', sym.key(sym.Arithmetic(text[len(r'\cot'):]).argument())
    if '=' in text:
        items = _parts(text, '=')
        if len(items) != 2:
            raise _ParseFailure('ambiguous')
        return _equation(*items)
    # Parse valid grouped numerals as scalar before considering a loose comma-separated list.
    enumeration = kind == SOLUTION_SET
    if ',' in text and (enumeration or not re.fullmatch(r'[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?', text)):
        if enumeration and re.search(r'[0-9],0[0-9]{2}(?![0-9])', text):
            raise _ParseFailure('ambiguous')
        items = _parts(text, ',', grouping=not (enumeration and declared))
        if len(items) > 1:
            values = tuple(map(_scalar, items))
            if enumeration and len(set(values)) == len(values):
                return 'set', frozenset(values)
            return 'list', values
    return _scalar(text)


def answer_kind(question):
    """Expected-answer kind stated by the frozen question itself, never inferred from any answer.

    Conflicting statements leave the kind undeclared, so ordered semantics are kept,
    and an explicit order request always keeps them.
    """
    if _ORDER_REQUEST.search(question):
        return None
    kinds = {kind for kind, request in ((SOLUTION_SET, _ENUMERATION), (SOLUTION_SET, _ROOT_REQUEST),
                                        (INTERVAL, _INTERVAL_REQUEST)) if request.search(question)}
    return kinds.pop() if len(kinds) == 1 else None


def _unresolved(predicted, expected):
    kinds = {predicted[0], expected[0]}
    # cot is kept as an unevaluated symbol: only an identical form is decidable, since a number
    # or another argument may still equal it, as cot(pi/4) = 1 = cot(5pi/4).
    if 'cot' in kinds and predicted != expected:
        return True
    if kinds in ({'equation', 'scalar'}, {'intervals', 'membership'}):
        return True
    pair = predicted if predicted[0] == 'ordered' else expected
    return pair[0] == 'ordered' and len(pair[1]) == 2 and bool(kinds & {'intervals', 'membership'})


def score_math(prediction, gold, *, answer_kind=None):
    """Compare exact values in admitted domains; unknown syntax does not score.

    A bare comma enumeration is a solution set only when the frozen question declares one
    or the gold is itself an explicit set; otherwise it remains an ordered sequence.
    Only a declared set splits a comma before three digits (-2,100 is {-2, 100}); against an explicit set
    gold alone that comma is ambiguous, and a leading-zero item such as 1,000 or 1,050 is ambiguous in any set.
    A parenthesized pair or membership is an interval only when the question requests interval notation;
    a finite set contradicts that request and fails closed instead of changing either meaning.
    An equation compared with an untyped scalar is unsupported: x = 5 is neither confirmed nor refuted by 5.
    Without that request, an interval or membership compared with an untyped open pair, or with each other,
    is unsupported: (0, 2) may be a point or an interval, and x \\in [0, 2] names a variable [0, 2] lacks.
    An equation is normalized only by an exactly invertible single-term coefficient; otherwise it is unsupported.
    """
    if answer_kind not in (None, SOLUTION_SET, INTERVAL):
        raise ValueError('unknown expected answer kind')
    gold_status, expected = _parse(gold, lambda text: _answer(text, answer_kind), gsm_gold=True)
    declared = answer_kind is not None
    if answer_kind is None and gold_status == 'ok' and expected[0] == 'set':
        answer_kind = SOLUTION_SET
    prediction_status, predicted = _parse(prediction, lambda text: _answer(text, answer_kind, declared=declared))
    if prediction_status == gold_status == 'ok' and _unresolved(predicted, expected):
        prediction_status = 'unsupported'
    return Score(prediction_status == gold_status == 'ok' and predicted == expected, prediction_status, gold_status)

