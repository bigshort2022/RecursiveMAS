#!/usr/bin/env python3
"""Generate a versioned Itô Set: templated Itô-calculus problems with numeric answers.

Run from the repository root (sympy and numpy are dev-time dependencies of this
script only)::

    uv run --no-project --python 3.12 --with sympy==1.14.0 --with numpy==2.5.2 \\
        python scripts/generate_ito_set.py --seed 20261129 --n 500

The output (default ``inference/dataset/ito_v1.json``) is never overwritten:
regenerating the set means a new version (``--out .../ito_v2.json``). The file
holds ``{"header": ..., "problems": [...]}``; each problem has ``id``,
``family``, ``question``, ``answer`` (a decimal string) and ``answer_exact``
(the sympy expression, for auditing).

Families (``FAMILIES`` order). Family sizes: every family gets ``n // 6``
problems and the first ``n % 6`` families get one more (n=500: 84, 84, 83, 83,
83, 83).

1. ``ito_lemma``: drift ``a(w)`` or diffusion coefficient ``b(w)`` of
   ``d f(W_t) = a(W_t) dt + b(W_t) dW_t``. MC: with ``Z ~ N(0,1)`` and
   ``h = FD_H``, the drift is the generator
   ``E[f(w + sqrt(h) Z) + f(w - sqrt(h) Z) - 2 f(w)] / (2h) = f''(w)/2 + f''''(w) h/8 + O(h^2)``
   and the diffusion coefficient the covariation with the increment
   ``E[(f(w + sqrt(h) Z) - f(w - sqrt(h) Z)) Z] / (2 sqrt(h)) = f'(w) + f'''(w) h/2 + O(h^2)``.
   Both estimators have O(1) variance as h -> 0; the leading bias term is
   computed exactly and must be at most ``MAX_BIAS_FRACTION`` of the SE.
2. ``bm_moments``: ``E[(W_T + x)^n]`` or ``E[W_s^m W_T^n]`` (s < T) with
   ``(m, n)`` in ``CROSS_POWERS``. Higher cross powers such as (2, 4) are
   excluded: their coefficient of variation (about 7) means a 10^6-path
   estimate can never meet the 0.5% precision bound.
   MC: exact simulation ``W_s ~ N(0, s)``, ``W_T = W_s + N(0, T - s)``.
3. ``ito_isometry``: ``Var(int_0^T f(s) dW_s)`` for deterministic ``f``.
   MC: sample variance of the Euler sum ``sum_i f(m_i) dW_i`` over
   ``EULER_STEPS`` steps (``m_i`` the step midpoints, f deterministic so the
   sum is a Wiener integral approximation), chunked to bound memory.
   Discretisation: the MC targets ``dt sum_i f(m_i)^2``; its distance from the
   exact value is computed and must be at most ``MAX_BIAS_FRACTION`` of the SE.
4. ``gbm``: ``E[X_T]`` or ``Var[X_T]`` for ``dX = mu X dt + sigma X dW``.
   MC: the exact log-normal solution. Variance questions use
   ``sigma^2 T <= 1/2`` so the variance estimate can meet the precision bound.
5. ``ou``: ``E[X_T]`` or ``Var[X_T]`` for ``dX = theta (mu - X) dt + sigma dW``.
   MC: ``OU_STEPS`` compositions of the exact Gaussian one-step transition.
6. ``qv_product``: expected quadratic variation ``E[<X>_T]`` of
   ``X_t = g(t, W_t)``, or product-rule expectations ``E[X_T Y_T]`` (two GBMs
   on the same W), ``E[X_T W_T]`` (GBM times W) and ``E[W_T int_0^T f dW]``.
   MC: realised quadratic variation ``Q_N`` on exact Brownian paths with
   ``N = QV_STEPS`` steps, extrapolated to second order
   ``(8 Q_N - 6 Q_{N/2} + Q_{N/4}) / 3`` (``E[Q_N]`` is a power series in
   ``h = T/N``, so the residual bias is O(N^-3), far below the SE); exact
   log-normal solutions for the GBM products; the midpoint Euler sum (as in
   family 3, with the same computed discretisation bound) for ``E[W_T I_T]``.

Exact answers are computed in sympy (Itô's lemma by differentiation, Gaussian
expectations of polynomial-times-exponential functionals by exponential
tilting, deterministic integrals by ``sympy.integrate``). A drawn problem is
rejected and redrawn when its question duplicates an earlier one, when
``|exact| < 1e-6`` or ``> 1e6``, or when the Monte Carlo check fails:
``|exact - MC| > 4 SE`` (``monte_carlo``), ``SE > 0.5% |exact|``
(``precision``) or the discretisation bias exceeds ``0.1 SE``
(``discretisation``). Rejections per family and reason go into the header.

Determinism: every attempt draws its parameters and its Monte Carlo paths from
``numpy.random.Generator(PCG64(...))`` streams spawned from
``SeedSequence(seed, spawn_key=(family_index, slot, attempt))``, and the file
has no timestamps, so a fixed seed gives byte-identical output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path
from typing import Callable

import numpy as np
import sympy as sp

R = sp.Rational
x, y, t, s = sp.symbols("x y t s", real=True)
u = sp.Symbol("u", positive=True)

ROOT = Path(__file__).resolve().parent.parent
GENERATOR = "scripts/generate_ito_set.py"
DEFAULT_OUT = "inference/dataset/ito_v1.json"
OUT_NAME = re.compile(r"ito_v([1-9][0-9]*)\.json")

FAMILIES = ("ito_lemma", "bm_moments", "ito_isometry", "gbm", "ou", "qv_product")
REJECTION_REASONS = ("duplicate", "magnitude", "monte_carlo", "precision", "discretisation")
PREAMBLE = r"Let $(W_t)_{t \ge 0}$ be a standard Brownian motion with $W_0 = 0$."
INSTRUCTION = (
    "Give your final answer as a decimal number (at least 6 significant figures) "
    "inside \\boxed{}."
)

MC_PATHS = 1_000_000
MAX_Z = 4.0
MAX_SE_FRACTION = 0.005
MAX_BIAS_FRACTION = 0.1
MIN_ABS, MAX_ABS = 1e-6, 1e6
FD_H = 1e-6
EULER_STEPS = 256
QV_STEPS = 256
OU_STEPS = 32
CHUNK_ELEMENTS = 1 << 22
MAX_ATTEMPTS = 1000

# Parameter grids (exact rationals with terminating decimal expansions).
COEFS = (-3, -2, -1, 1, 2, 3)
POS_COEFS = (1, 2, 3)
EXP_RATES = (R(-1), R(-1, 2), R(1, 2), R(1), R(3, 2))
TRIG_RATES = (R(1, 2), R(1), R(3, 2), R(2))
POINTS = (R(-3, 2), R(-1), R(-1, 2), R(1, 2), R(1), R(3, 2), R(2))
MOMENT_TIMES = (R(1, 4), R(1, 2), R(3, 4), R(1), R(3, 2), R(2), R(5, 2), R(3))
SHIFTS = (R(0), R(-2), R(-3, 2), R(-1), R(-1, 2), R(1, 2), R(1), R(3, 2), R(2))
SHIFT_POWERS = (2, 3, 4, 5)
CROSS_POWERS = ((1, 1), (1, 3), (3, 1), (2, 2))
TIMES = (R(1, 2), R(1), R(3, 2), R(2))
ISO_RATES = (R(-1), R(-1, 2), R(1, 2), R(1))
GBM_X0 = (R(1, 2), R(1), R(2), R(3), R(4), R(5), R(10))
GBM_MU = (R(-1, 5), R(-1, 10), R(1, 10), R(1, 5), R(3, 10), R(2, 5), R(1, 2))
GBM_SIGMA = (R(1, 10), R(1, 5), R(3, 10), R(2, 5), R(1, 2), R(3, 5), R(7, 10), R(4, 5))
OU_THETA = (R(1, 4), R(1, 2), R(1), R(3, 2), R(2), R(3))
OU_MU = (R(-1), R(0), R(1, 2), R(1), R(2), R(3))
OU_SIGMA = (R(1, 5), R(2, 5), R(1, 2), R(3, 5), R(4, 5), R(1), R(3, 2))
OU_X0 = (R(-2), R(-1), R(0), R(1, 2), R(1), R(2), R(3), R(5))
OU_TIMES = (R(1, 4), R(1, 2), R(1), R(3, 2), R(2))
QV_RATES = (R(-1, 2), R(1, 2))
PAIR_X0 = (R(1), R(2), R(3))
PAIR_SIGMA = (R(1, 10), R(1, 5), R(3, 10), R(2, 5), R(1, 2))
CROSS_SIGMA = (R(2, 5), R(1, 2), R(3, 5), R(7, 10), R(4, 5))


@dataclass(frozen=True)
class MCResult:
    """A Monte Carlo estimate, its standard error and a discretisation-bias bound."""

    mean: float
    se: float
    bias: float = 0.0


Estimator = Callable[[np.random.Generator, int], MCResult]


@dataclass(frozen=True)
class Problem:
    family: str
    question: str
    exact: sp.Expr
    estimate: Estimator


# ---------------------------------------------------------------- formatting


def dec(value) -> str:
    """Exact decimal text of a rational with a terminating expansion."""
    value = sp.Rational(value)
    p, q = int(value.p), int(value.q)
    rest = q
    for prime in (2, 5):
        while rest % prime == 0:
            rest //= prime
    if rest != 1:
        raise ValueError(f"{value} has no terminating decimal expansion")
    with localcontext() as ctx:
        ctx.prec = 50
        text = format((Decimal(p) / Decimal(q)).normalize(), "f")
    return text


def format_answer(expr) -> str:
    """The value of ``expr`` to 15 significant digits as a normalised decimal string.

    Fixed-point unless ``|value| < 1e-4`` or ``>= 1e6``, then ``<mantissa>e<exp>``.
    """
    exact = Decimal(str(sp.N(expr, 30)))
    with localcontext() as ctx:
        ctx.prec = 15
        ctx.rounding = ROUND_HALF_EVEN
        rounded = +exact
    if rounded == 0 or not rounded.is_finite():
        raise ValueError(f"cannot format {expr}")
    if abs(rounded) < Decimal("1e-4") or abs(rounded) >= Decimal("1e6"):
        sign, digits, _ = rounded.normalize().as_tuple()
        text = "".join(map(str, digits))
        mantissa = text[0] + ("." + text[1:] if len(text) > 1 else "")
        return f"{'-' if sign else ''}{mantissa}e{rounded.adjusted()}"
    return format(rounded.normalize(), "f")


def latex(expr) -> str:
    return sp.latex(expr)


def ask(*sentences: str) -> str:
    return " ".join((PREAMBLE, *sentences, INSTRUCTION))


def _power(base: str, exponent: int) -> str:
    """LaTeX ``base^{exponent}``, or just ``base`` for exponent 1."""
    return base if exponent == 1 else f"{base}^{{{exponent}}}"


# ------------------------------------------------------------ exact helpers


def _double_factorial(k: int) -> int:
    return math.prod(range(k, 0, -2)) if k > 0 else 1


def gaussian_moment(power: int, variance) -> sp.Expr:
    """E[Z^power] for Z ~ N(0, variance)."""
    if power % 2:
        return sp.Integer(0)
    return _double_factorial(power - 1) * variance ** (power // 2)


def gaussian_expectation(expr, z: sp.Symbol, variance) -> sp.Expr:
    """E[expr] for z ~ N(0, variance), expr a sum of ``c * z**p * exp(k*z)`` terms.

    Uses exponential tilting: ``E[z^p e^{kz}] = e^{k^2 v/2} E[Y^p]`` with
    ``Y ~ N(k v, v)``, expanded binomially into central Gaussian moments.
    """
    total = sp.Integer(0)
    for term in sp.Add.make_args(sp.expand(expr)):
        coeff, dependent = term.as_independent(z, as_Add=False)
        power, rate = 0, sp.Integer(0)
        for factor in sp.Mul.make_args(dependent):
            if factor == 1:
                continue
            base, exponent = factor.as_base_exp()
            if base == z and exponent.is_Integer and exponent >= 0:
                power += int(exponent)
                continue
            if base is sp.E:
                poly = sp.Poly(exponent, z)
                if poly.degree() <= 1:
                    rate += poly.coeff_monomial(z)
                    coeff *= sp.exp(poly.coeff_monomial(1))
                    continue
            raise ValueError(f"unsupported factor {factor} in {term}")
        mean = rate * variance
        tilted = sum(
            sp.binomial(power, j) * mean ** (power - j) * gaussian_moment(j, variance)
            for j in range(power + 1)
        )
        total += coeff * sp.exp(rate**2 * variance / 2) * tilted
    return total


# -------------------------------------------------------------- MC helpers


def _mean_result(samples: np.ndarray, bias: float = 0.0) -> MCResult:
    return MCResult(
        float(samples.mean()),
        float(samples.std(ddof=1) / math.sqrt(samples.size)),
        bias,
    )


def _variance_result(samples: np.ndarray, bias: float = 0.0) -> MCResult:
    squares = (samples - samples.mean()) ** 2
    return MCResult(
        float(squares.sum() / (samples.size - 1)),
        float(squares.std(ddof=1) / math.sqrt(samples.size)),
        bias,
    )


def _chunks(paths: int, steps: int):
    size = max(1, CHUNK_ELEMENTS // steps)
    start = 0
    while start < paths:
        stop = min(paths, start + size)
        yield start, stop
        start = stop


def _numeric(fn, grid: np.ndarray) -> np.ndarray:
    return np.broadcast_to(np.asarray(fn(grid), dtype=float), grid.shape)


def _euler_sums(f: sp.Expr, horizon, rng: np.random.Generator, paths: int):
    """Midpoint Euler sums ``sum_i f(m_i) dW_i`` and ``W_T`` on ``paths`` paths.

    Also returns ``f(m_i)`` and ``dt`` for the discretised exact values.
    """
    dt = float(horizon) / EULER_STEPS
    midpoints = (np.arange(EULER_STEPS) + 0.5) * dt
    values = _numeric(sp.lambdify(s, f, "numpy"), midpoints)
    weights = values * math.sqrt(dt)
    integral = np.empty(paths)
    endpoint = np.empty(paths)
    for start, stop in _chunks(paths, EULER_STEPS):
        normals = rng.standard_normal((stop - start, EULER_STEPS))
        integral[start:stop] = (normals * weights).sum(axis=1)
        endpoint[start:stop] = normals.sum(axis=1) * math.sqrt(dt)
    return integral, endpoint, values, dt


def mc_rejection(claimed: float, mc: MCResult) -> str | None:
    """The reason a claimed exact value fails the Monte Carlo check, or None."""
    if not abs(claimed - mc.mean) <= MAX_Z * mc.se:
        return "monte_carlo"
    if mc.se > MAX_SE_FRACTION * abs(claimed):
        return "precision"
    if mc.bias > MAX_BIAS_FRACTION * mc.se:
        return "discretisation"
    return None


# ------------------------------------------------------ family 1: Itô lemma


def ito_lemma_problem(f: sp.Expr, w, kind: str) -> Problem:
    """Drift (``kind='drift'``) or diffusion coefficient of ``d f(W_t)`` at ``W_t = w``."""
    w = sp.Rational(w)
    if kind == "drift":
        exact = sp.diff(f, x, 2).subs(x, w) / 2
        bias = abs(float(sp.diff(f, x, 4).subs(x, w))) * FD_H / 8
        target = r"the drift coefficient $a(w)$"
    elif kind == "diffusion":
        exact = sp.diff(f, x).subs(x, w)
        bias = abs(float(sp.diff(f, x, 3).subs(x, w))) * FD_H / 2
        target = r"the diffusion coefficient $b(w)$ (the coefficient of $dW_t$)"
    else:
        raise ValueError(kind)
    question = ask(
        f"Let $X_t = f(W_t)$ with $f(x) = {latex(f)}$.",
        r"By Itô's lemma, $dX_t = a(W_t)\,dt + b(W_t)\,dW_t$.",
        f"Compute {target} at $w = {dec(w)}$.",
    )
    f_np = sp.lambdify(x, f, "numpy")
    w0 = float(w)

    def estimate(rng: np.random.Generator, paths: int) -> MCResult:
        normals = rng.standard_normal(paths)
        step = math.sqrt(FD_H) * normals
        if kind == "drift":
            samples = (f_np(w0 + step) + f_np(w0 - step) - 2 * f_np(w0)) / (2 * FD_H)
        else:
            samples = (f_np(w0 + step) - f_np(w0 - step)) * normals / (2 * math.sqrt(FD_H))
        return _mean_result(samples, bias)

    return Problem("ito_lemma", question, exact, estimate)


def _pick(rng: np.random.Generator, options):
    return options[int(rng.integers(len(options)))]


def draw_ito_lemma(rng: np.random.Generator) -> Problem:
    a, b = _pick(rng, COEFS), _pick(rng, COEFS)
    power = _pick(rng, (3, 4, 5))
    rate, trig = _pick(rng, EXP_RATES), _pick(rng, TRIG_RATES)
    templates = (
        a * x**power,
        a * x**3 + b * x**2,
        a * x**4 + b * x,
        a * sp.exp(rate * x),
        a * x * sp.exp(rate * x),
        a * sp.sin(trig * x),
        a * sp.cos(trig * x),
    )
    f = _pick(rng, templates)
    return ito_lemma_problem(f, _pick(rng, POINTS), _pick(rng, ("drift", "diffusion")))


# ------------------------------------------------- family 2: BM moments


def bm_shift_moment_problem(shift, power: int, horizon) -> Problem:
    """``E[(W_T + shift)^power]``."""
    shift, horizon = sp.Rational(shift), sp.Rational(horizon)
    exact = gaussian_expectation((x + shift) ** power, x, horizon)
    if shift == 0:
        target = rf"\mathbb{{E}}\left[{_power('W_T', power)}\right]"
    else:
        sign = "+" if shift > 0 else "-"
        base = f"(W_T {sign} {dec(abs(shift))})"
        target = rf"\mathbb{{E}}\left[{_power(base, power)}\right]"
    question = ask(f"Compute ${target}$ for $T = {dec(horizon)}$.")
    shift0, sd = float(shift), math.sqrt(float(horizon))

    def estimate(rng: np.random.Generator, paths: int) -> MCResult:
        return _mean_result((sd * rng.standard_normal(paths) + shift0) ** power)

    return Problem("bm_moments", question, exact, estimate)


def bm_cross_moment_problem(early_power: int, late_power: int, early, horizon) -> Problem:
    """``E[W_s^m W_T^n]`` for ``0 < s < T``."""
    early, horizon = sp.Rational(early), sp.Rational(horizon)
    if not 0 < early < horizon:
        raise ValueError("need 0 < s < T")
    inner = gaussian_expectation(x**early_power * (x + y) ** late_power, y, horizon - early)
    exact = gaussian_expectation(inner, x, early)
    question = ask(
        rf"Compute $\mathbb{{E}}\left[{_power('W_s', early_power)}\, {_power('W_T', late_power)}\right]$"
        f" for $s = {dec(early)}$ and $T = {dec(horizon)}$."
    )
    sd_early = math.sqrt(float(early))
    sd_late = math.sqrt(float(horizon - early))

    def estimate(rng: np.random.Generator, paths: int) -> MCResult:
        w_early = sd_early * rng.standard_normal(paths)
        w_late = w_early + sd_late * rng.standard_normal(paths)
        return _mean_result(w_early**early_power * w_late**late_power)

    return Problem("bm_moments", question, exact, estimate)


def draw_bm_moments(rng: np.random.Generator) -> Problem:
    if _pick(rng, ("shift", "cross")) == "shift":
        return bm_shift_moment_problem(
            _pick(rng, SHIFTS), _pick(rng, SHIFT_POWERS), _pick(rng, MOMENT_TIMES)
        )
    first, second = sorted(
        (_pick(rng, MOMENT_TIMES), _pick(rng, MOMENT_TIMES[1:])), key=float
    )
    if first == second:
        first = MOMENT_TIMES[MOMENT_TIMES.index(second) - 1]
    early_power, late_power = _pick(rng, CROSS_POWERS)
    return bm_cross_moment_problem(early_power, late_power, first, second)


# ---------------------------------------------- family 3: Itô isometry


def _euler_variance_estimator(f: sp.Expr, horizon, exact_value: float) -> Estimator:
    def estimate(rng: np.random.Generator, paths: int) -> MCResult:
        integral, _, values, dt = _euler_sums(f, horizon, rng, paths)
        discretised = float(dt * (values**2).sum())
        return _variance_result(integral, abs(discretised - exact_value))

    return estimate


def ito_isometry_problem(f: sp.Expr, horizon) -> Problem:
    """``Var(int_0^T f(s) dW_s)`` for deterministic ``f``."""
    horizon = sp.Rational(horizon)
    exact = sp.integrate(f**2, (s, 0, horizon))
    question = ask(
        f"Let $f(s) = {latex(f)}$ and let $I = \\int_0^{{T}} f(s)\\,dW_s$ be the Itô integral.",
        rf"Compute $\operatorname{{Var}}(I)$ for $T = {dec(horizon)}$.",
    )
    estimate = _euler_variance_estimator(f, horizon, float(exact))
    return Problem("ito_isometry", question, exact, estimate)


def draw_ito_isometry(rng: np.random.Generator) -> Problem:
    a, b = _pick(rng, COEFS), _pick(rng, COEFS)
    rate, trig = _pick(rng, ISO_RATES), _pick(rng, TRIG_RATES)
    templates = (
        a * s + b,
        a * s**2 + b,
        a * sp.exp(rate * s),
        a + b * sp.exp(rate * s),
        a * s * sp.exp(rate * s),
        a * sp.cos(trig * s),
    )
    return ito_isometry_problem(_pick(rng, templates), _pick(rng, TIMES))


# --------------------------------------------------------- family 4: GBM


def _gbm_solution(x0, mu, sigma, horizon, z: sp.Symbol) -> sp.Expr:
    return x0 * sp.exp((mu - sigma**2 / 2) * horizon + sigma * z)


def _gbm_sde(name: str, index: str = "") -> str:
    """Text "dX_t = mu X_t dt + sigma X_t dW_t with X_0 = x_0" (parameters subscripted)."""
    mu, sigma, start = (rf"\mu{index}", rf"\sigma{index}", f"{name.lower()}_0")
    return (
        f"$d{name}_t = {mu} {name}_t\\,dt + {sigma} {name}_t\\,dW_t$ with ${name}_0 = {start}$"
    )


def gbm_problem(x0, mu, sigma, horizon, kind: str) -> Problem:
    """``E[X_T]`` (``kind='mean'``) or ``Var[X_T]`` of a geometric Brownian motion."""
    x0, mu, sigma, horizon = map(sp.Rational, (x0, mu, sigma, horizon))
    solution = _gbm_solution(x0, mu, sigma, horizon, x)
    mean = gaussian_expectation(solution, x, horizon)
    if kind == "mean":
        exact, target = mean, r"\mathbb{E}[X_T]"
    elif kind == "variance":
        exact = gaussian_expectation(solution**2, x, horizon) - mean**2
        target = r"\operatorname{Var}[X_T]"
    else:
        raise ValueError(kind)
    question = ask(
        f"Let $X$ solve {_gbm_sde('X')},",
        f"where $\\mu = {dec(mu)}$, $\\sigma = {dec(sigma)}$ and $x_0 = {dec(x0)}$.",
        f"Compute ${target}$ for $T = {dec(horizon)}$.",
    )
    drift = float((mu - sigma**2 / 2) * horizon)
    vol, start = float(sigma * sp.sqrt(horizon)), float(x0)

    def estimate(rng: np.random.Generator, paths: int) -> MCResult:
        samples = start * np.exp(drift + vol * rng.standard_normal(paths))
        return _mean_result(samples) if kind == "mean" else _variance_result(samples)

    return Problem("gbm", question, exact, estimate)


def draw_gbm(rng: np.random.Generator) -> Problem:
    x0, mu, horizon = _pick(rng, GBM_X0), _pick(rng, GBM_MU), _pick(rng, TIMES)
    kind = _pick(rng, ("mean", "variance"))
    sigmas = GBM_SIGMA
    if kind == "variance":
        sigmas = tuple(sig for sig in GBM_SIGMA if sig**2 * horizon <= R(1, 2))
    return gbm_problem(x0, mu, _pick(rng, sigmas), horizon, kind)


# ---------------------------------------------------------- family 5: OU


def ou_problem(x0, theta, mu, sigma, horizon, kind: str) -> Problem:
    """``E[X_T]`` or ``Var[X_T]`` of an Ornstein-Uhlenbeck process."""
    x0, theta, mu, sigma, horizon = map(sp.Rational, (x0, theta, mu, sigma, horizon))
    # X_T = x0 e^{-θT} + μ(1 - e^{-θT}) + σ ∫_0^T e^{-θ(T-u)} dW_u
    if kind == "mean":
        exact = x0 * sp.exp(-theta * horizon) + mu * (1 - sp.exp(-theta * horizon))
        target = r"\mathbb{E}[X_T]"
    elif kind == "variance":
        exact = sp.integrate((sigma * sp.exp(-theta * (horizon - u))) ** 2, (u, 0, horizon))
        target = r"\operatorname{Var}[X_T]"
    else:
        raise ValueError(kind)
    question = ask(
        r"Let $X$ solve $dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t$ with $X_0 = x_0$,",
        f"where $\\theta = {dec(theta)}$, $\\mu = {dec(mu)}$, $\\sigma = {dec(sigma)}$"
        f" and $x_0 = {dec(x0)}$.",
        f"Compute ${target}$ for $T = {dec(horizon)}$.",
    )
    step = float(horizon) / OU_STEPS
    decay = math.exp(-float(theta) * step)
    level = float(mu) * (1 - decay)
    noise = float(sigma) * math.sqrt((1 - decay**2) / (2 * float(theta)))
    start = float(x0)

    def estimate(rng: np.random.Generator, paths: int) -> MCResult:
        values = np.full(paths, start)
        for _ in range(OU_STEPS):
            values = decay * values + level + noise * rng.standard_normal(paths)
        return _mean_result(values) if kind == "mean" else _variance_result(values)

    return Problem("ou", question, exact, estimate)


def draw_ou(rng: np.random.Generator) -> Problem:
    return ou_problem(
        _pick(rng, OU_X0),
        _pick(rng, OU_THETA),
        _pick(rng, OU_MU),
        _pick(rng, OU_SIGMA),
        _pick(rng, OU_TIMES),
        _pick(rng, ("mean", "variance")),
    )


# ---------------------------------- family 6: quadratic variation, products


def quadratic_variation_problem(g: sp.Expr, horizon) -> Problem:
    """``E[<X>_T]`` for ``X_t = g(t, W_t)``: ``int_0^T E[g_x(u, W_u)^2] du``."""
    horizon = sp.Rational(horizon)
    slope = sp.diff(g, x).subs(t, u)
    exact = sp.integrate(gaussian_expectation(slope**2, x, u), (u, 0, horizon))
    if t in g.free_symbols:
        definition = f"Let $X_t = g(t, W_t)$ with $g(t, x) = {latex(g)}$,"
    else:
        definition = f"Let $X_t = g(W_t)$ with $g(x) = {latex(g)}$,"
    question = ask(
        definition,
        r"and let $\langle X \rangle_T$ be the quadratic variation of $X$ on $[0, T]$.",
        rf"Compute $\mathbb{{E}}\left[\langle X \rangle_T\right]$ for $T = {dec(horizon)}$.",
    )
    g_np = sp.lambdify((t, x), g, "numpy")

    def estimate(rng: np.random.Generator, paths: int) -> MCResult:
        dt = float(horizon) / QV_STEPS
        times = np.arange(QV_STEPS + 1) * dt
        samples = np.empty(paths)
        for start, stop in _chunks(paths, QV_STEPS):
            walk = np.zeros((stop - start, QV_STEPS + 1))
            np.cumsum(
                rng.standard_normal((stop - start, QV_STEPS)) * math.sqrt(dt),
                axis=1,
                out=walk[:, 1:],
            )
            values = np.broadcast_to(np.asarray(g_np(times, walk), dtype=float), walk.shape)
            realised = [
                (np.diff(values[:, ::stride], axis=1) ** 2).sum(axis=1) for stride in (1, 2, 4)
            ]
            samples[start:stop] = (8 * realised[0] - 6 * realised[1] + realised[2]) / 3
        return _mean_result(samples)

    return Problem("qv_product", question, exact, estimate)


def gbm_pair_product_problem(x0, mu1, sigma1, y0, mu2, sigma2, horizon) -> Problem:
    """``E[X_T Y_T]`` for two GBMs driven by the same Brownian motion."""
    x0, mu1, sigma1, y0, mu2, sigma2, horizon = map(
        sp.Rational, (x0, mu1, sigma1, y0, mu2, sigma2, horizon)
    )
    product = _gbm_solution(x0, mu1, sigma1, horizon, x) * _gbm_solution(
        y0, mu2, sigma2, horizon, x
    )
    exact = gaussian_expectation(product, x, horizon)
    question = ask(
        f"Let $X$ solve {_gbm_sde('X', '_1')} and",
        f"$Y$ solve {_gbm_sde('Y', '_2')}, driven by the same $W$,",
        f"where $\\mu_1 = {dec(mu1)}$, $\\sigma_1 = {dec(sigma1)}$, $x_0 = {dec(x0)}$,",
        f"$\\mu_2 = {dec(mu2)}$, $\\sigma_2 = {dec(sigma2)}$ and $y_0 = {dec(y0)}$.",
        f"Compute $\\mathbb{{E}}[X_T Y_T]$ for $T = {dec(horizon)}$.",
    )
    parts = [
        (float(start), float((mu - sig**2 / 2) * horizon), float(sig))
        for start, mu, sig in ((x0, mu1, sigma1), (y0, mu2, sigma2))
    ]
    sd = math.sqrt(float(horizon))

    def estimate(rng: np.random.Generator, paths: int) -> MCResult:
        walk = sd * rng.standard_normal(paths)
        samples = np.ones(paths)
        for start, drift, vol in parts:
            samples *= start * np.exp(drift + vol * walk)
        return _mean_result(samples)

    return Problem("qv_product", question, exact, estimate)


def gbm_brownian_product_problem(x0, mu, sigma, horizon) -> Problem:
    """``E[X_T W_T]`` for a GBM ``X`` driven by ``W``."""
    x0, mu, sigma, horizon = map(sp.Rational, (x0, mu, sigma, horizon))
    exact = gaussian_expectation(_gbm_solution(x0, mu, sigma, horizon, x) * x, x, horizon)
    question = ask(
        f"Let $X$ solve {_gbm_sde('X')},",
        f"where $\\mu = {dec(mu)}$, $\\sigma = {dec(sigma)}$ and $x_0 = {dec(x0)}$.",
        f"Compute $\\mathbb{{E}}[X_T W_T]$ for $T = {dec(horizon)}$.",
    )
    drift = float((mu - sigma**2 / 2) * horizon)
    vol, start, sd = float(sigma), float(x0), math.sqrt(float(horizon))

    def estimate(rng: np.random.Generator, paths: int) -> MCResult:
        walk = sd * rng.standard_normal(paths)
        return _mean_result(start * np.exp(drift + vol * walk) * walk)

    return Problem("qv_product", question, exact, estimate)


def brownian_integral_product_problem(f: sp.Expr, horizon) -> Problem:
    """``E[W_T int_0^T f(s) dW_s]`` for deterministic ``f``."""
    horizon = sp.Rational(horizon)
    exact = sp.integrate(f, (s, 0, horizon))
    question = ask(
        f"Let $f(s) = {latex(f)}$ and let $I_T = \\int_0^{{T}} f(s)\\,dW_s$ be the Itô integral.",
        rf"Compute $\mathbb{{E}}[W_T\, I_T]$ for $T = {dec(horizon)}$.",
    )
    exact_value = float(exact)

    def estimate(rng: np.random.Generator, paths: int) -> MCResult:
        integral, endpoint, values, dt = _euler_sums(f, horizon, rng, paths)
        discretised = float(dt * values.sum())
        return _mean_result(integral * endpoint, abs(discretised - exact_value))

    return Problem("qv_product", question, exact, estimate)


def draw_qv_product(rng: np.random.Generator) -> Problem:
    kind = _pick(rng, ("quadratic_variation", "gbm_pair", "gbm_brownian", "integral"))
    horizon = _pick(rng, TIMES)
    if kind == "quadratic_variation":
        a, b = _pick(rng, COEFS), _pick(rng, COEFS)
        rate, time_rate = _pick(rng, QV_RATES), _pick(rng, ISO_RATES)
        templates = (
            a * x**2,
            a * x**3,
            a * x**2 + b * x,
            a * t * x,
            a * t * x**2,
            a * sp.exp(rate * x),
            a * sp.exp(time_rate * t) * x,
        )
        return quadratic_variation_problem(_pick(rng, templates), horizon)
    if kind == "gbm_pair":
        return gbm_pair_product_problem(
            _pick(rng, PAIR_X0),
            _pick(rng, GBM_MU),
            _pick(rng, PAIR_SIGMA),
            _pick(rng, PAIR_X0),
            _pick(rng, GBM_MU),
            _pick(rng, PAIR_SIGMA),
            horizon,
        )
    if kind == "gbm_brownian":
        return gbm_brownian_product_problem(
            _pick(rng, GBM_X0), _pick(rng, GBM_MU), _pick(rng, CROSS_SIGMA), horizon
        )
    a, b, rate = _pick(rng, POS_COEFS), _pick(rng, POS_COEFS), _pick(rng, ISO_RATES)
    templates = (a * s + b, a * s**2 + b, a * sp.exp(rate * s), a + b * sp.exp(rate * s))
    return brownian_integral_product_problem(_pick(rng, templates), horizon)


DRAWERS: dict[str, Callable[[np.random.Generator], Problem]] = {
    "ito_lemma": draw_ito_lemma,
    "bm_moments": draw_bm_moments,
    "ito_isometry": draw_ito_isometry,
    "gbm": draw_gbm,
    "ou": draw_ou,
    "qv_product": draw_qv_product,
}


# -------------------------------------------------------------- generation


def family_sizes(n: int) -> list[int]:
    base, extra = divmod(n, len(FAMILIES))
    return [base + (1 if index < extra else 0) for index in range(len(FAMILIES))]


def _streams(seed: int, family_index: int, slot: int, attempt: int):
    sequence = np.random.SeedSequence(seed, spawn_key=(family_index, slot, attempt))
    params, paths = sequence.spawn(2)
    return np.random.Generator(np.random.PCG64(params)), np.random.Generator(np.random.PCG64(paths))


def generate(seed: int, n: int, mc_paths: int, log=None) -> dict:
    """Problems and header fields (without file/version metadata) for ``seed`` and ``n``."""
    problems: list[dict] = []
    seen: set[str] = set()
    rejections = {family: dict.fromkeys(REJECTION_REASONS, 0) for family in FAMILIES}
    for family_index, (family, size) in enumerate(zip(FAMILIES, family_sizes(n))):
        started = time.monotonic()
        draw = DRAWERS[family]
        for slot in range(size):
            for attempt in range(MAX_ATTEMPTS):
                param_rng, path_rng = _streams(seed, family_index, slot, attempt)
                problem = draw(param_rng)
                value = float(sp.N(problem.exact, 30))
                if problem.question in seen:
                    reason = "duplicate"
                elif not MIN_ABS <= abs(value) <= MAX_ABS:
                    reason = "magnitude"
                else:
                    reason = mc_rejection(value, problem.estimate(path_rng, mc_paths))
                if reason is None:
                    break
                rejections[family][reason] += 1
            else:
                raise RuntimeError(f"no acceptable {family} problem for slot {slot}")
            seen.add(problem.question)
            problems.append(
                {
                    "id": f"ito-{family}-{slot:03d}",
                    "family": family,
                    "question": problem.question,
                    "answer": format_answer(problem.exact),
                    "answer_exact": str(problem.exact),
                }
            )
        if log is not None:
            log(
                f"{family}: {size} problems in {time.monotonic() - started:.1f} s,"
                f" rejections {rejections[family]}"
            )
    return {
        "families": dict(zip(FAMILIES, family_sizes(n))),
        "problems": problems,
        "rejections": rejections,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n", type=int, required=True, help="number of problems")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / DEFAULT_OUT,
        help=f"output file named ito_v<N>.json (default {DEFAULT_OUT}); never overwritten",
    )
    parser.add_argument("--mc-paths", type=int, default=MC_PATHS)
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be positive")
    if args.mc_paths < 2:
        parser.error("--mc-paths must be at least 2")
    match = OUT_NAME.fullmatch(args.out.name)
    if match is None:
        parser.error("--out must be named ito_v<N>.json")
    if args.out.exists():
        print(
            f"refusing to overwrite {args.out}: regenerating the Itô Set means a new"
            " version (--out .../ito_v<N+1>.json)",
            file=sys.stderr,
        )
        return 1

    started = time.monotonic()
    result = generate(args.seed, args.n, args.mc_paths, log=lambda line: print(line, file=sys.stderr))
    header = {
        "schema": 1,
        "name": "ito",
        "version": int(match.group(1)),
        "seed": args.seed,
        "n": args.n,
        "mc_paths": args.mc_paths,
        "generator": GENERATOR,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sympy": sp.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "families": result["families"],
        "rejections": result["rejections"],
    }
    text = json.dumps(
        {"header": header, "problems": result["problems"]},
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(f"wrote {len(result['problems'])} problems to {args.out} in {time.monotonic() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
