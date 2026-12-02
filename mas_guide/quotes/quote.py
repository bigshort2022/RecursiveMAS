"""Quotes: what each GPU Step would cost on the cheapest catalog Offers (information only).

A Quote never rents anything. It is built from three inputs:

- the catalog's Offers (`catalog.load_offers`), with their price date;
- Compute Profiles, `mas_guide/data/compute_profiles.json` (or the file named by the
  `MAS_GUIDE_COMPUTE_PROFILES` environment variable):
  `{"schema": 1, "profiles": {<GPU Step id>: {<canonical GPU id from gpus.py>:
  {"peak_vram_gib": number, "sec_per_sample": number, "measured_at": ISO-8601 string,
  "evidence": string}}}}`, one entry per GPU model the Step was measured on (plan Task 5
  fills it; until then it holds no profiles and every Quote says `no_compute_profile`);
- dense BF16 throughput per GPU model, `mas_guide/data/gpu_throughput.json`, used to scale
  a measured runtime to a model that was not measured.

An Offer is eligible when its GPU supports BF16 (training runs in bfloat16), its runtime can
be estimated (the model was measured, or it and a measured model have throughput figures),
and `VRAM_HEADROOM` times the largest peak measured for the Step fits in the usable part
(`USABLE_VRAM_FRACTION`) of the GPU's marketed memory.
Money is Decimal throughout and leaves as strings: costs with 2 decimals, hourly prices at
the catalog's own precision.
"""

import json
import os
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from ..errors import StateError
from ..variants import sequential_light as sl
from . import catalog as catalog_source
from . import gpus

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROFILES_PATH = DATA_DIR / "compute_profiles.json"
THROUGHPUT_PATH = DATA_DIR / "gpu_throughput.json"
PROFILES_ENV = "MAS_GUIDE_COMPUTE_PROFILES"

DISCLAIMER = "information only; prices and availability are set by the provider at rental time"
VRAM_HEADROOM = Decimal("1.1")
# Share of a GPU's marketed memory (gpus.py) a training process can allocate: ECC and driver
# reservations take up to ~6% (an L40S, 48 GB, has about 45 GiB usable with ECC on).
USABLE_VRAM_FRACTION = Decimal("0.94")
TOP = 5
GPU_STEPS = tuple(step for step in sl.STEP_IDS if sl.STEPS[step].host_role == "gpu")
# Outer training cannot resume; inner `--load_dir` restores the adapter weights.
RESTART_RISK = {
    **{step: "restart re-trains from weights" for step in GPU_STEPS if step != "outer"},
    "outer": "restart begins from zero",
}
EXCLUSION_REASONS = ("vram", "no_bf16", "no_throughput")
NO_PROFILE_MESSAGE = (
    "{step} has no Compute Profile yet, so its hardware requirement and runtime are unknown "
    "and no cost is estimated; measure Compute Profiles first (plan Task 5)"
)

_CENT = Decimal("0.01")
_PROFILE_KEYS = {"peak_vram_gib", "sec_per_sample", "measured_at", "evidence"}
_THROUGHPUT_KEYS = {"bf16_supported", "dense_bf16_tflops", "source", "note"}


@dataclass(frozen=True)
class Profile:
    peak_vram_gib: Decimal
    sec_per_sample: Decimal
    measured_at: str
    evidence: str


@dataclass(frozen=True)
class Throughput:
    bf16_supported: bool
    dense_bf16_tflops: Decimal | None
    unverified: bool


def catalog_dir(state_path):
    """The catalog cache sits next to the state file."""
    return Path(state_path).parent / "catalog"


def profiles_path():
    override = os.environ.get(PROFILES_ENV)
    return Path(override) if override else PROFILES_PATH


def load_profiles(path=None):
    """{GPU Step id: {canonical GPU id: Profile}} from `path` (default: `profiles_path()`)."""
    path = profiles_path() if path is None else Path(path)
    return parse_profiles(_read_json(path, "invalid_compute_profiles"), path)


def load_throughput(path=THROUGHPUT_PATH):
    """{canonical GPU id: Throughput} from `path`."""
    return parse_throughput(_read_json(path, "invalid_gpu_throughput"), path)


def parse_profiles(data, where):
    def bad(message):
        raise StateError("invalid_compute_profiles", f"{where}: {message}")

    _top_level(data, {"schema", "profiles"}, bad)
    if not isinstance(data["profiles"], dict):
        bad("profiles must be an object")
    parsed = {}
    for step, by_gpu in data["profiles"].items():
        if step not in GPU_STEPS:
            bad(f"{step!r} is not a GPU Step ({', '.join(GPU_STEPS)})")
        if not isinstance(by_gpu, dict):
            bad(f"profiles.{step} must be an object")
        parsed[step] = {}
        for gpu, entry in by_gpu.items():
            at = f"profiles.{step}.{gpu}"
            if gpu not in gpus.MODELS:
                bad(f"{at}: {gpu!r} is not a canonical GPU id (mas_guide/quotes/gpus.py)")
            if not isinstance(entry, dict) or set(entry) != _PROFILE_KEYS:
                bad(f"{at} must be an object with exactly {', '.join(sorted(_PROFILE_KEYS))}")
            peak = _positive(entry["peak_vram_gib"], f"{at}.peak_vram_gib", bad)
            if peak > gpus.MODELS[gpu].vram_gib:
                bad(f"{at}.peak_vram_gib {peak} exceeds the card's {gpus.MODELS[gpu].vram_gib} GB")
            measured_at = entry["measured_at"]
            try:
                moment = datetime.fromisoformat(measured_at)
            except (TypeError, ValueError):
                moment = None
            if moment is None or moment.tzinfo is None:
                bad(f"{at}.measured_at must be an ISO-8601 time with a UTC offset")
            if not isinstance(entry["evidence"], str) or not entry["evidence"]:
                bad(f"{at}.evidence must be a non-empty string")
            parsed[step][gpu] = Profile(
                peak, _positive(entry["sec_per_sample"], f"{at}.sec_per_sample", bad),
                measured_at, entry["evidence"],
            )
    return parsed


def parse_throughput(data, where):
    def bad(message):
        raise StateError("invalid_gpu_throughput", f"{where}: {message}")

    _top_level(data, {"schema", "metric", "collected_at", "gpus"}, bad)
    if not isinstance(data["gpus"], dict):
        bad("gpus must be an object")
    parsed = {}
    for gpu, entry in data["gpus"].items():
        at = f"gpus.{gpu}"
        if gpu not in gpus.MODELS:
            bad(f"{gpu!r} is not a canonical GPU id (mas_guide/quotes/gpus.py)")
        if not isinstance(entry, dict) or not _THROUGHPUT_KEYS <= set(entry) <= _THROUGHPUT_KEYS | {
            "unverified"
        }:
            bad(f"{at} must have {', '.join(sorted(_THROUGHPUT_KEYS))} and optionally unverified")
        if not isinstance(entry["bf16_supported"], bool):
            bad(f"{at}.bf16_supported must be a boolean")
        tflops = entry["dense_bf16_tflops"]
        if tflops is not None:
            if not entry["bf16_supported"]:
                bad(f"{at} has a BF16 figure but bf16_supported is false")
            tflops = _positive(tflops, f"{at}.dense_bf16_tflops", bad)
        for key in ("source", "note"):
            if not isinstance(entry[key], str) or not entry[key]:
                bad(f"{at}.{key} must be a non-empty string")
        if entry.get("unverified", True) is not True:
            bad(f"{at}.unverified, when present, must be true")
        parsed[gpu] = Throughput(entry["bf16_supported"], tflops, "unverified" in entry)
    return parsed


def quote_step(step_id, catalog, profiles, throughput, samples):
    """The Quote for one GPU Step: the TOP cheapest eligible on-demand and spot Offers.

    `catalog` is a `CatalogResult` or None (not loaded: no Offers, no price date).
    """
    base = {"step": step_id, **_blocked(step_id)}
    measured = profiles.get(step_id) or {}
    if not measured:
        return {
            **base,
            "status": "no_compute_profile",
            "message": NO_PROFILE_MESSAGE.format(step=step_id),
            **_provenance(catalog),
        }
    peak = max(profile.peak_vram_gib for profile in measured.values())
    min_vram = peak * VRAM_HEADROOM
    references = sorted(
        (throughput[gpu].dense_bf16_tflops, gpu)
        for gpu in measured
        if gpu in throughput and throughput[gpu].dense_bf16_tflops is not None
    )
    excluded = dict.fromkeys(EXCLUSION_REASONS, 0)
    on_demand, spot = [], []
    for offer in catalog.offers if catalog is not None else ():
        reason, runtime = _runtime(offer, measured, throughput, references, samples, min_vram)
        if reason:
            excluded[reason] += 1
            continue
        seconds, label, reference = runtime
        on_demand.append(_row(offer, offer.price_hr, seconds, label, reference))
        if offer.spot_price_hr is not None:
            spot.append(_row(offer, offer.spot_price_hr, seconds, label, reference))
    return {
        **base,
        "status": "ok" if on_demand else "no_eligible_offer",
        "requirement": {
            "peak_vram_gib": _plain(peak),
            "min_vram_gib": _plain(min_vram),
            "vram_headroom": _plain(VRAM_HEADROOM),
            "usable_vram_fraction": _plain(USABLE_VRAM_FRACTION),
            "samples": samples,
            "measured_on": {
                gpu: {
                    "peak_vram_gib": _plain(p.peak_vram_gib),
                    "sec_per_sample": _plain(p.sec_per_sample),
                    "measured_at": p.measured_at,
                    "evidence": p.evidence,
                }
                for gpu, p in sorted(measured.items())
            },
        },
        "eligible": len(on_demand),
        "excluded": excluded,
        "on_demand": [_render(row) for row in sorted(on_demand, key=_order)[:TOP]],
        "spot": [
            {**_render(row), "restart_risk": RESTART_RISK[step_id]}
            for row in sorted(spot, key=_order)[:TOP]
        ],
        **_provenance(catalog),
    }


def quote_run(catalog, profiles, throughput, samples):
    """Whole-run Quote: the cheapest eligible on-demand Offer per GPU Step, summed.

    `samples` maps each GPU Step to its training samples. Steps without a profile or an
    eligible Offer are listed under `missing`; the spot total is given only when every Step
    has a spot Offer.
    """
    steps, missing = {}, []
    total, spot_total = Decimal(0), Decimal(0)
    every_spot = True
    for step_id in GPU_STEPS:
        q = quote_step(step_id, catalog, profiles, throughput, samples[step_id])
        entry = {"status": q["status"], **({"blocked": q["blocked"]} if "blocked" in q else {})}
        if q["status"] == "ok":
            cheapest = q["on_demand"][0]
            cheapest_spot = q["spot"][0] if q["spot"] else None
            entry.update(cheapest_on_demand=cheapest, cheapest_spot=cheapest_spot)
            total += Decimal(cheapest["est_cost"])
            if cheapest_spot is None:
                every_spot = False
            else:
                spot_total += Decimal(cheapest_spot["est_cost"])
        else:
            every_spot = False
            missing.append({"step": step_id, "reason": q["status"], "message": _missing(q)})
        steps[step_id] = entry
    if not missing:
        status = "ok"
    elif len(missing) == len(GPU_STEPS) and all(
        item["reason"] == "no_compute_profile" for item in missing
    ):
        status = "no_compute_profile"
    else:
        status = "incomplete"
    quoted = len(missing) < len(GPU_STEPS)
    return {
        "status": status,
        "steps": steps,
        "total_on_demand": _money(total) if quoted else None,
        "spot_total": (
            {
                "total": _money(spot_total),
                "restart_risk": RESTART_RISK["outer"],
                "note": "every GPU Step on its cheapest spot Offer; a provider may stop a spot "
                "instance at any time",
            }
            if every_spot
            else None
        ),
        "missing": missing,
        **_provenance(catalog),
    }


def compute(state_path, step_id=None, fetch=None, now=None):
    """Load the inputs and quote one GPU Step, or the whole run when `step_id` is None.

    The catalog (network, cached next to the state) is loaded only when a quoted Step has a
    Compute Profile; without one there is nothing to price.
    """
    path = profiles_path()
    profiles = load_profiles(path)
    throughput = load_throughput()
    wanted = GPU_STEPS if step_id is None else (step_id,)
    catalog = None
    if any(profiles.get(step) for step in wanted):
        catalog = catalog_source.load_offers(
            catalog_dir(state_path), now=now, fetch=fetch or catalog_source.default_fetch
        )
    if step_id is None:
        result = quote_run(catalog, profiles, throughput, sl.GPU_STEP_SAMPLES)
    else:
        result = quote_step(step_id, catalog, profiles, throughput, sl.GPU_STEP_SAMPLES[step_id])
    return {**result, "compute_profiles": str(path)}


def summary(stored):
    """What `next` shows for a Quote saved in the state: the cheapest Offers and price date."""
    on_demand, spot = stored.get("on_demand") or [], stored.get("spot") or []
    out = {
        "status": stored.get("status"),
        "price_date": stored.get("price_date"),
        "disclaimer": DISCLAIMER,
        "cheapest_on_demand": on_demand[0] if on_demand else None,
        "cheapest_spot": spot[0] if spot else None,
    }
    if "message" in stored:
        out["message"] = stored["message"]
    if stored.get("status") == "no_eligible_offer":
        out["excluded"] = stored.get("excluded")
    return out


def _runtime(offer, measured, throughput, references, samples, min_vram):
    """(exclusion reason, None) or (None, (seconds, label, reference GPU or None))."""
    entry = throughput.get(offer.gpu)
    if entry is not None and not entry.bf16_supported:
        return "no_bf16", None
    if offer.vram_gib * USABLE_VRAM_FRACTION < min_vram:
        return "vram", None
    if offer.gpu in measured:
        return None, (measured[offer.gpu].sec_per_sample * samples, "measured", None)
    if entry is None or entry.dense_bf16_tflops is None or not references:
        return "no_throughput", None
    tflops = entry.dense_bf16_tflops
    # Closest measured class; on a tie the slower reference (the list is sorted ascending).
    ref_tflops, ref = min(references, key=lambda item: abs(item[0] - tflops))
    seconds = measured[ref].sec_per_sample * samples * ref_tflops / tflops
    unverified = entry.unverified or throughput[ref].unverified
    return None, (seconds, "scaled_unverified" if unverified else "scaled", ref)


def _row(offer, price, seconds, label, reference):
    hours = seconds / 3600
    return {"offer": offer, "price": price, "hours": hours, "cost": hours * price,
            "label": label, "reference": reference}


def _order(row):
    offer = row["offer"]
    return row["cost"], row["price"], offer.provider, offer.instance_type, offer.region


def _render(row):
    offer = row["offer"]
    out = {
        "provider": offer.provider,
        "instance_type": offer.instance_type,
        "gpu": offer.gpu,
        "vram_gib": offer.vram_gib,
        "region": offer.region,
        "price_hr": _plain(row["price"]),
        "est_hours": _money(row["hours"]),
        "est_cost": _money(row["cost"]),
        "label": row["label"],
    }
    if row["reference"] is not None:
        out["scaled_from"] = row["reference"]
    return out


def _missing(q):
    if q["status"] == "no_compute_profile":
        return q["message"]
    counts = ", ".join(f"{reason}: {n}" for reason, n in q["excluded"].items() if n)
    need = q["requirement"]
    return (
        f"no catalog Offer has a BF16-capable GPU with at least {need['min_vram_gib']} GiB "
        f"usable ({need['usable_vram_fraction']} of its marketed memory) and a known runtime"
        + (f" (excluded {counts})" if counts else " (the catalog had no Offers)")
    )


def _blocked(step_id):
    """Training roles of the Step whose Backbone is not accessible yet (still quoted)."""
    roles = sl.ROLES if step_id == "outer" else (step_id.removeprefix("inner_"),)
    blocked = [role for role in roles if sl.ROLE_SPECS[role].training_backbone is None]
    if not blocked:
        return {}
    return {"blocked": {
        "reason": "role_blocked",
        "roles": blocked,
        "message": (
            f"{step_id} cannot be rendered yet ({', '.join(blocked)}: "
            + "; ".join(sl.ROLE_SPECS[role].training_backbone_reason for role in blocked)
            + "); quoted anyway, since the hardware cost does not depend on licence access"
        ),
    }}


def _provenance(catalog):
    if catalog is None:
        return {"price_date": None, "disclaimer": DISCLAIMER, "catalog": None}
    statuses = catalog.providers.values()
    return {
        "price_date": (
            None if catalog.price_date is None
            else catalog.price_date.isoformat(timespec="seconds")
        ),
        "disclaimer": DISCLAIMER,
        "catalog": {
            "warnings": [s.warning for s in statuses if s.warning],
            "unavailable": [
                {"provider": s.provider, "error": s.error}
                for s in statuses if s.source == "unavailable"
            ],
            "from_cache_after_error": [
                {"provider": s.provider, "age_hours": round(s.age_hours, 1), "error": s.error}
                for s in statuses if s.source == "cache" and s.error
            ],
        },
    }


def _read_json(path, code):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), parse_float=Decimal)
    except FileNotFoundError:
        raise StateError(code, f"{path} does not exist") from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StateError(code, f"{path} is not readable JSON: {exc}") from None


def _top_level(data, keys, bad):
    if not isinstance(data, dict) or set(data) != keys:
        bad(f"must be an object with exactly {', '.join(sorted(keys))}")
    if type(data["schema"]) is not int or data["schema"] != 1:
        bad(f"schema must be 1, got {data['schema']!r}")


def _positive(value, at, bad):
    """A positive finite number as Decimal (ints, or floats parsed as Decimal by the loader)."""
    if type(value) is int:
        value = Decimal(value)
    if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
        bad(f"{at} must be a positive number, got {value!r}")
    return value


def _plain(value):
    return format(value, "f")


def _money(value):
    return format(value.quantize(_CENT, rounding=ROUND_HALF_UP), "f")
