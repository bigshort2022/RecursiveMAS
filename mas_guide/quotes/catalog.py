"""SkyPilot catalog: fetch, cache and normalise single-GPU rows into Offers.

Each provider's `vms.csv` is cached as `<provider>.csv` plus `<provider>.json`
(`{url, fetched_at, sha256, bytes}`) in the cache directory. A cache younger
than `FRESH` is used as is; otherwise the file is refetched, and on failure the
cache (if any) is used with the error recorded and a warning once it is older
than `STALE`. After the first timeout, DNS or connection failure no further
provider is fetched in the same `load_offers` call: an unreachable network
would otherwise cost `FETCH_TIMEOUT` per provider.

Rows that do not become Offers are counted per provider under one of
`SKIP_REASONS`. Spot-only rows (blank or invalid `Price` with a valid
`SpotPrice`) are counted as `spot_only`: an Offer always needs an on-demand price.
"""

import csv
import hashlib
import http.client
import io
import json
import os
import socket
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from recursive_mlx.results import atomic_json

from . import gpus

CATALOG_URL = (
    "https://raw.githubusercontent.com/skypilot-org/skypilot-catalog/master/catalogs/v8/{provider}/vms.csv"
)
FRESH = timedelta(hours=24)
STALE = timedelta(days=7)
FETCH_TIMEOUT = 15
USER_AGENT = "mas-guide (RecursiveMAS guided workflow; catalog reader)"

# Providers whose catalog has single-GPU rows (surveyed 2026-11-29); fluidstack
# has none. Modal is excluded: it sells serverless containers, not an
# SSH-reachable GPU Host on which the user can run the training commands.
# Mithril is excluded: it sells GPUs by auction, and SkyPilot fills both its
# Price and SpotPrice from the auction's `minimum_price_cents`
# (sky/catalog/data_fetchers/fetch_mithril.py), so its rows carry no on-demand
# price and would undercut every Quote.
PROVIDERS = (
    "aws", "azure", "cudo", "do", "gcp", "hyperbolic", "hyperstack", "ibm",
    "lambda", "nebius", "oci", "ovhcloud", "paperspace",
    "primeintellect", "runpod", "scaleway", "scp", "seeweb", "shadeform",
    "upcloud", "vast", "verda", "yotta",
)

REQUIRED_COLUMNS = ("InstanceType", "AcceleratorName", "AcceleratorCount", "Price", "Region")
# Optional: a missing SpotPrice means no spot Offers; AvailabilityZone joins
# GCP accelerator rows to their host VM.
SKIP_REASONS = (
    "no_accelerator",  # CPU-only row (for GCP also the host VM rows themselves)
    "multi_gpu",
    "fractional_gpu",  # e.g. AWS g6f: a slice of one GPU
    "bad_count",
    "unknown_accelerator",
    "bad_price",
    "spot_only",  # no on-demand price, only a spot price
    "no_host_vm",  # GCP accelerator price without its host VM in the same zone
    "duplicate",  # same Offer again, e.g. per availability zone; the lowest spot price is kept
)

# GCP lists accelerators without an instance type and prices them apart from
# the VM they must attach to. An Offer's price is accelerator + host VM, taking
# the 1-GPU machine type of the family each model requires (the smallest one
# for G2); N1 accepts T4/P4/V100 at any size, n1-standard-8 is a usable host.
GCP_HOSTS = {
    "A100-40GB": "a2-highgpu-1g",
    "A100-80GB": "a2-ultragpu-1g",
    "H100-SXM": "a3-highgpu-1g",
    "L4": "g2-standard-4",
    "RTXPRO6000": "g4-standard-48",
    "P4": "n1-standard-8",
    "T4": "n1-standard-8",
    "V100-16GB": "n1-standard-8",
}


@dataclass(frozen=True)
class Offer:
    provider: str
    instance_type: str
    gpu: str
    count: int
    vram_gib: int
    region: str
    price_hr: Decimal
    spot_price_hr: Decimal | None


@dataclass(frozen=True)
class ProviderStatus:
    provider: str
    source: str  # "cache" | "network" | "unavailable"
    fetched_at: datetime | None
    age_hours: float | None
    warning: str | None
    error: str | None
    rows_read: int
    rows_kept: int
    skipped: dict  # reason -> count, every reason in SKIP_REASONS present


@dataclass(frozen=True)
class CatalogResult:
    offers: list
    providers: dict  # provider -> ProviderStatus, in request order
    price_date: datetime | None  # oldest fetched_at among providers whose rows were used
    skipped_accelerators: list


class CatalogFormatError(ValueError):
    pass


def catalog_url(provider):
    return CATALOG_URL.format(provider=provider)


def default_fetch(url, timeout):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def load_offers(cache_dir, providers=PROVIDERS, now=None, fetch=default_fetch):
    cache_dir = Path(cache_dir)
    now = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
    offers, statuses, unknown, used = [], {}, set(), []
    network_failure = None
    for provider in providers:
        status, parsed, failure = _load_provider(cache_dir, provider, now, fetch, network_failure)
        network_failure = network_failure or failure
        statuses[provider] = status
        if parsed is not None:
            offers.extend(parsed[0])
            unknown |= parsed[2]
            used.append(status.fetched_at)
    return CatalogResult(
        offers=offers,
        providers=statuses,
        price_date=min(used) if used else None,
        skipped_accelerators=sorted(unknown),
    )


def _load_provider(cache_dir, provider, now, fetch, network_failure):
    """Return (ProviderStatus, _parse result or None, network failure message or None).

    `network_failure` is the first timeout/connection error of this run; when
    set, the provider is not fetched.
    """
    url = catalog_url(provider)
    cached = _read_cache(cache_dir, provider, url)
    if cached is not None and timedelta(0) <= now - cached[1] < FRESH:
        return (*_from_cache(provider, cached, now, None), None)
    if network_failure is not None:
        error = f"skipped after network failure: {network_failure}"
        return (*_fallback(provider, cached, now, error), None)
    try:
        data = fetch(url, FETCH_TIMEOUT)
        # Parsed before caching: a malformed download never replaces a good cache.
        parsed = _parse(provider, data)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        if isinstance(exc, CatalogFormatError):
            error = f"downloaded {url} is unusable: {exc}"
        else:
            error = f"fetch {url} failed: {exc}"
        return (*_fallback(provider, cached, now, error), error if _network_down(exc) else None)
    error = None
    try:
        _write_cache(cache_dir, provider, url, data, now)
    except OSError as exc:
        error = f"caching {provider} catalog failed: {exc}"
    return _status(provider, "network", now, now, error, parsed[1]), parsed, None


def _network_down(exc):
    """True for a timeout, DNS or connection failure (bare or wrapped in URLError)."""
    if isinstance(exc, urllib.error.URLError):
        exc = exc.reason
    return isinstance(exc, (TimeoutError, ConnectionError, socket.gaierror))


def _fallback(provider, cached, now, error):
    if cached is None:
        return _status(provider, "unavailable", None, now, error), None
    return _from_cache(provider, cached, now, error)


def _from_cache(provider, cached, now, error):
    data, fetched_at = cached
    try:
        parsed = _parse(provider, data)
    except CatalogFormatError as exc:
        error = "; ".join(filter(None, (error, f"cached catalog unusable: {exc}")))
        return _status(provider, "cache", fetched_at, now, error), None
    return _status(provider, "cache", fetched_at, now, error, parsed[1]), parsed


def _status(provider, source, fetched_at, now, error, counts=None):
    counts = counts or {"read": 0, "kept": 0, "skipped": dict.fromkeys(SKIP_REASONS, 0)}
    age = None if fetched_at is None else (now - fetched_at).total_seconds() / 3600
    warning = None
    if fetched_at is not None and now - fetched_at > STALE:
        warning = (
            f"{provider} prices are {age / 24:.1f} days old (fetched "
            f"{fetched_at.isoformat(timespec='seconds')}); they may no longer match the provider"
        )
    return ProviderStatus(
        provider=provider,
        source=source,
        fetched_at=fetched_at,
        age_hours=age,
        warning=warning,
        error=error,
        rows_read=counts["read"],
        rows_kept=counts["kept"],
        skipped=counts["skipped"],
    )


def _read_cache(cache_dir, provider, url):
    """Return (bytes, fetched_at) for an intact cache entry of `url`, else None."""
    try:
        meta = json.loads((cache_dir / f"{provider}.json").read_text())
        data = (cache_dir / f"{provider}.csv").read_bytes()
        fetched_at = datetime.fromisoformat(meta["fetched_at"])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if (
        meta.get("url") != url
        or meta.get("sha256") != hashlib.sha256(data).hexdigest()
        or fetched_at.tzinfo is None
    ):
        return None
    return data, fetched_at.astimezone(timezone.utc)


def _write_cache(cache_dir, provider, url, data, now):
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = cache_dir / f"{provider}.csv"
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=cache_dir)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    # Written after the CSV: a crash in between leaves a sha256 mismatch, which
    # `_read_cache` treats as no cache.
    atomic_json(
        cache_dir / f"{provider}.json",
        {
            "url": url,
            "fetched_at": now.isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        },
    )


def _parse(provider, data):
    """Normalise one provider's CSV bytes into (offers, counts, unknown accelerator names)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CatalogFormatError(f"not UTF-8: {exc}") from None
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or ())]
    if missing:
        raise CatalogFormatError(f"missing columns {', '.join(missing)}")
    skipped = dict.fromkeys(SKIP_REASONS, 0)
    rows, hosts, unknown, read = [], {}, set(), 0
    try:
        for row in reader:
            read += 1
            zone = ((row["Region"] or "").strip(), (row.get("AvailabilityZone") or "").strip())
            name = (row["AcceleratorName"] or "").strip()
            instance_type = (row["InstanceType"] or "").strip()
            if not name:
                if provider == "gcp" and instance_type:
                    hosts[(instance_type, *zone)] = row
                skipped["no_accelerator"] += 1
                continue
            reason, gpu = _classify(provider, name, instance_type, row)
            if reason:
                skipped[reason] += 1
                if reason == "unknown_accelerator":
                    unknown.add(name)
                continue
            rows.append((row, gpu, instance_type, zone))
    except csv.Error as exc:
        raise CatalogFormatError(f"line {reader.line_num}: {exc}") from None

    # One Offer per (instance type, GPU, region, on-demand price); rows that
    # differ only in spot price (AWS lists one per availability zone) keep the lowest.
    best = {}
    for row, gpu, instance_type, zone in rows:
        price, spot = _price(row["Price"]), _price(row.get("SpotPrice"))
        if not instance_type:
            # Accelerator-only row (GCP): add the host VM's price in the same zone.
            host_type = GCP_HOSTS.get(gpu.model) if provider == "gcp" else None
            host = hosts.get((host_type, *zone))
            host_price = None if host is None else _price(host["Price"])
            if host_price is None:
                skipped["no_host_vm"] += 1
                continue
            host_spot = _price(host.get("SpotPrice"))
            instance_type = host["InstanceType"].strip()
            price += host_price
            spot = None if spot is None or host_spot is None else spot + host_spot
        offer = Offer(provider, instance_type, gpu.model, 1, gpu.vram_gib, zone[0], price, spot)
        key = (instance_type, gpu.model, zone[0], price)
        kept = best.get(key)
        if kept is None:
            best[key] = offer
            continue
        skipped["duplicate"] += 1
        if spot is not None and (kept.spot_price_hr is None or spot < kept.spot_price_hr):
            best[key] = offer
    offers = list(best.values())
    return offers, {"read": read, "kept": len(offers), "skipped": skipped}, unknown


def _classify(provider, name, instance_type, row):
    """Return (skip reason or None, Gpu or None) for a row that names an accelerator."""
    try:
        count = Decimal((row["AcceleratorCount"] or "").strip())
    except InvalidOperation:
        return "bad_count", None
    if not count.is_finite() or count <= 0:
        return "bad_count", None
    if count < 1:
        return "fractional_gpu", None
    if count > 1:
        return "multi_gpu", None
    gpu = gpus.resolve(provider, name, instance_type)
    if gpu is None:
        return "unknown_accelerator", None
    if _price(row["Price"]) is None:
        spot_only = _price(row.get("SpotPrice")) is not None
        return ("spot_only" if spot_only else "bad_price"), None
    return None, gpu


def _price(text):
    """A positive finite Decimal, or None for blank, unparsable or non-positive input."""
    try:
        value = Decimal((text or "").strip())
    except InvalidOperation:
        return None
    return value if value.is_finite() and value > 0 else None
