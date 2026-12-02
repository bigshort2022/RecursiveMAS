import hashlib
import json
import shutil
import socket
import tempfile
import unittest
import urllib.error
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest import mock

from mas_guide.quotes import catalog, gpus
from mas_guide.quotes.catalog import Offer, load_offers

FIXTURES = Path(__file__).parent / "fixtures" / "catalog"
NOW = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)


def fixture(provider):
    return (FIXTURES / f"{provider}.csv").read_bytes()


class FakeFetch:
    """Serves fixture bytes (or raises) per URL and records each call."""

    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def __call__(self, url, timeout):
        self.calls.append((url, timeout))
        response = self.responses[url.split("/")[-2]]
        if isinstance(response, Exception):
            raise response
        return response


def failing(*_args):
    raise OSError("network unreachable")


class CatalogTestCase(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.cache = self.dir / "catalog"

    def seed_cache(self, provider, data, fetched_at):
        self.cache.mkdir(exist_ok=True)
        (self.cache / f"{provider}.csv").write_bytes(data)
        (self.cache / f"{provider}.json").write_text(json.dumps({
            "url": catalog.catalog_url(provider),
            "fetched_at": fetched_at.isoformat(),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }))

    def load(self, provider, data=None, **kwargs):
        fetch = FakeFetch({provider: fixture(provider) if data is None else data})
        return load_offers(self.cache, providers=(provider,), now=NOW, fetch=fetch, **kwargs)


class NormaliseTest(CatalogTestCase):
    def test_runpod_row_format_gives_80_gib_for_a100_80gb_and_no_spot(self):
        result = self.load("runpod")
        status = result.providers["runpod"]
        a100 = [o for o in result.offers if o.gpu == "A100-80GB"]
        self.assertEqual(
            a100,
            [
                Offer("runpod", "1x_A100-80GB_SECURE", "A100-80GB", 1, 80, "IN", Decimal("1.79"), None),
                Offer("runpod", "1x_A100-80GB_SECURE", "A100-80GB", 1, 80, "JP", Decimal("1.79"), None),
            ],
        )
        models = {o.gpu: o.vram_gib for o in result.offers}
        self.assertEqual(
            models, {"A100-80GB": 80, "A100-80GB-SXM": 80, "H100-PCIe": 80, "RTXPRO6000-MIG-24GB": 24}
        )
        self.assertEqual((status.rows_read, status.rows_kept), (8, 5))
        self.assertEqual(status.skipped["duplicate"], 1)  # the AZ repeat AP-IN-2
        self.assertEqual(status.skipped["multi_gpu"], 1)
        self.assertEqual(status.skipped["unknown_accelerator"], 1)
        self.assertEqual(result.skipped_accelerators, ["MI300X"])

    def test_aws_spot_prices_and_skip_reasons(self):
        result = self.load("aws")
        status = result.providers["aws"]
        self.assertEqual(
            [(o.instance_type, o.gpu, o.vram_gib, o.price_hr, o.spot_price_hr) for o in result.offers],
            [
                # use1-az1 (spot 0.7788) and use1-az2 (spot 0.9334) collapse to the lower spot.
                ("g5.xlarge", "A10G", 24, Decimal("1.006"), Decimal("0.778800")),
                ("p5.4xlarge", "H100-SXM", 80, Decimal("6.88"), Decimal("4.672200")),
            ],
        )
        self.assertEqual(
            status.skipped,
            {
                "no_accelerator": 1, "multi_gpu": 1, "fractional_gpu": 1, "bad_count": 0,
                "unknown_accelerator": 1, "bad_price": 0, "spot_only": 0, "no_host_vm": 0,
                "duplicate": 1,
            },
        )
        self.assertEqual(result.skipped_accelerators, ["Inferentia"])

    def test_zone_duplicates_keep_lowest_spot_price_in_first_position(self):
        data = (
            "InstanceType,AcceleratorName,AcceleratorCount,Price,SpotPrice,Region,AvailabilityZone\n"
            "a,L4,1,0.80,,r,z1\n"
            "b,L4,1,0.90,0.50,r,z1\n"
            "a,L4,1,0.80,0.40,r,z2\n"
            "a,L4,1,0.80,0.30,r,z3\n"
            "a,L4,1,0.80,0.35,r,z4\n"
            "a,L4,1,0.80,,r,z5\n"
            "a,L4,1,0.85,0.20,r,z6\n"
        ).encode()
        result = self.load("aws", data)
        self.assertEqual(
            [(o.instance_type, o.price_hr, o.spot_price_hr) for o in result.offers],
            [
                ("a", Decimal("0.80"), Decimal("0.30")),
                ("b", Decimal("0.90"), Decimal("0.50")),
                ("a", Decimal("0.85"), Decimal("0.20")),
            ],
        )
        self.assertEqual(result.providers["aws"].skipped["duplicate"], 4)

    def test_gcp_accelerator_price_includes_host_vm_in_same_zone(self):
        result = self.load("gcp")
        status = result.providers["gcp"]
        self.assertEqual(
            result.offers,
            [
                Offer("gcp", "a2-highgpu-1g", "A100-40GB", 1, 40, "us-central1",
                      Decimal("3.67339"), Decimal("2.20401")),
                Offer("gcp", "n1-standard-8", "T4", 1, 16, "us-central1", Decimal("0.73"), Decimal("0.41409")),
            ],
        )
        self.assertEqual(status.rows_read, 10)
        self.assertEqual(status.skipped["no_accelerator"], 3)
        self.assertEqual(status.skipped["duplicate"], 1)  # zone b repeats zone a
        self.assertEqual(status.skipped["no_host_vm"], 2)  # asia A100, us-central1-a L4
        self.assertEqual(status.skipped["multi_gpu"], 1)
        self.assertEqual(result.skipped_accelerators, ["tpu-v5litepod-1"])

    def test_gcp_host_vm_without_spot_gives_offer_without_spot(self):
        data = (
            "InstanceType,vCPUs,MemoryGiB,AcceleratorName,AcceleratorCount,GpuInfo,Region,AvailabilityZone,Price,SpotPrice\n"
            "g2-standard-4,4.0,16.0,,,,us-central1,us-central1-a,0.14679,\n"
            ",,,L4,1,{},us-central1,us-central1-a,0.56004,0.3352\n"
        ).encode()
        result = self.load("gcp", data)
        self.assertEqual(
            result.offers,
            [Offer("gcp", "g2-standard-4", "L4", 1, 24, "us-central1", Decimal("0.70683"), None)],
        )

    def test_host_vm_join_is_gcp_only(self):
        data = (
            "InstanceType,AcceleratorName,AcceleratorCount,Price,SpotPrice,Region,AvailabilityZone\n"
            "g2-standard-4,,,0.14679,,us-central1,us-central1-a\n"
            ",L4,1,0.56004,,us-central1,us-central1-a\n"
        ).encode()
        result = self.load("vast", data)
        self.assertEqual(result.offers, [])
        self.assertEqual(result.providers["vast"].skipped["no_host_vm"], 1)

    def test_lambda_bare_names_resolve_through_the_table(self):
        result = self.load("lambda")
        self.assertEqual(
            [(o.instance_type, o.gpu, o.vram_gib, o.spot_price_hr) for o in result.offers],
            [
                ("gpu_1x_a6000", "RTXA6000", 48, None),
                ("gpu_1x_a100", "A100-40GB", 40, None),
                ("gpu_1x_h100_sxm5", "H100-SXM", 80, None),
                ("gpu_1x_gh200", "GH200", 96, None),
            ],
        )
        self.assertEqual(result.providers["lambda"].skipped["multi_gpu"], 1)

    def test_counts_add_up(self):
        for provider in ("runpod", "aws", "gcp", "lambda"):
            status = self.load(provider).providers[provider]
            self.assertEqual(status.rows_read, status.rows_kept + sum(status.skipped.values()), provider)

    def test_bad_prices_skip_row_and_bad_spot_prices_become_none(self):
        data = (
            "InstanceType,AcceleratorName,AcceleratorCount,Price,SpotPrice,Region\n"
            "a,L4,1,,,r\n"
            "b,L4,1,0,,r\n"
            "c,L4,1,-1,,r\n"
            "d,L4,1,abc,,r\n"
            "e,L4,1,NaN,,r\n"
            "f,L4,1,0.50,abc,r\n"
            "g,L4,1,0.50,0,r\n"
            "h,L4,1,0.50,-0.1,r\n"
            "i,L4,1,0.50,0.20,r\n"
            "j,L4,x,0.50,,r\n"
            "k,L4,1,,0.30,r\n"
            "l,L4,1,0,0.30,r\n"
        ).encode()
        result = self.load("vast", data)
        self.assertEqual(
            [(o.instance_type, o.price_hr, o.spot_price_hr) for o in result.offers],
            [
                ("f", Decimal("0.50"), None),
                ("g", Decimal("0.50"), None),
                ("h", Decimal("0.50"), None),
                ("i", Decimal("0.50"), Decimal("0.20")),
            ],
        )
        self.assertIsInstance(result.offers[0].price_hr, Decimal)
        self.assertEqual(result.providers["vast"].skipped["bad_price"], 5)
        self.assertEqual(result.providers["vast"].skipped["bad_count"], 1)
        self.assertEqual(result.providers["vast"].skipped["spot_only"], 2)

    def test_missing_spot_column_means_no_spot_offers(self):
        data = b"InstanceType,AcceleratorName,AcceleratorCount,Price,Region\na,L4,1,0.5,r\n"
        result = self.load("vast", data)
        self.assertEqual(result.offers[0].spot_price_hr, None)

    def test_missing_required_columns_reports_error_without_crash_or_cache(self):
        data = b"InstanceType,AcceleratorName,Price,Region\na,L4,0.5,r\n"
        result = self.load("vast", data)
        status = result.providers["vast"]
        self.assertEqual(result.offers, [])
        self.assertEqual(status.source, "unavailable")
        self.assertIn("AcceleratorCount", status.error)
        self.assertIsNone(result.price_date)
        self.assertFalse((self.cache / "vast.csv").exists())

    def test_unusable_download_keeps_good_cache(self):
        self.seed_cache("lambda", fixture("lambda"), NOW - timedelta(days=2))
        result = self.load("lambda", b"<html>rate limited</html>")
        status = result.providers["lambda"]
        self.assertEqual(status.source, "cache")
        self.assertIn("unusable", status.error)
        self.assertEqual(len(result.offers), 4)
        self.assertEqual((self.cache / "lambda.csv").read_bytes(), fixture("lambda"))


class CacheTest(CatalogTestCase):
    def test_fresh_cache_is_used_without_fetching(self):
        self.seed_cache("lambda", fixture("lambda"), NOW - timedelta(hours=23))
        result = load_offers(self.cache, providers=("lambda",), now=NOW, fetch=failing)
        status = result.providers["lambda"]
        self.assertEqual((status.source, status.error, status.warning), ("cache", None, None))
        self.assertAlmostEqual(status.age_hours, 23)
        self.assertEqual(len(result.offers), 4)

    def test_cache_older_than_24h_is_refetched_and_rewritten(self):
        self.seed_cache("lambda", b"stale", NOW - timedelta(hours=25))
        fetch = FakeFetch({"lambda": fixture("lambda")})
        result = load_offers(self.cache, providers=("lambda",), now=NOW, fetch=fetch)
        status = result.providers["lambda"]
        self.assertEqual(fetch.calls, [(catalog.catalog_url("lambda"), catalog.FETCH_TIMEOUT)])
        self.assertEqual(catalog.catalog_url("lambda"),
                         "https://raw.githubusercontent.com/skypilot-org/skypilot-catalog/master/catalogs/v8/lambda/vms.csv")
        self.assertEqual((status.source, status.fetched_at, status.age_hours), ("network", NOW, 0))
        self.assertEqual(result.price_date, NOW)
        self.assertEqual((self.cache / "lambda.csv").read_bytes(), fixture("lambda"))
        meta = json.loads((self.cache / "lambda.json").read_text())
        self.assertEqual(meta, {
            "url": catalog.catalog_url("lambda"),
            "fetched_at": NOW.isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(fixture("lambda")).hexdigest(),
            "bytes": len(fixture("lambda")),
        })
        self.assertEqual([p.name for p in self.cache.iterdir() if p.name.startswith(".")], [])

    def test_cache_written_by_a_run_is_reused_by_the_next(self):
        self.load("runpod")
        again = load_offers(self.cache, providers=("runpod",), now=NOW + timedelta(hours=1), fetch=failing)
        self.assertEqual(again.providers["runpod"].source, "cache")
        self.assertEqual(again.providers["runpod"].rows_kept, 5)

    def test_fetch_failure_falls_back_to_cache_older_than_7_days_with_warning(self):
        fetched = NOW - timedelta(days=8)
        self.seed_cache("runpod", fixture("runpod"), fetched)
        result = load_offers(self.cache, providers=("runpod",), now=NOW, fetch=failing)
        status = result.providers["runpod"]
        self.assertEqual(status.source, "cache")
        self.assertEqual(status.fetched_at, fetched)
        self.assertAlmostEqual(status.age_hours, 192)
        self.assertIn("network unreachable", status.error)
        self.assertIn("8.0 days old", status.warning)
        self.assertEqual(result.price_date, fetched)
        self.assertEqual(len(result.offers), 5)

    def test_fetch_failure_with_recent_cache_has_no_warning(self):
        self.seed_cache("runpod", fixture("runpod"), NOW - timedelta(days=2))
        status = load_offers(self.cache, providers=("runpod",), now=NOW, fetch=failing).providers["runpod"]
        self.assertEqual(status.source, "cache")
        self.assertIsNone(status.warning)
        self.assertIsNotNone(status.error)

    def test_fetch_failure_without_cache_is_unavailable(self):
        result = load_offers(self.cache, providers=("runpod",), now=NOW, fetch=failing)
        status = result.providers["runpod"]
        self.assertEqual((status.source, status.fetched_at, status.age_hours), ("unavailable", None, None))
        self.assertIn("network unreachable", status.error)
        self.assertEqual((result.offers, result.price_date), ([], None))

    def test_future_dated_cache_is_refetched(self):
        self.seed_cache("lambda", fixture("lambda"), NOW + timedelta(hours=2))
        fetch = FakeFetch({"lambda": fixture("lambda")})
        status = load_offers(self.cache, providers=("lambda",), now=NOW, fetch=fetch).providers["lambda"]
        self.assertEqual(len(fetch.calls), 1)
        self.assertEqual((status.source, status.fetched_at), ("network", NOW))

    def test_corrupt_metadata_is_treated_as_no_cache(self):
        self.seed_cache("runpod", fixture("runpod"), NOW - timedelta(hours=1))
        for meta in ("{not json", "[]", '{"url": 1}', '{"fetched_at": "yesterday"}'):
            (self.cache / "runpod.json").write_text(meta)
            status = load_offers(self.cache, providers=("runpod",), now=NOW, fetch=failing).providers["runpod"]
            self.assertEqual(status.source, "unavailable", meta)

    def test_dns_failure_stops_further_fetches(self):
        # What urlopen raises offline or without a resolver: URLError(gaierror(...)).
        self.seed_cache("lambda", fixture("lambda"), NOW - timedelta(days=2))
        dns = socket.gaierror(8, "nodename nor servname provided, or not known")
        for exc in (dns, urllib.error.URLError(dns)):
            fetch = FakeFetch(dict.fromkeys(catalog.PROVIDERS, exc))
            result = load_offers(self.cache, now=NOW, fetch=fetch)
            self.assertEqual(fetch.calls, [(catalog.catalog_url("aws"), 15)], exc)
            first = result.providers["aws"].error
            self.assertIn("nodename nor servname", first)
            self.assertEqual(result.providers["lambda"].source, "cache")
            self.assertEqual(result.providers["lambda"].error, f"skipped after network failure: {first}")

    def test_network_timeout_stops_further_fetches(self):
        self.seed_cache("lambda", fixture("lambda"), NOW - timedelta(days=2))
        for exc in (
            TimeoutError("timed out"),
            socket.timeout("timed out"),
            urllib.error.URLError(TimeoutError("timed out")),
            urllib.error.URLError(ConnectionRefusedError(61, "Connection refused")),
            ConnectionResetError(54, "reset"),
        ):
            fetch = FakeFetch(dict.fromkeys(catalog.PROVIDERS, exc))
            result = load_offers(self.cache, now=NOW, fetch=fetch)
            self.assertEqual(fetch.calls, [(catalog.catalog_url("aws"), 15)], exc)
            first = result.providers["aws"].error
            self.assertEqual(result.providers["aws"].source, "unavailable")
            lam = result.providers["lambda"]
            self.assertEqual(lam.source, "cache")
            self.assertEqual(lam.error, f"skipped after network failure: {first}")
            self.assertEqual(lam.rows_kept, 4)
            others = [s for p, s in result.providers.items() if p not in ("aws", "lambda")]
            self.assertTrue(all(s.source == "unavailable" for s in others))
            self.assertTrue(all(s.error == f"skipped after network failure: {first}" for s in others))

    def test_other_fetch_errors_do_not_stop_fetching(self):
        not_found = urllib.error.HTTPError("u", 404, "Not Found", None, None)
        for i, exc in enumerate((not_found, OSError("disk"), urllib.error.URLError("unknown url type"))):
            fetch = FakeFetch(dict.fromkeys(("aws", "gcp"), exc) | {"lambda": fixture("lambda")})
            result = load_offers(self.cache / str(i), providers=("aws", "gcp", "lambda"), now=NOW, fetch=fetch)
            self.assertEqual(len(fetch.calls), 3, exc)
            self.assertEqual(result.providers["lambda"].source, "network")

    def test_fetch_timeout_is_capped_at_15_seconds(self):
        self.assertLessEqual(catalog.FETCH_TIMEOUT, 15)

    def test_corrupt_cache_is_ignored(self):
        self.seed_cache("runpod", fixture("runpod"), NOW - timedelta(hours=1))
        (self.cache / "runpod.csv").write_bytes(b"tampered")
        status = load_offers(self.cache, providers=("runpod",), now=NOW, fetch=failing).providers["runpod"]
        self.assertEqual(status.source, "unavailable")

    def test_price_date_is_oldest_provider_used_and_results_merge(self):
        self.seed_cache("runpod", fixture("runpod"), NOW - timedelta(hours=5))
        fetch = FakeFetch({"runpod": OSError("x"), "lambda": fixture("lambda"), "aws": OSError("down")})
        result = load_offers(self.cache, providers=("runpod", "lambda", "aws"), now=NOW, fetch=fetch)
        self.assertEqual(list(result.providers), ["runpod", "lambda", "aws"])
        self.assertEqual(result.price_date, NOW - timedelta(hours=5))
        self.assertEqual(len(result.offers), 9)
        self.assertEqual([c[0].split("/")[-2] for c in fetch.calls], ["lambda", "aws"])
        self.assertEqual(result.providers["aws"].source, "unavailable")

    def test_default_fetch_sends_user_agent_and_timeout(self):
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = b"body"
        with mock.patch("urllib.request.urlopen", return_value=response) as urlopen:
            self.assertEqual(catalog.default_fetch("https://example.test/vms.csv", 7), b"body")
        request = urlopen.call_args.args[0]
        self.assertEqual(urlopen.call_args.kwargs, {"timeout": 7})
        self.assertEqual(request.get_header("User-agent"), catalog.USER_AGENT)


class GpuTableTest(unittest.TestCase):
    NVIDIA = (
        "A10", "A100", "A100-40GB", "A100-80G-PCIe", "A100-80GB", "A100-80GB-SXM", "A10G", "A30", "A40",
        "A4000", "A5000", "A6000", "B200", "B300", "B300 288 GB", "GH200", "H100", "H100-80G-PCIe",
        "H100-NVL", "H100-SXM", "H200", "H200-SXM", "K80", "L4", "L40", "L40S", "M4000", "M60", "P100",
        "P4", "P4000", "PRO-6000-MIG-24GB", "RTX 3070", "RTX PRO 4500", "RTX PRO 6000 96GB",
        "RTX-6000-Ada", "RTX-A4000", "RTX-A6000", "RTX-PRO-6000", "RTX2000-Ada", "RTX3060", "RTX3090",
        "RTX4000-Ada", "RTX4090", "RTX5090", "RTX5880-Ada", "RTX6000", "RTX6000-Ada", "RTX6000Ada",
        "RTXA4000", "RTXA4500", "RTXA5000", "RTXA6000", "RTXPRO4500", "RTXPRO6000", "RTXPRO6000-WK",
        "RTXPRO6000WS", "RTXPro6000", "T4", "T4g", "V100", "V100-32GB",
    )
    OTHERS = (
        "Inferentia", "Inferentia2", "MI300X", "Radeon MI25", "Trainium", "Trainium2",
        "Virtex UltraScale+ (VU47P)", "tpu-v5litepod-1", "tpu-v4-8",
    )

    def test_every_surveyed_nvidia_name_is_in_the_table(self):
        self.assertEqual(set(gpus.ALIASES), set(self.NVIDIA))
        for name in self.NVIDIA:
            gpu = gpus.resolve("anyprovider", name, "")
            self.assertIsInstance(gpu.vram_gib, int, name)

    def test_non_nvidia_names_are_not_guessed(self):
        for name in self.OTHERS:
            self.assertIsNone(gpus.resolve("aws", name, "x"), name)

    def test_aliases_share_one_model(self):
        for names, model, vram in (
            (("RTXA6000", "RTX-A6000", "A6000"), "RTXA6000", 48),
            (("RTX6000Ada", "RTX6000-Ada", "RTX-6000-Ada"), "RTX6000-Ada", 48),
            (("RTXPRO6000", "RTXPro6000", "RTX-PRO-6000", "RTX PRO 6000 96GB"), "RTXPRO6000", 96),
            (("A100-80GB", "A100-80G-PCIe"), "A100-80GB", 80),
            (("B300", "B300 288 GB"), "B300", 288),
        ):
            for name in names:
                self.assertEqual(gpus.resolve("p", name, ""), gpus.Gpu(model, vram), name)

    def test_ambiguous_bare_names_and_provider_overrides(self):
        cases = (
            ("lambda", "A100", "gpu_1x_a100_sxm4", "A100-40GB", 40),
            ("runpod", "H100", "1x_H100_SECURE", "H100-PCIe", 80),
            ("vast", "H100", "1x-H100_NVL-32-65536", "H100-NVL", 94),
            ("lambda", "H100", "gpu_1x_h100_sxm5", "H100-SXM", 80),
            ("aws", "H100", "p5.4xlarge", "H100-SXM", 80),
            ("azure", "H100", "Standard_NC40ads_H100_v5", "H100-NVL", 94),
            ("lambda", "RTX6000", "gpu_1x_rtx6000", "Quadro-RTX6000", 24),
            ("nebius", "RTX6000", "gpu-rtx6000_1gpu-24vcpu-218gb", "RTXPRO6000", 96),
            ("shadeform", "A100-80GB", "denvr_A100-sxm4-80GB", "A100-80GB-SXM", 80),
            ("runpod", "PRO-6000-MIG-24GB", "1x_PRO-6000-MIG-24GB_SECURE", "RTXPRO6000-MIG-24GB", 24),
            ("mithril", "H200", "ccs-h200.sxm.1x", "H200-SXM", 141),
            ("nebius", "H200", "gpu-h200-sxm_1gpu-16vcpu-200gb", "H200-SXM", 141),
            ("runpod", "H200", "1x_H200_SECURE", "H200", 141),
        )
        for provider, name, instance_type, model, vram in cases:
            self.assertEqual(gpus.resolve(provider, name, instance_type), gpus.Gpu(model, vram), name)

    def test_override_targets_exist(self):
        for _provider, name, _fragment, model in gpus.OVERRIDES:
            self.assertIn(model, gpus.MODELS)
            self.assertIn(name, gpus.ALIASES)
        self.assertEqual(set(gpus.ALIASES.values()), set(gpus.MODELS))


class ProvidersTest(unittest.TestCase):
    def test_provider_list_excludes_modal_and_mithril(self):
        self.assertNotIn("modal", catalog.PROVIDERS)
        self.assertNotIn("mithril", catalog.PROVIDERS)  # auction minimum, no on-demand price
        self.assertEqual(len(catalog.PROVIDERS), 23)
        self.assertEqual(len(set(catalog.PROVIDERS)), 23)
        self.assertTrue(set(catalog.GCP_HOSTS) <= set(gpus.MODELS))


if __name__ == "__main__":
    unittest.main()
