import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
import urllib.error
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest import mock

from mas_guide import cli, steps
from mas_guide import state as st
from mas_guide.errors import StateError
from mas_guide.quotes import catalog, gpus, quote
from mas_guide.quotes.catalog import CatalogResult, Offer, ProviderStatus
from mas_guide.variants import sequential_light as sl

from tests_guide.test_catalog import fixture
from tests_guide.test_steps import GPU, INFERENCE, critic_unblocked

PRICE_DATE = datetime(2026, 11, 29, 6, 0, tzinfo=timezone.utc)
SAMPLES = 40000
INNER_RISK = "restart re-trains from weights"
OUTER_RISK = "restart begins from zero"
DISCLAIMER = "information only; prices and availability are set by the provider at rental time"


def tp(tflops, bf16=True, unverified=False):
    entry = {"bf16_supported": bf16, "dense_bf16_tflops": tflops, "source": "https://x.test/spec",
             "note": "fixture"}
    if unverified:
        entry["unverified"] = True
    return entry


THROUGHPUT = quote.parse_throughput({
    "schema": 1, "metric": "dense BF16 tensor TFLOPS", "collected_at": "2026-11-29",
    "gpus": {
        "A100-40GB": tp(300),
        "A100-80GB": tp(300),
        "H100-SXM": tp(900),
        "L40S": tp(360),
        "RTXA6000": tp(150),
        "RTX4000-Ada": tp(100, unverified=True),
        "RTXPRO6000-MIG-24GB": tp(None),
        "T4": tp(None, bf16=False),
    },
}, "fixture")


def measured(peak, sec):
    return {"peak_vram_gib": Decimal(str(peak)), "sec_per_sample": Decimal(str(sec)),
            "measured_at": "2026-12-01T10:00:00+00:00", "evidence": "docs/evidence/profile.json"}


def profiles(**by_step):
    """profiles(inner_planner={"A100-80GB": (peak, sec)}, ...)"""
    return quote.parse_profiles({
        "schema": 1,
        "profiles": {
            step: {gpu: measured(*values) for gpu, values in by_gpu.items()}
            for step, by_gpu in by_step.items()
        },
    }, "fixture")


def offer(provider, gpu, price, spot=None, instance=None, region="us-east-1", vram=None):
    return Offer(
        provider, instance or f"{provider}-{gpu}", gpu, 1,
        gpus.MODELS[gpu].vram_gib if vram is None else vram, region,
        Decimal(price), None if spot is None else Decimal(spot),
    )


def result(offers, providers=None):
    return CatalogResult(offers=list(offers), providers=providers or {}, price_date=PRICE_DATE,
                         skipped_accelerators=[])


def status(provider, source, error=None, warning=None):
    return ProviderStatus(provider, source, None if source == "unavailable" else PRICE_DATE,
                          None if source == "unavailable" else 30.0, warning, error, 0, 0, {})


class QuoteStepTest(unittest.TestCase):
    def step(self, offers, step_id="inner_planner", prof=None, samples=SAMPLES, catalog_result=None):
        prof = prof or profiles(**{step_id: {"A100-80GB": (40, "0.45")}})
        return quote.quote_step(step_id, catalog_result or result(offers), prof, THROUGHPUT, samples)

    def test_offer_below_vram_threshold_is_excluded(self):
        # Peak 40 GiB -> 44 GiB needed of the usable 94% of marketed memory: 47 GB gives
        # 44.18 and is enough; 45 GB (above 44 marketed, 42.3 usable) is not.
        q = self.step([
            offer("lambda", "A100-40GB", "1.00"),
            offer("x", "L40S", "1.00", instance="barely-above", vram=45),
            offer("x", "L40S", "1.00", instance="edge", vram=47),
            offer("runpod", "L40S", "1.10"),
        ])
        self.assertEqual(q["status"], "ok")
        self.assertEqual(q["requirement"]["peak_vram_gib"], "40")
        self.assertEqual(q["requirement"]["min_vram_gib"], "44.0")
        self.assertEqual(q["requirement"]["usable_vram_fraction"], "0.94")
        self.assertEqual(q["excluded"], {"vram": 2, "no_bf16": 0, "no_throughput": 0})
        self.assertEqual([r["instance_type"] for r in q["on_demand"]], ["edge", "runpod-L40S"])
        self.assertNotIn("A100-40GB", [r["gpu"] for r in q["on_demand"]])

    def test_requirement_uses_the_largest_measured_peak(self):
        prof = profiles(inner_planner={"A100-80GB": (40, "0.45"), "H100-SXM": (50, "0.2")})
        q = self.step([offer("a", "L40S", "1.00")], prof=prof)
        self.assertEqual(q["requirement"]["min_vram_gib"], "55.0")
        self.assertEqual(q["status"], "no_eligible_offer")
        self.assertEqual(q["excluded"]["vram"], 1)

    def test_measured_runtime_and_label(self):
        q = self.step([offer("lambda", "A100-80GB", "2.00")])
        row = q["on_demand"][0]
        self.assertEqual(row["label"], "measured")
        self.assertNotIn("scaled_from", row)
        self.assertEqual((row["est_hours"], row["est_cost"]), ("5.00", "10.00"))  # 0.45 s x 40000

    def test_scaled_runtime_is_labelled(self):
        # Scaled from the measured A100-80GB (300 TFLOPS) to the H100-SXM (900): 6000 s.
        q = self.step([offer("lambda", "H100-SXM", "3.00")])
        row = q["on_demand"][0]
        self.assertEqual(row["label"], "scaled")
        self.assertEqual(row["scaled_from"], "A100-80GB")
        self.assertEqual((row["est_hours"], row["est_cost"]), ("1.67", "5.00"))

    def test_scaling_uses_the_closest_measured_gpu(self):
        prof = profiles(inner_planner={"A100-80GB": (40, "0.45"), "H100-SXM": (40, "0.2")})
        row = self.step([offer("a", "L40S", "1.00")], prof=prof)["on_demand"][0]
        # L40S (360) is closest to A100-80GB (300): 0.45 x 40000 x 300 / 360 = 15000 s.
        self.assertEqual((row["scaled_from"], row["est_hours"]), ("A100-80GB", "4.17"))

    def test_unverified_throughput_gives_scaled_unverified(self):
        q = self.step([offer("a", "RTX4000-Ada", "0.50")],
                      prof=profiles(inner_planner={"A100-80GB": (10, "0.45")}))
        self.assertEqual(q["on_demand"][0]["label"], "scaled_unverified")
        # An unverified reference taints the scaling just the same.
        q = self.step([offer("a", "L40S", "1.00")],
                      prof=profiles(inner_planner={"RTX4000-Ada": (10, "0.45")}))
        self.assertEqual(q["on_demand"][0]["label"], "scaled_unverified")

    def test_no_bf16_and_unknown_throughput_are_excluded_unless_measured(self):
        offers = [
            offer("gcp", "T4", "0.35"),
            offer("runpod", "RTXPRO6000-MIG-24GB", "0.60"),
            offer("lambda", "RTXA6000", "0.80"),
            Offer("x", "y", "L4", 1, 24, "r", Decimal("0.5"), None),  # not in the fixture table
        ]
        prof = profiles(inner_planner={"A100-80GB": (10, "0.45")})
        q = self.step(offers, prof=prof)
        self.assertEqual(q["excluded"], {"vram": 0, "no_bf16": 1, "no_throughput": 2})
        self.assertEqual([r["gpu"] for r in q["on_demand"]], ["RTXA6000"])
        # A measured model needs no throughput figure, but nothing scales from it either.
        prof = profiles(inner_planner={"RTXPRO6000-MIG-24GB": (10, "0.45")})
        q = self.step(offers, prof=prof)
        self.assertEqual(q["excluded"], {"vram": 0, "no_bf16": 1, "no_throughput": 2})
        labels = {r["gpu"]: r["label"] for r in q["on_demand"]}
        self.assertEqual(labels, {"RTXPRO6000-MIG-24GB": "measured"})

    def test_cost_arithmetic_is_decimal(self):
        # 5 h x 1.299 = 6.495 exactly -> 6.50 (binary floats give 6.4949... -> 6.49).
        q = self.step([offer("a", "A100-80GB", "1.299", spot="0.4333")])
        row, spot = q["on_demand"][0], q["spot"][0]
        self.assertEqual((row["price_hr"], row["est_hours"], row["est_cost"]),
                         ("1.299", "5.00", "6.50"))
        self.assertEqual((spot["price_hr"], spot["est_cost"]), ("0.4333", "2.17"))
        # Half-up, not banker's rounding: 2.5 h x 0.05 = 0.125 -> 0.13 (half-even gives 0.12).
        row = self.step([offer("a", "A100-80GB", "0.05")],
                        prof=profiles(inner_planner={"A100-80GB": (40, "0.225")}))["on_demand"][0]
        self.assertEqual((row["est_hours"], row["est_cost"]), ("2.50", "0.13"))

    def test_top_five_ordering_and_tie_breaks(self):
        # A100-80GB measured at 1 h; RTXA6000 (half the TFLOPS) scales to 2 h.
        prof = profiles(inner_planner={"A100-80GB": (20, "0.09")})
        offers = [
            offer("lambda", "A100-80GB", "2.00", spot="0.50"),  # 2.00
            offer("runpod", "RTXA6000", "1.00", spot="0.30"),  # 2.00, cheaper per hour
            offer("aws", "A100-80GB", "1.50"),  # 1.50
            offer("vast", "A100-80GB", "3.00", spot="0.40"),  # 3.00
            offer("azure", "A100-80GB", "3.00", instance="x-b", region="eu"),
            offer("azure", "A100-80GB", "3.00", instance="x-a", region="us"),
            offer("gcp", "A100-80GB", "4.00", spot="2.00"),
        ]
        q = self.step(offers, prof=prof)
        self.assertEqual(
            [(r["provider"], r["instance_type"]) for r in q["on_demand"]],
            [("aws", "aws-A100-80GB"), ("runpod", "runpod-RTXA6000"),
             ("lambda", "lambda-A100-80GB"), ("azure", "x-a"), ("azure", "x-b")],
        )
        self.assertEqual([r["provider"] for r in q["spot"]], ["vast", "lambda", "runpod", "gcp"])
        self.assertEqual(q["eligible"], 7)

    def test_spot_restart_risk_labels(self):
        offers = [offer("aws", "A100-80GB", "2.00", spot="0.80")]
        outer = self.step(offers, step_id="outer")
        self.assertEqual(outer["spot"][0]["restart_risk"], OUTER_RISK)
        self.assertNotIn("restart_risk", outer["on_demand"][0])
        inner = self.step(offers, step_id="inner_solver")
        self.assertEqual(inner["spot"][0]["restart_risk"], INNER_RISK)

    def test_no_compute_profile(self):
        q = self.step([offer("a", "A100-80GB", "1.00")], step_id="inner_solver",
                      prof=profiles(inner_planner={"A100-80GB": (40, "0.45")}))
        self.assertEqual(q["status"], "no_compute_profile")
        self.assertIn("plan Task 5", q["message"])
        self.assertNotIn("on_demand", q)
        self.assertEqual(q["disclaimer"], DISCLAIMER)
        # An empty per-Step mapping is no profile either.
        q = self.step([], step_id="inner_solver", prof=profiles(inner_solver={}))
        self.assertEqual(q["status"], "no_compute_profile")

    def test_every_quote_shows_price_date_disclaimer_and_catalog_problems(self):
        providers = {
            "aws": status("aws", "unavailable", error="fetch failed: down"),
            "gcp": status("gcp", "cache", error="fetch failed: 500", warning="gcp prices are 9 days old"),
            "lambda": status("lambda", "network"),
        }
        q = self.step([offer("lambda", "A100-80GB", "1.00")],
                      catalog_result=result([offer("lambda", "A100-80GB", "1.00")], providers))
        self.assertEqual(q["price_date"], "2026-11-29T06:00:00+00:00")
        self.assertEqual(q["disclaimer"], DISCLAIMER)
        self.assertEqual(q["catalog"]["unavailable"], [{"provider": "aws", "error": "fetch failed: down"}])
        self.assertEqual(q["catalog"]["warnings"], ["gcp prices are 9 days old"])
        self.assertEqual(q["catalog"]["from_cache_after_error"],
                         [{"provider": "gcp", "age_hours": 30.0, "error": "fetch failed: 500"}])

    def test_role_blocked_step_is_quoted_but_flagged(self):
        offers = [offer("aws", "A100-80GB", "2.00")]
        q = self.step(offers, step_id="inner_critic")
        self.assertEqual(q["status"], "ok")
        self.assertEqual(q["blocked"]["reason"], "role_blocked")
        self.assertEqual(q["blocked"]["roles"], ["critic"])
        self.assertEqual(self.step(offers, step_id="outer")["blocked"]["roles"], ["critic"])
        self.assertNotIn("blocked", self.step(offers, step_id="inner_planner"))
        with critic_unblocked():
            self.assertNotIn("blocked", self.step(offers, step_id="inner_critic"))

    def test_output_is_json(self):
        q = self.step([offer("aws", "A100-80GB", "2.00", spot="1")])
        self.assertEqual(json.loads(json.dumps(q, allow_nan=False)), q)


class QuoteRunTest(unittest.TestCase):
    OFFERS = [
        offer("aws", "A100-80GB", "2.00", spot="0.80"),
        offer("lambda", "A100-80GB", "1.50"),
    ]

    def run_quote(self, prof, offers=None):
        return quote.quote_run(result(self.OFFERS if offers is None else offers), prof, THROUGHPUT,
                               sl.GPU_STEP_SAMPLES)

    def test_total_is_the_sum_of_cheapest_offers_and_missing_lists_the_rest(self):
        prof = profiles(
            inner_planner={"A100-80GB": (20, "0.09")},  # 1 h -> 1.50
            inner_solver={"A100-80GB": (20, "0.18")},  # 2 h -> 3.00
            outer={"H100-NVL": (90, "0.09")},  # 99 GiB: nothing fits
        )
        q = self.run_quote(prof)
        self.assertEqual(q["status"], "incomplete")
        self.assertEqual(q["total_on_demand"], "4.50")
        self.assertEqual([(m["step"], m["reason"]) for m in q["missing"]],
                         [("inner_critic", "no_compute_profile"), ("outer", "no_eligible_offer")])
        self.assertIsNone(q["spot_total"])
        planner = q["steps"]["inner_planner"]
        self.assertEqual(planner["cheapest_on_demand"]["provider"], "lambda")
        self.assertEqual(planner["cheapest_spot"]["provider"], "aws")
        self.assertEqual(list(q["steps"]), ["inner_planner", "inner_critic", "inner_solver", "outer"])
        self.assertEqual(q["steps"]["inner_critic"]["blocked"]["reason"], "role_blocked")
        self.assertEqual(q["disclaimer"], DISCLAIMER)
        self.assertEqual(q["price_date"], "2026-11-29T06:00:00+00:00")

    def test_spot_total_when_every_step_has_a_spot_offer(self):
        prof = profiles(**{s: {"A100-80GB": (20, "0.09")} for s in sl.GPU_STEP_SAMPLES})
        q = self.run_quote(prof)
        self.assertEqual((q["status"], q["missing"]), ("ok", []))
        self.assertEqual(q["total_on_demand"], "6.00")
        self.assertEqual(q["spot_total"]["total"], "3.20")
        self.assertEqual(q["spot_total"]["restart_risk"], OUTER_RISK)
        self.assertEqual(q["steps"]["outer"]["cheapest_spot"]["restart_risk"], OUTER_RISK)

    def test_without_any_profile(self):
        q = quote.quote_run(None, profiles(), THROUGHPUT, sl.GPU_STEP_SAMPLES)
        self.assertEqual(q["status"], "no_compute_profile")
        self.assertIsNone(q["total_on_demand"])
        self.assertIsNone(q["price_date"])
        self.assertEqual(q["disclaimer"], DISCLAIMER)
        self.assertEqual(len(q["missing"]), 4)


class DataFilesTest(unittest.TestCase):
    def test_throughput_covers_every_canonical_gpu_with_sources(self):
        data = json.loads(quote.THROUGHPUT_PATH.read_text())
        self.assertEqual(data["schema"], 1)
        self.assertEqual(set(data["gpus"]), set(gpus.MODELS))
        for gpu, entry in data["gpus"].items():
            with self.subTest(gpu=gpu):
                self.assertTrue(entry["source"].startswith("https://"))
                self.assertTrue(entry["note"])
                if entry["dense_bf16_tflops"] is not None:
                    self.assertTrue(entry["bf16_supported"])
                if not entry["bf16_supported"]:
                    self.assertIsNone(entry["dense_bf16_tflops"])
        loaded = quote.load_throughput()
        self.assertEqual(loaded["B200"].dense_bf16_tflops, Decimal("2200"))
        self.assertEqual(loaded["H200-SXM"].dense_bf16_tflops, Decimal("989.5"))
        self.assertTrue(loaded["RTX4000-Ada"].unverified)
        self.assertFalse(loaded["T4"].bf16_supported)

    def test_committed_compute_profiles_are_empty_until_measured(self):
        self.assertEqual(json.loads(quote.PROFILES_PATH.read_text()), {"schema": 1, "profiles": {}})
        with mock.patch.dict(os.environ, clear=False) as env:
            env.pop(quote.PROFILES_ENV, None)
            self.assertEqual(quote.load_profiles(), {})

    def test_profiles_are_validated_strictly(self):
        good = {"A100-80GB": measured(40, "0.45")}
        bad = [
            {"schema": 2, "profiles": {}},
            {"schema": 1},
            {"schema": 1, "profiles": {}, "extra": 1},
            {"schema": 1, "profiles": {"smoke": good}},
            {"schema": 1, "profiles": {"outer": {"MI300X": measured(40, "0.45")}}},
            {"schema": 1, "profiles": {"outer": {"A100-80GB": {**measured(40, "0.45"), "x": 1}}}},
            {"schema": 1, "profiles": {"outer": {"A100-80GB": measured(0, "0.45")}}},
            {"schema": 1, "profiles": {"outer": {"A100-80GB": measured(40, "-1")}}},
            {"schema": 1, "profiles": {"outer": {"A100-80GB": {**measured(40, "1"), "peak_vram_gib": True}}}},
            {"schema": 1, "profiles": {"outer": {"A100-80GB": {**measured(40, "1"), "sec_per_sample": 0.5}}}},
            {"schema": 1, "profiles": {"outer": {"A100-80GB": measured(81, "0.45")}}},  # > the card
            {"schema": 1, "profiles": {"outer": {"A100-80GB": {**measured(40, "1"), "measured_at": "today"}}}},
            {"schema": 1, "profiles": {"outer": {"A100-80GB": {**measured(40, "1"), "evidence": ""}}}},
        ]
        for data in bad:
            with self.subTest(data=data):
                with self.assertRaises(StateError) as caught:
                    quote.parse_profiles(data, "p.json")
                self.assertEqual(caught.exception.code, "invalid_compute_profiles")
                self.assertIn("p.json", caught.exception.message)
        self.assertEqual(
            quote.parse_profiles({"schema": 1, "profiles": {"outer": good}}, "p")["outer"]["A100-80GB"]
            .sec_per_sample, Decimal("0.45"))

    def test_profiles_file_numbers_are_parsed_as_decimal(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        path = tmp / "p.json"
        path.write_text('{"schema": 1, "profiles": {"outer": {"H100-SXM": {"peak_vram_gib": 61.2,'
                        ' "sec_per_sample": 0.1, "measured_at": "2026-12-01T10:00:00+00:00",'
                        ' "evidence": "e"}}}}')
        profile = quote.load_profiles(path)["outer"]["H100-SXM"]
        self.assertEqual((profile.peak_vram_gib, profile.sec_per_sample),
                         (Decimal("61.2"), Decimal("0.1")))
        path.write_text("{not json")
        with self.assertRaises(StateError) as caught:
            quote.load_profiles(path)
        self.assertEqual(caught.exception.code, "invalid_compute_profiles")
        with self.assertRaises(StateError) as caught:
            quote.load_profiles(tmp / "missing.json")
        self.assertEqual(caught.exception.code, "invalid_compute_profiles")

    def test_throughput_is_validated_strictly(self):
        bad = [
            {"schema": 1, "metric": "m", "collected_at": "d", "gpus": {"MI300X": tp(100)}},
            {"schema": 1, "metric": "m", "collected_at": "d", "gpus": {"T4": tp(100, bf16=False)}},
            {"schema": 1, "metric": "m", "collected_at": "d", "gpus": {"L4": {**tp(100), "source": ""}}},
            {"schema": 1, "metric": "m", "collected_at": "d", "gpus": {"L4": tp(-1)}},
            {"schema": 1, "metric": "m", "collected_at": "d", "gpus": {"L4": {**tp(1), "unverified": False}}},
            {"schema": 1, "metric": "m", "gpus": {}},
        ]
        for data in bad:
            with self.subTest(data=data):
                with self.assertRaises(StateError) as caught:
                    quote.parse_throughput(data, "t.json")
                self.assertEqual(caught.exception.code, "invalid_gpu_throughput")


def fake_fetch(url, timeout):
    provider = url.split("/")[-2]
    if provider in ("aws", "lambda", "runpod", "gcp"):
        return fixture(provider)
    raise urllib.error.HTTPError(url, 404, "Not Found", None, None)


def no_network(*_args, **_kwargs):
    raise AssertionError("must not touch the network")


class QuoteCliTestCase(unittest.TestCase):
    """Fixture profiles via the environment, fixture catalog CSVs instead of the network."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.path = self.tmp / "guide" / "state.json"
        self.profiles = self.tmp / "profiles.json"
        self.profiles.write_text(json.dumps({"schema": 1, "profiles": {
            "inner_planner": {"RTXA6000": {"peak_vram_gib": 20, "sec_per_sample": 0.09,
                                           "measured_at": "2026-12-01T10:00:00+00:00",
                                           "evidence": "fixture"}},
        }}))
        env = mock.patch.dict(os.environ, {quote.PROFILES_ENV: str(self.profiles)})
        env.start()
        self.addCleanup(env.stop)
        fetch = mock.patch.object(catalog, "default_fetch", fake_fetch)
        fetch.start()
        self.addCleanup(fetch.stop)

    def fresh(self, done=()):
        state = st.new_state("sequential_light", {
            "inference": dict(INFERENCE), "gpu": dict(GPU), "mac_only": False,
        })
        steps.refresh(state)
        for step_id in done:
            steps.record_receipt(state, step_id, {
                "schema": 1, "step": step_id, "host": "workstation",
                "created_at": "2026-11-29T12:00:00Z", "inputs": {}, "outputs": {}, "details": {},
            })
        st.save_state(self.path, state)
        return state

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main([*argv, "--state", str(self.path)])
        text = out.getvalue()
        self.assertEqual(text.count("\n"), 1, text)
        return code, json.loads(text)


class QuoteCliTest(QuoteCliTestCase):
    def test_step_quote_is_saved_into_the_state(self):
        self.fresh()
        code, out = self.run_cli("quote", "inner_planner")
        self.assertEqual(code, 0, out)
        q = out["quote"]
        self.assertEqual((q["step"], q["status"]), ("inner_planner", "ok"))
        self.assertEqual(q["disclaimer"], DISCLAIMER)
        self.assertEqual(q["compute_profiles"], str(self.profiles))
        self.assertTrue(q["on_demand"])
        # Measured on the RTX A6000 (1 h); faster boards are scaled from it and win.
        self.assertEqual({r["scaled_from"] for r in q["on_demand"]}, {"RTXA6000"})
        saved = st.load_state(self.path)
        self.assertEqual(saved["steps"]["inner_planner"]["quote"], q)
        self.assertEqual([s for s in sl.STEP_IDS if saved["steps"][s]["quote"] is not None],
                         ["inner_planner"])
        self.assertTrue((self.path.parent / "catalog" / "lambda.csv").is_file())

    def test_whole_run_quote_saves_nothing(self):
        self.fresh()
        before = self.path.read_bytes()
        code, out = self.run_cli("quote")
        self.assertEqual(code, 0, out)
        q = out["quote"]
        self.assertEqual(q["status"], "incomplete")
        self.assertEqual(q["steps"]["inner_planner"]["status"], "ok")
        self.assertEqual([m["step"] for m in q["missing"]], ["inner_critic", "inner_solver", "outer"])
        self.assertEqual(self.path.read_bytes(), before)

    def test_committed_empty_profiles_need_no_network(self):
        self.fresh()
        with mock.patch.dict(os.environ) as env, \
                mock.patch.object(catalog, "default_fetch", no_network):
            env.pop(quote.PROFILES_ENV)
            code, out = self.run_cli("quote")
        self.assertEqual(code, 0, out)
        self.assertEqual(out["quote"]["status"], "no_compute_profile")
        self.assertEqual({s["status"] for s in out["quote"]["steps"].values()}, {"no_compute_profile"})

    def test_non_gpu_and_unknown_steps_are_errors(self):
        self.fresh()
        before = self.path.read_bytes()
        for step_id, error in (("smoke", "not_a_gpu_step"), ("nope", "unknown_step")):
            with self.subTest(step=step_id):
                code, out = self.run_cli("quote", step_id)
                self.assertEqual((code, out["error"]["code"]), (1, error), out)
        self.assertEqual(self.path.read_bytes(), before)

    def test_invalid_profiles_file_is_an_error(self):
        self.fresh()
        self.profiles.write_text('{"schema": 1, "profiles": {"outer": {"MI300X": {}}}}')
        code, out = self.run_cli("quote", "outer")
        self.assertEqual((code, out["error"]["code"]), (1, "invalid_compute_profiles"), out)

    def test_quote_without_state(self):
        code, out = self.run_cli("quote")
        self.assertEqual((code, out["error"]["code"]), (1, "state_missing"))

    def test_next_shows_a_stored_quote_without_network(self):
        self.fresh(done=("preflight",))
        code, out = self.run_cli("quote", "inner_planner")
        self.assertEqual(code, 0, out)
        stored = out["quote"]
        with mock.patch.object(catalog, "default_fetch", no_network), \
                mock.patch.object(catalog, "load_offers", no_network):
            code, out = self.run_cli("next")
        self.assertEqual(code, 0, out)
        actions = {a["step"]: a for a in out["actions"]}
        planner = actions["inner_planner"]
        self.assertEqual(planner["quote"], {
            "status": "ok",
            "price_date": stored["price_date"],
            "disclaimer": DISCLAIMER,
            "cheapest_on_demand": stored["on_demand"][0],
            "cheapest_spot": stored["spot"][0] if stored["spot"] else None,
        })
        self.assertNotIn("quote_hint", planner)
        solver = actions["inner_solver"]
        self.assertNotIn("quote", solver)
        self.assertEqual(solver["quote_hint"]["command"],
                         f"python -m mas_guide quote inner_solver --state {self.path}")
        self.assertIn("information only", solver["quote_hint"]["message"])
        self.assertNotIn("quote_hint", actions["smoke"])

    def test_next_summarises_a_stored_quote_without_offers(self):
        self.fresh(done=("preflight",))
        with mock.patch.dict(os.environ) as env:
            env.pop(quote.PROFILES_ENV)
            self.run_cli("quote", "inner_solver")
        code, out = self.run_cli("next")
        action = {a["step"]: a for a in out["actions"]}["inner_solver"]
        summary = action["quote"]
        self.assertEqual(summary["status"], "no_compute_profile")
        self.assertIn("plan Task 5", summary["message"])
        self.assertIsNone(summary["cheapest_on_demand"])
        # A Quote without Offers is worth redoing: the command comes along with the summary.
        self.assertEqual(action["quote_hint"]["command"],
                         f"python -m mas_guide quote inner_solver --state {self.path}")

    def test_next_keeps_exclusion_counts_of_a_quote_with_no_eligible_offer(self):
        self.fresh(done=("preflight",))
        self.profiles.write_text(json.dumps({"schema": 1, "profiles": {
            "inner_planner": {"H100-NVL": {"peak_vram_gib": 90, "sec_per_sample": 0.09,
                                           "measured_at": "2026-12-01T10:00:00+00:00",
                                           "evidence": "fixture"}},
        }}))
        code, out = self.run_cli("quote", "inner_planner")
        self.assertEqual((code, out["quote"]["status"]), (0, "no_eligible_offer"), out)
        excluded = out["quote"]["excluded"]
        self.assertGreater(excluded["vram"], 0)
        code, out = self.run_cli("next")
        action = {a["step"]: a for a in out["actions"]}["inner_planner"]
        self.assertEqual(action["quote"]["status"], "no_eligible_offer")
        self.assertEqual(action["quote"]["excluded"], excluded)
        self.assertIsNone(action["quote"]["cheapest_on_demand"])
        self.assertEqual(action["quote_hint"]["command"],
                         f"python -m mas_guide quote inner_planner --state {self.path}")


if __name__ == "__main__":
    unittest.main()
