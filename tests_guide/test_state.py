import copy
import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mas_guide import state as st
from mas_guide.errors import StateError
from mas_guide.variants import sequential_light as sl
from recursive_mas.contracts import identity

INFERENCE = {
    "ssh": "mini",
    "repo": "/Users/me/RecursiveMAS",
    "python": "/Users/me/RecursiveMAS/.venv/bin/python",
    "conversion_python": "/Users/me/convert-env/bin/python",
}
GPU = {"ssh": "gpu-box", "repo": "/home/me/RecursiveMAS", "python": "/home/me/venv/bin/python"}


def mac_hosts():
    return {"inference": dict(INFERENCE), "gpu": None, "mac_only": True}


def gpu_hosts():
    return {"inference": dict(INFERENCE), "gpu": dict(GPU), "mac_only": False}


def smoke_receipt():
    return {
        "schema": 1, "step": "smoke", "host": "inference", "created_at": "2026-11-29T12:00:00Z",
        "inputs": {}, "outputs": {}, "details": {},
    }


class StateErrorAssertions(unittest.TestCase):
    def assertStateError(self, code, fn, *args):
        with self.assertRaises(StateError) as ctx:
            fn(*args)
        self.assertEqual(ctx.exception.code, code, ctx.exception.message)
        self.assertTrue(ctx.exception.message)
        return ctx.exception


class NewStateTest(StateErrorAssertions):
    def test_shape(self):
        state = st.new_state("sequential_light", gpu_hosts())
        self.assertEqual(state["schema"], 1)
        self.assertEqual(state["variant"], "sequential_light")
        self.assertEqual(state["hosts"], gpu_hosts())
        self.assertEqual(list(state["steps"]), list(sl.STEP_IDS))
        for record in state["steps"].values():
            self.assertEqual(record, {"status": "pending", "receipt": None, "quote": None})
        self.assertEqual(state["settings_hash"], identity(dataclasses.asdict(sl.EVAL)))
        self.assertEqual(state["settings_hash"], st.settings_hash())

    def test_mac_only(self):
        state = st.new_state("sequential_light", mac_hosts())
        self.assertIsNone(state["hosts"]["gpu"])
        self.assertTrue(state["hosts"]["mac_only"])

    def test_does_not_alias_input(self):
        hosts = gpu_hosts()
        state = st.new_state("sequential_light", hosts)
        hosts["inference"]["ssh"] = "changed"
        self.assertEqual(state["hosts"]["inference"]["ssh"], "mini")

    def test_unknown_variant(self):
        self.assertStateError("invalid_state", st.new_state, "parallel", mac_hosts())

    def test_step_ids_in_dag_order(self):
        self.assertEqual(
            sl.STEP_IDS,
            (
                "preflight", "smoke", "baseline", "inner_planner", "inner_critic",
                "inner_solver", "outer", "transfer", "evaluation",
            ),
        )


class ValidateStateTest(StateErrorAssertions):
    def setUp(self):
        self.state = st.new_state("sequential_light", gpu_hosts())

    def invalid(self, mutate, code="invalid_state"):
        state = copy.deepcopy(self.state)
        mutate(state)
        return self.assertStateError(code, st.validate_state, state)

    def test_valid(self):
        st.validate_state(self.state)
        st.validate_state(st.new_state("sequential_light", mac_hosts()))

    def test_not_object(self):
        self.assertStateError("invalid_state", st.validate_state, [])

    def test_unknown_schema(self):
        self.invalid(lambda s: s.update(schema=2), "unsupported_schema")
        self.invalid(lambda s: s.pop("schema"), "unsupported_schema")
        self.invalid(lambda s: s.update(schema=True), "unsupported_schema")
        self.invalid(lambda s: s.update(schema="1"), "unsupported_schema")

    def test_unknown_or_missing_top_level_key(self):
        self.invalid(lambda s: s.update(extra=1))
        self.invalid(lambda s: s.pop("steps"))

    def test_mac_only_mismatch(self):
        self.invalid(lambda s: s["hosts"].update(mac_only=True))
        self.invalid(lambda s: s["hosts"].update(gpu=None))
        self.invalid(lambda s: s["hosts"].update(mac_only=0, gpu=None))

    def test_host_records(self):
        self.invalid(lambda s: s["hosts"].update(extra=1))
        self.invalid(lambda s: s["hosts"]["inference"].pop("conversion_python"))
        self.invalid(lambda s: s["hosts"]["gpu"].update(conversion_python="/x/python"))
        self.invalid(lambda s: s["hosts"]["gpu"].update(user="me"))
        self.invalid(lambda s: s["hosts"]["inference"].update(repo="RecursiveMAS"))
        self.invalid(lambda s: s["hosts"]["inference"].update(ssh=""))
        self.invalid(lambda s: s["hosts"]["gpu"].update(python=3))
        self.invalid(lambda s: s["hosts"].update(inference=None))

    def test_steps(self):
        self.invalid(lambda s: s["steps"]["smoke"].update(status="running"))
        self.invalid(lambda s: s["steps"].update(bogus=s["steps"]["smoke"]))
        self.invalid(lambda s: s["steps"].pop("outer"))
        self.invalid(lambda s: s["steps"]["smoke"].update(extra=1))
        self.invalid(lambda s: s["steps"]["smoke"].pop("quote"))
        self.invalid(lambda s: s["steps"]["smoke"].update(receipt="abc"))
        self.invalid(lambda s: s["steps"]["smoke"].update(quote=[1]))
        self.invalid(lambda s: s["steps"].update(smoke="pending"))

    def test_receipt_and_quote_objects_accepted(self):
        state = copy.deepcopy(self.state)
        state["steps"]["smoke"] = {"status": "done", "receipt": smoke_receipt(), "quote": {"b": 2}}
        st.validate_state(state)
        for status in ("pending", "ready", "done", "stale", "failed"):
            state["steps"]["smoke"]["status"] = status
            st.validate_state(state)

    def test_done_step_needs_a_receipt(self):
        self.invalid(lambda s: s["steps"]["smoke"].update(status="done"))
        for status in ("stale", "failed"):
            state = copy.deepcopy(self.state)
            state["steps"]["smoke"]["status"] = status
            st.validate_state(state)

    def test_stored_receipts_are_validated(self):
        def stored(mutate):
            def apply(s):
                receipt = smoke_receipt()
                mutate(receipt)
                s["steps"]["smoke"].update(status="done", receipt=receipt)
            return apply

        error = self.invalid(stored(lambda r: r.pop("outputs")))
        self.assertIn("steps.smoke.receipt", error.message)
        self.invalid(stored(lambda r: r.update(step="baseline")))
        self.invalid(stored(lambda r: r["inputs"].update({"preflight:x": "abc"})))
        self.invalid(stored(lambda r: r["outputs"].update({"/etc/passwd": "0" * 64})))

    def test_variant(self):
        self.invalid(lambda s: s.update(variant="parallel"))

    def test_settings_changed(self):
        self.invalid(lambda s: s.update(settings_hash="0" * 64), "settings_changed")

    def test_settings_hash_tracks_eval(self):
        changed = dataclasses.replace(sl.EVAL, rounds=sl.EVAL.rounds + 1)
        with mock.patch.object(sl, "EVAL", changed):
            self.assertStateError("settings_changed", st.validate_state, self.state)


class PersistenceTest(StateErrorAssertions):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "guide" / "state.json"

    def test_round_trip(self):
        state = st.new_state("sequential_light", gpu_hosts())
        st.save_state(self.path, state)
        self.assertEqual(st.load_state(self.path), state)

    def test_save_refuses_invalid(self):
        state = st.new_state("sequential_light", gpu_hosts())
        state["steps"]["smoke"]["status"] = "bogus"
        self.assertStateError("invalid_state", st.save_state, self.path, state)
        self.assertFalse(self.path.exists())

    def test_load_missing(self):
        self.assertStateError("state_missing", st.load_state, self.path)

    def test_load_corrupt(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{not json")
        self.assertStateError("state_corrupt", st.load_state, self.path)

    def test_load_non_utf8(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"\xff\xfe{")
        self.assertStateError("state_corrupt", st.load_state, self.path)

    def test_load_unknown_schema(self):
        state = st.new_state("sequential_light", mac_hosts())
        state["schema"] = 99
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps(state))
        self.assertStateError("unsupported_schema", st.load_state, self.path)

    def test_load_settings_changed(self):
        state = st.new_state("sequential_light", mac_hosts())
        state["settings_hash"] = "f" * 64
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps(state))
        self.assertStateError("settings_changed", st.load_state, self.path)

    def test_interrupted_write_keeps_previous_state(self):
        old = st.new_state("sequential_light", mac_hosts())
        st.save_state(self.path, old)
        new = copy.deepcopy(old)
        new["steps"]["preflight"]["status"] = "ready"
        with mock.patch("os.replace", side_effect=OSError("simulated crash")):
            with self.assertRaises(OSError):
                st.save_state(self.path, new)
        self.assertEqual(st.load_state(self.path), old)
        self.assertEqual(os.listdir(self.path.parent), ["state.json"])

    def test_state_lock_is_exclusive_and_released(self):
        with st.state_lock(self.path):
            self.assertTrue((self.path.parent / ".state.lock").is_file())
            error = self.assertStateError(
                "state_locked", lambda: st.state_lock(self.path).__enter__()
            )
            self.assertIn(str(self.path), error.message)
        with st.state_lock(self.path):
            pass
        self.assertFalse(self.path.exists())

    def test_default_path(self):
        repo = Path(st.__file__).resolve().parent.parent
        self.assertEqual(st.DEFAULT_STATE_PATH, repo / ".guide" / "state.json")


if __name__ == "__main__":
    unittest.main()
