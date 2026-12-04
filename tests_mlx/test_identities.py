from dataclasses import replace
import unittest


class IdentityTests(unittest.TestCase):
    def test_receipt_identity_binds_inputs_replicate_and_limits_not_evaluator(self):
        from recursive_mas.contracts import (
            EvaluationReference,
            GenerationRun,
            Limits,
            ResolvedProfile,
        )

        profile = ResolvedProfile(
            artifact_hash="a" * 64, runtime_hash="b" * 64, prompt_policy="native-v1"
        )
        original = GenerationRun(profile, "c" * 64, Limits(), replicate="pair-1")
        evaluation = EvaluationReference("d" * 64, "e" * 64, "f" * 64)
        self.assertNotEqual(
            evaluation.id, replace(evaluation, evaluator_hash="1" * 64).id
        )
        self.assertEqual(original.id, GenerationRun(profile, "c" * 64, Limits(), replicate="pair-1").id)
        self.assertEqual(len({
            original.id,
            replace(original, input_hash="3" * 64).id,
            replace(original, replicate="pair-2").id,
            replace(original, limits=Limits(max_tokens=1)).id,
            replace(original, profile=replace(profile, cache="ordinary")).id,
        }), 5)

    def test_qualification_accepts_new_samples_but_not_changed_semantics_or_limits(self):
        from recursive_mas.contracts import GenerationRun, Limits, Qualification, ResolvedProfile

        profile = ResolvedProfile("a" * 64, "b" * 64, "native-v1")
        qual = Qualification(profile, "mac-test", "e" * 64, "f" * 64, Limits(max_tokens=64))
        request = GenerationRun(profile, "c" * 64, Limits(max_tokens=32))
        new_data = replace(request, input_hash="d" * 64, replicate="new")
        self.assertTrue(qual.covers(request, hardware="mac-test"))
        self.assertTrue(qual.covers(new_data, hardware="mac-test"))
        self.assertFalse(qual.covers(request, hardware="different"))
        self.assertFalse(qual.covers(replace(request, limits=Limits(max_tokens=65)), hardware="mac-test"))
        self.assertFalse(qual.covers(replace(request, profile=replace(profile, cache="ordinary")), hardware="mac-test"))
        self.assertNotEqual(qual.key, replace(qual, evaluator_hash="2" * 64).key)
