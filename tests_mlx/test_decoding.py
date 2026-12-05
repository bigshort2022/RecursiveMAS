"""Greedy decoding mirrors the PyTorch reference: single HF EOS id and the --ans retry."""

import unittest

import mlx.core as mx

from recursive_mlx.backend import tiny_backend
from recursive_mas.contracts import Budget, Limits
from recursive_mlx.engine import run_sequential
from recursive_mlx.links import InnerLink, OuterLink

EOS, EXTRA_EOS, VOCAB = 1, 9, 32
PIECES = {4: "The answer is 2", 5: " so \\boxed{2}", 7: "2", 8: "}", EXTRA_EOS: "!", 10: " so \\boxed{B}"}
RETRY_IDS = [20, 21, 22, 23, 24]


class StubTokenizer:
    """HF-shaped tokenizer whose mlx_lm-style eos_token_ids holds an id HF does not stop on."""

    eos_token_id = EOS
    eos_token_ids = {EOS, EXTRA_EOS}

    def __init__(self):
        self.encoded = []

    def encode(self, text, **kwargs):
        self.encoded.append((text, kwargs))
        return list(RETRY_IDS)

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(
            "<eos>" if t == EOS and not skip_special_tokens else PIECES.get(t, "")
            for t in tokens
            if not (t == EOS and skip_special_tokens)
        )


def script(backend, tokens, fallback=3):
    """Make the solver emit ``tokens`` in order (then ``fallback``) under argmax."""
    queue, contexts = list(tokens), []
    hidden = backend.hidden

    def record(embeds):
        contexts.append(embeds.shape[1])
        return hidden(embeds)

    def logits(_):
        token = queue.pop(0) if queue else fallback
        return mx.eye(VOCAB)[token].reshape(1, 1, VOCAB)

    backend.hidden, backend.logits = record, logits
    return contexts


def run(solver_tokens, max_tokens=8, max_context=64, tokenizer=None, fallback=3, task="math"):
    roles = {role: tiny_backend() for role in ("planner", "critic", "solver")}
    roles["solver"].tokenizer = tokenizer if tokenizer is not None else StubTokenizer()
    contexts = script(roles["solver"], solver_tokens, fallback)
    inner = {role: InnerLink(8) for role in roles}
    outer = {e: OuterLink(8, 8) for e in ("outer_12", "outer_23", "outer_31")}
    events = []
    result = run_sequential(
        roles,
        inner,
        outer,
        "fixture",
        Budget(Limits(latent_steps=1, max_tokens=max_tokens, max_context=max_context)),
        emit=events.append,
        build_prompt=lambda backend, role, question, incoming: backend.embed([1, 2]),
        task=task,
    )
    return result, events, roles["solver"].tokenizer, contexts


class DecodingTests(unittest.TestCase):
    def test_stops_on_hf_eos_only_not_extra_generation_config_ids(self):
        result, _, _, _ = run([4, EXTRA_EOS, 5, EOS, 6])
        self.assertEqual(result["token_ids"], [4, EXTRA_EOS, 5, EOS])
        self.assertEqual(result["text"], "The answer is 2! so \\boxed{2}")
        self.assertFalse(result["answer_retry"])

    def test_missing_eos_token_id_is_rejected(self):
        tokenizer = StubTokenizer()
        tokenizer.eos_token_id = None
        with self.assertRaisesRegex(ValueError, "eos_token_id"):
            run([4, EOS], tokenizer=tokenizer)

    def test_list_eos_token_id_is_rejected(self):
        tokenizer = StubTokenizer()
        tokenizer.eos_token_id = [EOS, EXTRA_EOS]
        with self.assertRaisesRegex(ValueError, "eos_token_id"):
            run([4, EOS], tokenizer=tokenizer)

    def test_boxed_output_skips_answer_retry(self):
        result, events, tokenizer, _ = run([4, 5, EOS])
        self.assertFalse(result["answer_retry"])
        self.assertEqual(result["retry_token_ids"], [])
        self.assertEqual(tokenizer.encoded, [])
        self.assertEqual(result["text"], "The answer is 2 so \\boxed{2}")
        self.assertEqual(events[-1]["role"], "solver")
        self.assertIs(events[-1]["answer_retry"], False)

    def test_unboxed_output_runs_plain_text_answer_retry(self):
        result, events, tokenizer, contexts = run([4, EOS, 7, 8, EOS])
        self.assertTrue(result["answer_retry"])
        self.assertEqual(result["token_ids"], [4, EOS])
        self.assertEqual(result["retry_token_ids"], [7, 8, EOS])
        prompt = "The answer is 2\nFinal Answer: \\boxed{"
        # Plain-text HF tokenization with default special-token handling.
        self.assertEqual(tokenizer.encoded, [(prompt, {})])
        self.assertEqual(result["text"], prompt + "2}")
        # Retry starts from the tokenized prompt alone: no chat template, latents or links.
        self.assertEqual(contexts[-3:], [len(RETRY_IDS), len(RETRY_IDS) + 1, len(RETRY_IDS) + 2])
        self.assertEqual(
            [(e["role"], e.get("answer_retry")) for e in events[-2:]],
            [("solver", True), ("solver_answer_retry", None)],
        )
        self.assertEqual(events[-1]["output_tokens"], 3)

    def test_answer_retry_stops_on_hf_eos_only(self):
        result, _, _, _ = run([4, EOS, 7, EXTRA_EOS, 8, EOS, 7])
        self.assertEqual(result["retry_token_ids"], [7, EXTRA_EOS, 8, EOS])
        self.assertEqual(
            result["text"], "The answer is 2\nFinal Answer: \\boxed{" + "2!}"
        )

    def test_answer_retry_is_capped_at_sixteen_tokens(self):
        result, _, _, _ = run([4, EOS], fallback=7)
        self.assertEqual(result["retry_token_ids"], [7] * 16)
        self.assertEqual(
            result["text"], "The answer is 2\nFinal Answer: \\boxed{" + "2" * 16
        )

    def test_choice_task_retries_numeric_box_with_final_choice_prompt(self):
        # Reference run_answer_retry_stage: choice datasets retry when no option letter
        # is extractable and append "Final Choice: \\boxed{" instead of the math suffix.
        result, events, tokenizer, _ = run([4, 5, EOS, 7, 8, EOS], task="choice")
        self.assertTrue(result["answer_retry"])
        self.assertEqual(result["token_ids"], [4, 5, EOS])
        self.assertEqual(result["retry_token_ids"], [7, 8, EOS])
        prompt = "The answer is 2 so \\boxed{2}\nFinal Choice: \\boxed{"
        self.assertEqual(tokenizer.encoded, [(prompt, {})])
        self.assertEqual(result["text"], prompt + "2}")
        self.assertEqual(events[-1]["role"], "solver_answer_retry")

    def test_choice_task_skips_retry_when_option_letter_is_boxed(self):
        result, events, tokenizer, _ = run([4, 10, EOS], task="choice")
        self.assertFalse(result["answer_retry"])
        self.assertEqual(tokenizer.encoded, [])
        self.assertEqual(result["text"], "The answer is 2 so \\boxed{B}")
        self.assertEqual(events[-1]["role"], "solver")

    def test_unknown_task_is_rejected_before_execution(self):
        with self.assertRaisesRegex(ValueError, "unsupported sequential task"):
            run([4, EOS], task="code")

    def test_answer_retry_respects_context_budget(self):
        # A 16-token retry over the retry prompt consumes len(prompt) + 16 - 1 positions.
        run([4, EOS], max_tokens=2, max_context=len(RETRY_IDS) + 15)
        with self.assertRaisesRegex(ValueError, "context budget"):
            run([4, EOS], max_tokens=2, max_context=len(RETRY_IDS) + 14)


if __name__ == "__main__":
    unittest.main()
