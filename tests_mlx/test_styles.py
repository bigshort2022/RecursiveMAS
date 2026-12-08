import importlib.util
import unittest
from dataclasses import replace

from recursive_mas.contracts import Budget, Limits
from recursive_mas.prompts import (
    DELIBERATION_FEEDBACK_SLOT,
    DELIBERATION_REFLECTOR_SLOT,
    DISTILL_EXPERT_SLOT,
    DISTILL_FEEDBACK_SLOT,
    HIE_CODE_EXPERT_SLOT,
    HIE_MATH_EXPERT_SLOT,
    HIE_SCIENCE_EXPERT_SLOT,
    get_system_prompt,
)


def budget(rounds=2, max_tokens=6):
    return Budget(Limits(rounds=rounds, latent_steps=2, max_tokens=max_tokens))


class NumericsFixture:
    """Independent tiny arithmetic model: each incoming latent changes its recipient's result."""

    def __init__(self, edge_offsets):
        from recursive_mlx.styles import StyleNumerics

        self.edge_offsets = edge_offsets
        self.trace = []
        self.prompts = []
        self.numerics = StyleNumerics(self.embed, self.latent, self.map_latent, self.decode)

    def embed(self, stage, prompt, budget):
        self.prompts.append((stage, prompt))
        if prompt.slots:
            return tuple(latent for _, latent in prompt.slots)
        return ({"math": 2, "code": 3, "science": 5, "expert": 2, "reflector": 2}[stage.role],)

    def latent(self, stage, embeds, budget):
        self.trace.append((stage.round, stage.role, stage.phase, embeds))
        return sum(embeds) + 1

    def map_latent(self, stage, edge, latent):
        self.trace.append((edge, latent))
        return latent + self.edge_offsets[edge]

    def decode(self, stage, embeds, max_new_tokens, budget, stop_on_tool):
        from recursive_mlx.styles import Decoded

        self.trace.append((stage.round, stage.role, stage.phase, embeds))
        return Decoded((sum(embeds),), "  answer  ")


class StyleTransitionTests(unittest.TestCase):
    def test_mixture_routes_three_distinct_edges_and_decodes_before_feedback_each_round(self):
        from recursive_mlx.styles.mixture import run_mixture

        fixture = NumericsFixture({
            "outer_1s": 100, "outer_2s": 200, "outer_3s": 300,
            "outer_s1": 10, "outer_s2": 20, "outer_s3": 30,
        })
        result = run_mixture("Question", budget(), numerics=fixture.numerics, mas_task="choice")
        self.assertEqual(result.token_ids, (2505,))
        self.assertEqual(result.text, "answer")
        self.assertEqual(fixture.trace, [
            (1, "math", "latent", (2,)), ("outer_1s", 3),
            (1, "code", "latent", (3,)), ("outer_2s", 4),
            (1, "science", "latent", (5,)), ("outer_3s", 6),
            (1, "summarizer", "decode", (103, 204, 306)),
            (1, "summarizer", "feedback", (103, 204, 306)),
            ("outer_s1", 614), ("outer_s2", 614), ("outer_s3", 614),
            (2, "math", "latent", (624,)), ("outer_1s", 625),
            (2, "code", "latent", (634,)), ("outer_2s", 635),
            (2, "science", "latent", (644,)), ("outer_3s", 645),
            (2, "summarizer", "decode", (725, 835, 945)),
        ])
        final = fixture.prompts[-1][1]
        self.assertEqual(final.slots, (
            (HIE_MATH_EXPERT_SLOT, 725), (HIE_CODE_EXPERT_SLOT, 835), (HIE_SCIENCE_EXPERT_SLOT, 945),
        ))
        self.assertIn("\\boxed{A}", final.user)

    def test_distillation_inference_keeps_both_roles_but_only_decodes_final_round(self):
        from recursive_mlx.styles.distillation import run_distillation

        fixture = NumericsFixture({"outer_el": 100, "outer_le": 10})
        result = run_distillation("Question", budget(), numerics=fixture.numerics)
        self.assertEqual(result.token_ids, (215,))
        self.assertEqual(fixture.trace, [
            (1, "expert", "latent", (2,)), ("outer_el", 3),
            (1, "learner", "feedback", (103,)), ("outer_le", 104),
            (2, "expert", "latent", (114,)), ("outer_el", 115),
            (2, "learner", "decode", (215,)),
        ])
        self.assertEqual([prompt.slots for _, prompt in fixture.prompts], [
            (), ((DISTILL_EXPERT_SLOT, 103),), ((DISTILL_FEEDBACK_SLOT, 114),), ((DISTILL_EXPERT_SLOT, 215),),
        ])

    def test_deliberation_replays_only_the_final_toolcaller_under_one_token_budget(self):
        from recursive_mlx.styles import Decoded
        from recursive_mlx.styles.deliberation import FrozenToolResult, run_deliberation

        fixture = NumericsFixture({"outer_rt": 100, "outer_tr": 10})
        calls = []
        frozen = FrozenToolResult("search", "fixture key", "literal </result> <python>fixture text</python>")
        prefix = "Check <SEARCH>fixture key</SEARCH> <result> literal < /result> <python>fixture text</python> </result>"

        def decode(stage, embeds, remaining, budget, stop_on_tool):
            calls.append((stage.round, stage.role, embeds, remaining, stop_on_tool))
            if len(calls) == 1:
                return Decoded((5, 6), "Check <SEARCH>fixture key</SEARCH> discard on stop")
            return Decoded((7, 8, 9), " thus \\boxed{2} ")

        result = run_deliberation(
            "Question", budget(max_tokens=5), numerics=replace(fixture.numerics, decode=decode),
            frozen_results=(frozen,),
        )
        self.assertEqual(result, Decoded((5, 6, 7, 8, 9), prefix + " thus \\boxed{2}"))
        self.assertEqual(calls, [(2, "toolcaller", (215,), 5, True), (2, "toolcaller", (215,), 3, True)])
        self.assertEqual(fixture.trace, [
            (1, "reflector", "latent", (2,)), ("outer_rt", 3),
            (1, "toolcaller", "feedback", (103,)), ("outer_tr", 104),
            (2, "reflector", "latent", (114,)), ("outer_rt", 115),
        ])
        self.assertEqual([prompt.slots for _, prompt in fixture.prompts], [
            (), ((DELIBERATION_REFLECTOR_SLOT, 103),), ((DELIBERATION_FEEDBACK_SLOT, 114),),
            ((DELIBERATION_REFLECTOR_SLOT, 215),), ((DELIBERATION_REFLECTOR_SLOT, 215),),
        ])
        self.assertEqual({prompt.system for _, prompt in fixture.prompts}, {get_system_prompt("deliberation")})
        self.assertEqual([prompt.assistant_prefix for _, prompt in fixture.prompts], ["", "", "", "", prefix])

    def test_deliberation_without_frozen_results_is_unsupported_before_any_stage(self):
        from recursive_mlx.styles import UnsupportedStyleError
        from recursive_mlx.styles.deliberation import run_deliberation

        fixture = NumericsFixture({})
        with self.assertRaisesRegex(UnsupportedStyleError, "broker"):
            run_deliberation("Question", budget(), numerics=fixture.numerics)
        self.assertEqual(fixture.prompts, [])

    def test_unrecorded_tool_call_cannot_fall_back_to_live_execution(self):
        from recursive_mlx.styles import Decoded, UnsupportedStyleError
        from recursive_mlx.styles.deliberation import FrozenToolResult, run_deliberation

        fixture = NumericsFixture({"outer_rt": 100})

        def decode(*args):
            return Decoded((5,), "<python>unrecorded fixture request</python>")

        with self.assertRaisesRegex(UnsupportedStyleError, "does not match"):
            run_deliberation(
                "Question", budget(rounds=1), numerics=replace(fixture.numerics, decode=decode),
                frozen_results=(FrozenToolResult("python", "different fixture", "2"),),
            )

    def test_unsupported_task_and_reserved_slot_rejected_before_embedding(self):
        from recursive_mlx.styles import UnsupportedStyleError
        from recursive_mlx.styles.distillation import run_distillation

        fixture = NumericsFixture({})
        with self.assertRaisesRegex(UnsupportedStyleError, "math and choice"):
            run_distillation("Question", budget(), numerics=fixture.numerics, mas_task="code")
        with self.assertRaisesRegex(UnsupportedStyleError, "numerical callbacks"):
            run_distillation("Question", budget())
        with self.assertRaisesRegex(ValueError, "reserved latent-slot"):
            run_distillation(DISTILL_FEEDBACK_SLOT, budget(), numerics=fixture.numerics)
        self.assertEqual(fixture.prompts, [])


class NativeStyleTests(unittest.TestCase):
    def test_native_distillation_reapplies_inner_to_raw_rollout_before_outer_and_slot_cast(self):
        import mlx.core as mx
        from types import SimpleNamespace

        from recursive_mlx.styles import native_numerics
        from recursive_mlx.styles.distillation import run_distillation

        class Tokenizer:
            eos_token_id = 0

            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
                return [2, 3] if tokenize else "<" + messages[1]["content"] + ">"

            def encode(self, text, *, add_special_tokens):
                return [4 if text.startswith("<") else 5]

            def decode(self, tokens, *, skip_special_tokens):
                return "  answer  "

        class Model:
            width = 1
            tokenizer = Tokenizer()

            def __init__(self, dtype):
                self.dtype = dtype
                self.inputs = []

            def embed(self, token_ids):
                return mx.array(token_ids, dtype=self.dtype)[None, :, None]

            def hidden(self, embeds):
                self.inputs.append((embeds.dtype, embeds[0, :, 0].tolist()))
                return mx.cumsum(embeds, axis=1)

            def logits(self, hidden):
                return mx.concatenate((hidden, 10 - hidden), axis=-1)

        class Link:
            def __init__(self, factor, dtype=mx.float32):
                self.proj1 = SimpleNamespace(weight=mx.array(factor, dtype=dtype))

            def __call__(self, x):
                return x * self.proj1.weight

        with mx.stream(mx.cpu):
            expert, learner = Model(mx.float32), Model(mx.float16)
            packed = []
            numerical = native_numerics(
                {"expert": expert, "learner": learner}, {"expert": Link(2)}, {"outer_el": Link(3, mx.float16)},
                observe=lambda stage, row: packed.append((stage.role, row["consumed_positions"])),
            )
            slot_dtypes = []

            def embed(stage, prompt, budget):
                slot_dtypes.extend(array.dtype for _, array in prompt.slots)
                return numerical.embed(stage, prompt, budget)

            result = run_distillation("Question", budget(rounds=1), numerics=replace(numerical, embed=embed))
        self.assertEqual(expert.inputs, [(mx.float32, [2, 3]), (mx.float32, [2, 3, 10])])
        self.assertEqual(learner.inputs, [(mx.float16, [4, 30, 90, 5])])
        self.assertEqual(slot_dtypes, [mx.float32])
        self.assertEqual(packed, [("expert", 3), ("learner", 4)])
        self.assertEqual(result.token_ids, (0,))
        self.assertEqual(result.text, "answer")

    def test_style_final_output_runs_the_reference_task_answer_retry(self):
        """Oracle: inference_mas.run_answer_retry_stage appends 'Final Answer/Choice: \\boxed{' and
        decodes at most 16 greedy tokens only when no boxed answer (math) or option letter (choice) exists."""
        import mlx.core as mx
        from types import SimpleNamespace

        from recursive_mlx.benchmark.measure import _arm_result
        from recursive_mlx.runner import execute_sample

        pieces = {1: "so the answer is 42", 2: "\\boxed{42}", 3: "\\boxed{B}", 4: "42", 5: "}", 6: "B"}

        class Tokenizer:
            eos_token_id = 0

            def __init__(self):
                self.encoded = []

            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
                return [2, 3] if tokenize else "<" + messages[1]["content"] + ">"

            def encode(self, text, *, add_special_tokens=True):
                self.encoded.append(text)
                return [4 if text.startswith("<") else 5]

            def decode(self, tokens, *, skip_special_tokens):
                return "".join(pieces.get(token, "") for token in tokens)

        class Model:
            width = 1

            def __init__(self, script=()):
                self.tokenizer, self.script = Tokenizer(), list(script)

            def embed(self, token_ids):
                return mx.array(token_ids, dtype=mx.float32)[None, :, None]

            def hidden(self, embeds):
                return mx.cumsum(embeds, axis=1)

            def logits(self, hidden):
                return mx.eye(8)[self.script.pop(0)].reshape(1, 1, 8)

        class Link:
            proj1 = SimpleNamespace(weight=mx.array(1.0))

            def __call__(self, x):
                return x

        cases = (
            ("math", [1, 0], [4, 5, 0], "so the answer is 42\nFinal Answer: \\boxed{"),
            ("math", [2, 0], [], None),
            ("choice", [2, 0], [6, 5, 0], "\\boxed{42}\nFinal Choice: \\boxed{"),
            ("choice", [3, 0], [], None),
        )
        limits = Limits(rounds=1, latent_steps=2, max_tokens=6)
        arm = SimpleNamespace(backend="mlx", cache="uncached", compile_selection=False, chunk_size=None,
                              solver_only=False)
        from recursive_mas.catalog import FINAL_ROLE, style_topology

        for style in ("distillation", "mixture", "deliberation"):
            frozen = SimpleNamespace(arms={"candidate": arm}, limits=limits, style=style)
            names, edges = style_topology(style)
            final_role = FINAL_ROLE[style]
            for task, decoded, retried, prompt in cases:
                with self.subTest(style=style, task=task, decoded=decoded), mx.stream(mx.cpu):
                    roles = {name: Model() for name in names}
                    roles[final_role] = final = Model([*decoded, *retried])
                    result = execute_sample(roles, dict.fromkeys(names, Link()), dict.fromkeys(edges, Link()),
                                            "Question", Budget(limits), style=style, task=task,
                                            frozen_results=[] if style == "deliberation" else None)
                    self.assertEqual(result["token_ids"], decoded)
                    self.assertEqual(result["retry_token_ids"], retried)
                    self.assertIs(result["answer_retry"], prompt is not None)
                    retry_role = f"{final_role}_answer_retry"
                    if prompt is None:
                        self.assertEqual(result["text"], pieces[decoded[0]])
                        self.assertNotIn(retry_role, [s["role"] for s in result["stages"]])
                    else:
                        self.assertEqual(final.tokenizer.encoded[-1], prompt)
                        self.assertEqual(result["text"], prompt + "".join(pieces[t] for t in retried if t))
                        last = result["stages"][-1]
                        self.assertEqual((last["role"], last["output_tokens"]), (retry_role, len(retried)))
                    _arm_result(frozen, SimpleNamespace(arm="candidate"), result)

    def test_open_tool_tag_replay_beyond_six_chunks_is_a_valid_benchmark_result(self):
        """Oracle: inference_mas_deliberation.py:1013-1019 starts a new chunk while a tool tag is unclosed, with no
        tool round, until max_tokens; each chunk consumes at least its EOS, so chunks never exceed max_tokens."""
        import mlx.core as mx
        from types import SimpleNamespace

        from recursive_mas.catalog import style_topology
        from recursive_mlx.benchmark.measure import _arm_result, _work
        from recursive_mlx.runner import execute_sample

        class Tokenizer:
            eos_token_id = 0

            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
                return [2, 3] if tokenize else "<" + messages[1]["content"] + ">"

            def encode(self, text, *, add_special_tokens=True):
                return [4 if text.startswith("<") else 5]

            def decode(self, tokens, *, skip_special_tokens):
                return "".join({7: "<python> x=", 4: "42", 5: "}"}.get(token, "") for token in tokens)

        class Model:
            width = 1

            def __init__(self, script=()):
                self.tokenizer, self.script = Tokenizer(), list(script)

            def embed(self, token_ids):
                return mx.array(token_ids, dtype=mx.float32)[None, :, None]

            def hidden(self, embeds):
                return mx.cumsum(embeds, axis=1)

            def logits(self, hidden):
                return mx.eye(8)[self.script.pop(0)].reshape(1, 1, 8)

        class Link:
            proj1 = SimpleNamespace(weight=mx.array(1.0))

            def __call__(self, x):
                return x

        limits = Limits(rounds=1, latent_steps=2, max_tokens=16)
        arm = SimpleNamespace(backend="mlx", cache="uncached", compile_selection=False, chunk_size=None,
                              solver_only=False)
        names, edges = style_topology("deliberation")
        with mx.stream(mx.cpu):
            roles = {"reflector": Model(), "toolcaller": Model([7, 0] * 8 + [4, 5, 0])}
            result = execute_sample(roles, dict.fromkeys(names, Link()), dict.fromkeys(edges, Link()), "Question",
                                    Budget(limits), style="deliberation", task="math", frozen_results=[])
        decode = [s for s in result["stages"] if s["phase"] == "decode" and s["role"] == "toolcaller"]
        self.assertEqual((len(decode), [s["output_tokens"] for s in decode]), (8, [2] * 8))
        self.assertEqual((result["token_ids"], result["retry_token_ids"]), ([7, 0] * 8, [4, 5, 0]))
        frozen = SimpleNamespace(arms={"candidate": arm}, limits=limits, style="deliberation")
        _arm_result(frozen, SimpleNamespace(arm="candidate"), result)
        self.assertEqual(_work(result)["completed_output_tokens"], 19)
        over = SimpleNamespace(arms={"candidate": arm}, limits=replace(limits, max_tokens=7), style="deliberation")
        none = {**result, "stages": [s for s in result["stages"] if s not in decode]}
        for protocol, receipt in ((over, result), (frozen, none)):
            with self.subTest(max_tokens=protocol.limits.max_tokens, stages=len(receipt["stages"])):
                with self.assertRaisesRegex(ValueError, "invalid number of style decode stages"):
                    _arm_result(protocol, SimpleNamespace(arm="candidate"), receipt)

    def test_native_tool_tag_window_follows_reference_and_reencodes_frozen_assistant_prefix(self):
        import mlx.core as mx

        from recursive_mlx.styles import Decoded, native_numerics
        from recursive_mlx.styles.deliberation import FrozenToolResult, run_deliberation

        class Tokenizer:
            eos_token_id = 0

            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
                return [2, 3] if tokenize else "<" + messages[1]["content"] + ">"

            def encode(self, text, *, add_special_tokens):
                if text == tool_prefix:
                    return [6, 7]
                if tool_prefix in text:
                    return [5, 5, 5]
                return [4 if text.startswith("<") else 5]

            def decode(self, tokens, *, skip_special_tokens):
                pieces = {9: closing_piece, 8: " done"}
                return "".join(pieces.get(token, "") for token in tokens)

        class Model:
            width = 1
            tokenizer = Tokenizer()

            def embed(self, token_ids):
                return mx.array(token_ids, dtype=mx.float32)[None, :, None]

            def hidden(self, embeds):
                return mx.full(embeds.shape, embeds.shape[1])

            def logits(self, hidden):
                selected = mx.where(hidden == 4, 9, mx.where(hidden == 6, 8, 0))
                return mx.where(mx.arange(10) == selected, 1, 0)

        closed_call = "<search>fixture key</search>"
        cases = (
            (closed_call, closed_call + " <result> frozen value </result>",
             (FrozenToolResult("search", "fixture key", "frozen value"),)),
            ("</search>", "</search>", ()),
        )
        for closing_piece, tool_prefix, results in cases:
            with self.subTest(closing_piece=closing_piece), mx.stream(mx.cpu):
                model, consumed = Model(), []
                native = native_numerics(
                    {"reflector": model, "toolcaller": model}, {}, {},
                    observe=lambda stage, row: consumed.append(row["consumed_positions"]),
                )
                numerical = replace(
                    native, latent=lambda stage, embeds, budget: mx.ones((1, 2, 1)),
                    map_latent=lambda stage, edge, own: own,
                )
                result = run_deliberation("Question", budget(rounds=1), numerics=numerical, frozen_results=results)
                # The tag token is generated at index 0, inside the 4-position prompt window the reference's
                # stopping criterion skips, so the first chunk runs to EOS and both tokens are charged.
                if results:
                    self.assertEqual(result, Decoded((9, 0, 8, 0), tool_prefix + " done"))
                    self.assertEqual(consumed, [5, 7])
                else:
                    self.assertEqual(result, Decoded((9, 0), tool_prefix))
                    self.assertEqual(consumed, [5])

    def test_tool_tag_stop_holding_a_generation_config_eos_ends_the_replay_like_the_reference(self):
        """Oracle: inference_mas_deliberation.py:487-499 collects tokenizer and generation_config EOS ids, :565 marks
        a chunk finished when any of them was generated, and :1020 ends the sample on a finished chunk that held no
        tool call and no unclosed tag, even though generation itself only stopped at the closing tag."""
        import mlx.core as mx

        from recursive_mlx.styles import Decoded, native_numerics
        from recursive_mlx.styles.deliberation import run_deliberation

        pieces = {1: "a ", 3: "</search>", 4: " b"}
        special = {0, 2}

        class Tokenizer:
            eos_token_id = 0

            def __init__(self, eos_token_ids):
                if eos_token_ids is not None:
                    self.eos_token_ids = eos_token_ids

            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
                return [6, 6] if tokenize else "<" + messages[1]["content"] + ">"

            def encode(self, text, *, add_special_tokens):
                return [6 if text.startswith("<") else 5]

            def decode(self, tokens, *, skip_special_tokens):
                return "".join(pieces.get(t, "") for t in tokens if not (skip_special_tokens and t in special))

        class Model:
            width = 1

            def __init__(self, eos_token_ids, script):
                self.tokenizer, self.script = Tokenizer(eos_token_ids), list(script)

            def embed(self, token_ids):
                return mx.array(token_ids, dtype=mx.float32)[None, :, None]

            def hidden(self, embeds):
                return embeds

            def logits(self, hidden):
                return mx.where(mx.arange(7) == self.script.pop(0), 1.0, 0.0)[None, None]

        # Prompt of four positions; the closing tag lands at index 5, inside the stopping window.
        script = (1, 1, 1, 1, 2, 3, 4, 0)
        cases = (({0, 2}, Decoded((1, 1, 1, 1, 2, 3), "a a a a </search>")),
                 ({0}, Decoded((1, 1, 1, 1, 2, 3, 4, 0), "a a a a </search> b")),
                 (None, Decoded((1, 1, 1, 1, 2, 3, 4, 0), "a a a a </search> b")))
        for eos_token_ids, expected in cases:
            with self.subTest(eos_token_ids=eos_token_ids), mx.stream(mx.cpu):
                model = Model(eos_token_ids, script)
                native = native_numerics({"reflector": model, "toolcaller": model}, {}, {})
                numerical = replace(native, latent=lambda stage, embeds, budget: mx.ones((1, 2, 1)),
                                    map_latent=lambda stage, edge, own: own)
                result = run_deliberation("Question", budget(rounds=1, max_tokens=12), numerics=numerical,
                                          frozen_results=())
                self.assertEqual(result, expected)

    # Observed with the pinned reference (requirements-mlx-parity.lock.txt: torch 2.14.0, transformers 5.16.1)
    # by driving inference_mas_deliberation.generate_batch_from_embeds with these scripted greedy tokens:
    # (prompt positions, scripted tokens, chunk budget, charged tokens, stopped for a tool tag).
    _WORDS = ("[UNK]", "<eos>", "a", "b", "<search>", "</search>", "q")
    _EARLY = ("<search>", "q", "</search>", "a", "b", "a", "b", "a", "<eos>")
    _LATE = ("a", "a", "a", "<search>", "q", "</search>", "b", "<eos>")
    _TAG_WINDOW = (
        (1, _EARLY, 32, 3, True), (2, _EARLY, 32, 3, True), (3, _EARLY, 32, 9, False), (20, _EARLY, 32, 9, False),
        (20, ("<search>", "q", "</search>") + ("a",) * 40, 7, 7, False),
        (3, _LATE, 32, 6, True), (4, _LATE, 32, 6, True), (6, _LATE, 32, 8, False),
    )

    def _mlx_tool_chunk(self, prompt, script, budget_tokens):
        import mlx.core as mx

        from recursive_mlx.engine import _select_token
        from recursive_mlx.styles.deliberation import _stop_at_tool_tag

        words = self._WORDS
        steps = []

        class Tokenizer:
            def decode(self, tokens, *, skip_special_tokens):
                return " ".join(words[t] for t in tokens)

        class Scripted:
            width = 1
            tokenizer = Tokenizer()

            def embed(self, token_ids):
                return mx.zeros((1, len(token_ids), 1))

            def hidden(self, embeds):
                return embeds

            def logits(self, hidden):
                token = words.index(script[min(len(steps), len(script) - 1)])
                steps.append(token)
                return mx.where(mx.arange(len(words)) == token, 1.0, 0.0)[None, None].astype(mx.float32)

        with mx.stream(mx.cpu):
            return _stop_at_tool_tag(Scripted(), mx.zeros((1, prompt, 1)), budget_tokens, words.index("<eos>"),
                                     Budget(Limits(max_context=256)), cached=False, chunk_size=None,
                                     observe=None, select_token=_select_token)

    def test_tool_tag_window_matches_the_observed_pinned_reference(self):
        for prompt, script, budget_tokens, charged, stopped in self._TAG_WINDOW:
            with self.subTest(prompt=prompt, script=script, budget=budget_tokens):
                tokens, stopped_on_tool = self._mlx_tool_chunk(prompt, script, budget_tokens)
                self.assertEqual([self._WORDS[t] for t in tokens], list(script[:charged]))
                self.assertEqual(stopped_on_tool, stopped)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "pinned PyTorch reference environment unavailable")
    def test_tool_tag_window_matches_the_live_pinned_reference(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        from inference.inference_utils.inference_mas_deliberation import generate_batch_from_embeds

        words = self._WORDS
        raw = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
        raw.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="<eos>",
                                            pad_token="[UNK]")
        torch.manual_seed(0)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=len(words), hidden_size=16, intermediate_size=32,
                                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                             eos_token_id=1, pad_token_id=0)).eval()
        for prompt, script, budget_tokens, _, _ in self._TAG_WINDOW:
            with self.subTest(prompt=prompt, script=script, budget=budget_tokens):
                step = [0]

                def force(module, args, output, script=script):
                    forced = torch.full_like(output.logits[:, -1, :], -1e9)
                    forced[:, words.index(script[min(step[0], len(script) - 1)])] = 0
                    output.logits[:, -1, :] = forced
                    step[0] += 1
                    return output

                handle = model.register_forward_hook(force)
                try:
                    _, _, triggered, counts = generate_batch_from_embeds(
                        tokenizer, model, torch.randn(1, prompt, 16), torch.ones(1, prompt, dtype=torch.long),
                        budget_tokens, False, 1.0, 1.0)
                finally:
                    handle.remove()
                tokens, stopped_on_tool = self._mlx_tool_chunk(prompt, script, budget_tokens)
                self.assertEqual((len(tokens), stopped_on_tool), (counts[0], bool(triggered)))


if __name__ == "__main__":
    unittest.main()
