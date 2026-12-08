import importlib.util
import unittest

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from recursive_mas import prompts
from recursive_mlx.training.style_data import active_style_edges, prepare_style, style_objective


# Deliberately not the generation prompt: some real templates also add a thinking
# scaffold only for generation, which must not silently hide gold training tokens.
_CHAT = (
    "{{ messages[0].content }}|{{ messages[1].content }}|assistant: "
    "{% if add_generation_prompt %}<thinking>"
    "{% else %}{{ messages[2].content }}|{% endif %}"
)
_ROW = {
    "question": "What is 2+3?", "math_expert": "add two", "expert_code": "sum(2,3)",
    "hie_science_expert": "count three more", "summary": "it is 5",
    "refined_plan": "add a pair", "learner_answer": "the answer is 5",
    "deliberation_reflector": "<search>addition</search><result>sum</result>",
    "deliberation_toolcaller": "<python>2+3</python><result>5</result>",
}


def _tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({char: i for i, char in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return PreTrainedTokenizerFast(tokenizer_object=backend, chat_template=_CHAT)


def _case(style):
    # The numbered topologies and reference field selection are explicit here,
    # independent of the implementation's topology and stage preparation.
    q = _ROW["question"]
    if style == "mixture":
        roles = ("math", "code", "science", "summarizer")
        source_fields = ("math_expert", "expert_code", "hie_science_expert")
        tags = ("hie_math_expert", "hie_code_expert", "hie_science_expert")
        initial = [prompts.build_hie_expert_prompt(q, tag) for tag in tags]
        feedback = [prompts.build_hie_expert_prompt_with_feedback_slot(q, tag) for tag in tags]
        final = prompts.build_hie_summarizer_prompt_with_slots(q)
        slots = (prompts.HIE_MATH_EXPERT_SLOT, prompts.HIE_CODE_EXPERT_SLOT, prompts.HIE_SCIENCE_EXPERT_SLOT)
        return (roles, source_fields, "summary", initial, feedback, final, slots, prompts.HIE_FEEDBACK_SLOT,
                ("outer_1s", "outer_2s", "outer_3s"), ("outer_s1", "outer_s2", "outer_s3"))
    if style == "distillation":
        return (("expert", "learner"), ("refined_plan",), "learner_answer",
                [prompts.build_distill_expert_prompt(q)], [prompts.build_distill_expert_prompt_with_feedback_slot(q)],
                prompts.build_distill_learner_prompt_with_slot(q), (prompts.DISTILL_EXPERT_SLOT,),
                prompts.DISTILL_FEEDBACK_SLOT, ("outer_el",), ("outer_le",))
    return (("reflector", "toolcaller"), ("deliberation_reflector",), "deliberation_toolcaller",
            [prompts.build_deliberation_reflector_prompt(q)],
            [prompts.build_deliberation_reflector_prompt_with_feedback_slot(q)],
            prompts.build_deliberation_toolcaller_prompt_with_slot(q), (prompts.DELIBERATION_REFLECTOR_SLOT,),
            prompts.DELIBERATION_FEEDBACK_SLOT, ("outer_rt",), ("outer_tr",))


class _Base:
    def __init__(self, table, matrix, dtype=mx.float32):
        self.table = mx.array(table).astype(dtype)
        self.matrix = mx.array(matrix)

    def embed(self, ids):
        return self.table[mx.array(ids, dtype=mx.int32)][None]

    def hidden(self, embeds):
        states = embeds.astype(mx.float32) @ self.matrix
        signs = (1 - 2 * (mx.arange(states.shape[1]) % 2)).astype(mx.float32)[None, :, None]
        return mx.tanh(mx.cumsum(signs * states, axis=1) + 0.25 * states).astype(embeds.dtype)

    def logits(self, hidden):
        return hidden @ self.table.T


class StyleTrainingTests(unittest.TestCase):
    def test_mixture_packs_ordered_slots_and_trims_before_gold(self):
        tokenizer = _tokenizer()
        roles, _, _, _, _, final, slots, _, _, _ = _case("mixture")
        vocab = tokenizer.vocab_size
        role_specs = {role: (tokenizer, vocab) for role in roles}
        parts = _parts(f"{prompts.SYSTEM_PROMPT}|{final}|assistant: {_ROW['summary']}|", slots)
        segment_ids = [tokenizer.backend_tokenizer.encode(part).ids for part in parts]
        target_ids = tokenizer.backend_tokenizer.encode(_ROW["summary"] + "|").ids
        cap = sum(map(len, segment_ids[1:])) + len(slots)
        tokens = prepare_style(_ROW, style="mixture", roles=role_specs, max_length=cap, rounds=2,
                               chat_date="29 Oct 2026")
        table = np.arange(vocab, dtype=np.float32)[:, None]
        models_ = {role: _Base(table, [[0.5]], dtype=mx.float16 if role == "summarizer" else mx.float32)
                   for role in roles}
        pack = tokens.bind(models_)
        stage = pack.final(mx.array([[1010.0], [1020.0]]), mx.array([[1030.0]]), mx.array([[1040.0]]))
        expected = np.array([1020, *segment_ids[1], 1030, *segment_ids[2], 1040, *segment_ids[3]])
        self.assertEqual(stage.inputs_embeds.dtype, mx.float16)
        np.testing.assert_array_equal(np.array(stage.inputs_embeds)[0, :, 0], expected)
        np.testing.assert_array_equal(np.array(stage.labels)[0], [-100] * (cap - len(target_ids)) + target_ids)
        self.assertEqual(stage.assistant_indices, tuple(range(cap - len(target_ids), cap)))
        self.assertEqual(tokens.supervised_tokens, len(target_ids))
        def sum_embeddings(first_slot):
            stage = pack.final(first_slot, mx.array([[1030.0]]), mx.array([[1040.0]]))
            return mx.sum(stage.inputs_embeds.astype(mx.float32))

        np.testing.assert_array_equal(np.array(mx.grad(sum_embeddings)(mx.array([[1010.0], [1020.0]]))),
                                      [[0.0], [1.0]])

    def test_deliberation_keeps_its_system_prompt_user_turn_and_slot_when_a_template_rejects_system(self):
        from jinja2 import TemplateError

        rejecting = _tokenizer()
        rejecting.chat_template = (
            "{% if messages[0].role == 'system' %}{{ raise_exception("
            "'Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}"
            "{{ messages[0].content }}|assistant: "
            "{% if add_generation_prompt %}<thinking>{% else %}{{ messages[1].content }}|{% endif %}"
        )
        roles, _, _, _, _, final, slots, _, _, _ = _case("deliberation")
        specs = {role: (rejecting, rejecting.vocab_size) for role in roles}
        tokens = prepare_style(_ROW, style="deliberation", roles=specs, max_length=4096, rounds=1,
                               chat_date="29 Oct 2026")
        # Reference training (train/outer/common.py) merges the rejected deliberation system turn into the
        # user turn as "system\n\nuser", stripped; the user prompt keeps its incoming latent slot.
        merged = f"{prompts.get_system_prompt('deliberation')}\n\n{final}".strip()
        gold = _ROW["deliberation_toolcaller"]
        before, after = _parts(f"{merged}|assistant: {gold}|", slots)
        encode = rejecting.backend_tokenizer.encode
        stage = tokens.final.tokens
        self.assertEqual(stage.input_ids, (*encode(before).ids, *encode(after).ids))
        self.assertEqual(tokens.final.slots, (len(encode(before).ids),))
        self.assertEqual(stage.input_ids[stage.assistant_start:stage.assistant_end], tuple(encode(gold).ids))
        broken = _tokenizer()
        broken.chat_template = "{{ raise_exception('unsupported message layout') }}"
        with self.assertRaisesRegex(TemplateError, "unsupported message layout"):
            prepare_style(_ROW, style="deliberation", roles={role: (broken, broken.vocab_size) for role in roles},
                          max_length=4096, rounds=1, chat_date="29 Oct 2026")

    def test_code_family_rows_train_on_the_reference_code_prompts(self):
        tokenizer = _tokenizer()
        roles, *_ = _case("distillation")
        specs = {role: (tokenizer, tokenizer.vocab_size) for role in roles}
        row = {**_ROW, "task_family": "code", "type": "functional", "fn_name": "add"}
        code = prepare_style(row, style="distillation", roles=specs, max_length=4096, rounds=1)
        math = prepare_style(_ROW, style="distillation", roles=specs, max_length=4096, rounds=1)
        # Reference code interface wording (recursive_mas.prompts, shared with train/outer/distillation.py).
        wanted = tuple(tokenizer.backend_tokenizer.encode("Implement and return the function `add` only.").ids)
        for plan in (*code.initial, code.final):
            ids = plan.tokens.input_ids
            self.assertTrue(any(ids[i:i + len(wanted)] == wanted for i in range(len(ids))))
        self.assertNotEqual(code.final.tokens.input_ids, math.final.tokens.input_ids)
        self.assertEqual(code.supervised_tokens, math.supervised_tokens)

    def test_no_feedback_edges_in_first_round_and_no_reserved_text(self):
        tokenizer = _tokenizer()
        for style in ("mixture", "distillation", "deliberation"):
            roles, fields, _, _, _, _, _, feedback_slot, forward, feedback = _case(style)
            with self.subTest(style=style):
                self.assertEqual(active_style_edges(style, 1), forward)
                self.assertEqual(active_style_edges(style, 2), forward + feedback)
                with self.assertRaisesRegex(ValueError, "reserved marker"):
                    prepare_style({**_ROW, fields[0]: feedback_slot}, style=style,
                                  roles={role: (tokenizer, tokenizer.vocab_size) for role in roles},
                                  max_length=1200, rounds=1, chat_date="29 Oct 2026")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "independent PyTorch oracle unavailable")
    def test_losses_and_all_outer_gradients_match_torch(self):
        import torch
        from torch.nn import functional as F
        from recursive_mlx.training.optim import adamw_step

        tokenizer = _tokenizer()
        vocab = tokenizer.vocab_size
        for style in ("mixture", "distillation", "deliberation"):
            roles, fields, target, initial, feedback, final, slots, back_slot, forward, backward = _case(style)
            rng = np.random.default_rng(728)
            widths = dict(zip(roles, range(2, len(roles) + 2), strict=True))
            raw = {r: tuple(rng.normal(0.0, 0.18, shape).astype(np.float32)
                            for shape in ((vocab, w), (w, w), (w, w))) for r, w in widths.items()}
            edges = dict(zip(forward, ((r, roles[-1]) for r in roles[:-1]), strict=True))
            edges.update(zip(backward, ((roles[-1], r) for r in roles[:-1]), strict=True))
            weights = {e: rng.normal(0.0, 0.5, (widths[a], widths[b])).astype(np.float32)
                       for e, (a, b) in edges.items()}
            constants = {r: tuple(torch.tensor(x) for x in tensors) for r, tensors in raw.items()}
            native_models = {r: _Base(e, h) for r, (e, h, _) in raw.items()}
            inner = {r: (lambda states, w=mx.array(tensors[2]): mx.tanh(states @ w))
                     for r, tensors in raw.items()}
            system = (prompts.DELIBERATION_SYSTEM_PROMPT if style == "deliberation" else prompts.SYSTEM_PROMPT)
            for rounds, cap, weight in ((1, 0, 0.0), (2, 1, 0.0), (3, 2, 0.21)):
                with self.subTest(style=style, rounds=rounds):
                    active = forward if rounds == 1 else forward + backward
                    tokens = prepare_style(_ROW, style=style, rounds=rounds, max_length=4096,
                                           roles={r: (tokenizer, vocab) for r in roles}, chat_date="29 Oct 2026")
                    pack = tokens.bind(native_models)
                    pt = {e: torch.tensor(weights[e], requires_grad=True) for e in active}

                    def stage(role, user, gold, markers=(), latents=()):
                        table, transition, _ = constants[role]
                        pieces = _parts(f"{system}|{user}|assistant: {gold}|", markers)
                        embeds = []
                        for i, text in enumerate(pieces):
                            embeds.append(table[tokenizer.backend_tokenizer.encode(text).ids])
                            if i < len(latents):
                                embeds.append(latents[i])
                        x = torch.cat(embeds, dim=0) @ transition
                        signs = (1 - 2 * (torch.arange(x.shape[0]) % 2)).to(x.dtype)[:, None]
                        h = torch.tanh((signs * x).cumsum(dim=0) + 0.25 * x)
                        labels = torch.tensor(tokenizer.backend_tokenizer.encode(gold + "|").ids)
                        return h, labels

                    def transfer(role, edge, h, labels):
                        result = torch.tanh(h[-len(labels):] @ constants[role][2]) @ pt[edge]
                        return result[:cap] if cap else result

                    pt_rounds = []
                    back = ()
                    for i in range(rounds):
                        incoming = []
                        for j, role in enumerate(roles[:-1]):
                            if i == 0:
                                h, labels = stage(role, initial[j], _ROW[fields[j]])
                            else:
                                h, labels = stage(role, feedback[j], _ROW[fields[j]], (back_slot,), (back[j],))
                            incoming.append(transfer(role, forward[j], h, labels))
                        solved, targets = stage(roles[-1], final, _ROW[target], slots, incoming)
                        scores = solved[-len(targets) - 1:-1] @ constants[roles[-1]][0].T
                        pt_rounds.append(F.cross_entropy(scores, targets))
                        if i + 1 < rounds:
                            back = tuple(transfer(roles[-1], edge, solved, targets) for edge in backward)
                    expected = pt_rounds[-1] if rounds == 1 else pt_rounds[-1] + weight * torch.stack(pt_rounds[:-1]).mean()
                    expected.backward()

                    def native(p):
                        links = {e: (lambda h, w=w: h @ w) for e, w in p.items()}
                        return style_objective(style, native_models, inner, links, pack, rounds=rounds,
                                               latent_steps=cap, nonfinal_loss_weight=weight, recompute=rounds == 3)

                    params = {e: mx.array(weights[e]) for e in active}
                    actual, gradients = mx.value_and_grad(lambda p: native(p)["loss"])(params)
                    np.testing.assert_allclose(actual.item(), expected.item(), atol=1e-5, rtol=1e-4)
                    np.testing.assert_allclose([x.item() for x in native(params)["round_losses"]],
                                               [x.item() for x in pt_rounds], atol=1e-5, rtol=1e-4)
                    for edge in active:
                        reference = pt[edge].grad.numpy()
                        self.assertGreater(float(np.linalg.norm(reference)), 0.0, edge)
                        self.assertGreater(float(np.linalg.norm(np.array(gradients[edge]))), 0.0, edge)
                        if float(np.linalg.norm(reference)) < 1e-7:
                            # Require a small but genuinely connected gradient, not a
                            # rounded numerical zero tolerated by the general assertion.
                            np.testing.assert_allclose(np.array(gradients[edge]), reference, atol=5e-10, rtol=5e-2)
                        np.testing.assert_allclose(np.array(gradients[edge]), reference, atol=1e-6, rtol=1e-4)
                    # Include inactive weights in the optimizer inventory so
                    # one-round feedback must have neither decay nor moments.
                    pt_all = {e: pt[e] if e in pt else torch.tensor(w, requires_grad=True)
                              for e, w in weights.items()}
                    optimizer = torch.optim.AdamW(pt_all.values(), lr=0.002, weight_decay=0.1, betas=(0.9, 0.95))
                    optimizer.step()
                    updated, moments = adamw_step({e: mx.array(w) for e, w in weights.items()},
                                                  gradients, {}, learning_rate=0.002, weight_decay=0.1)
                    self.assertEqual(set(moments), set(active))
                    for edge, value in updated.items():
                        np.testing.assert_allclose(np.array(value), pt_all[edge].detach().numpy(),
                                                   atol=1e-6, rtol=1e-5)


def _parts(text, markers):
    chunks = []
    for marker in markers:
        piece, text = text.split(marker, 1)
        chunks.append(piece)
    return (*chunks, text)
