"""Unpadded role-specific teacher forcing for mixture, distillation and deliberation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from recursive_mas import prompts
from recursive_mas.catalog import FAMILY_EDGES, FAMILY_ROLES

from .link_data import (
    _ASSISTANT,
    _SLOTS,
    StageTokens,
    _assistant_turn,
    _ids,
    _labels,
    _render_stage,
    _slot_packer,
    _stage_pack,
    _text,
)

if TYPE_CHECKING:
    from .outer import StagePack, StageWithSlot


STYLE_RECORD_FIELDS = {
    "mixture": {
        "math": ("hie_math_expert", "math_expert", "expert_math"),
        "code": ("hie_code_expert", "code_expert", "expert_code"),
        "science": ("hie_science_expert", "science_expert", "expert_science"),
        "summarizer": ("answer", "hie_summarizer", "summary"),
    },
    "distillation": {
        "expert": ("distill_expert", "refined_plan", "expert_plan"),
        "learner": ("distill_learner", "answer", "learner_answer"),
    },
    "deliberation": {
        "reflector": ("deliberation_reflector", "answer"),
        "toolcaller": ("deliberation_toolcaller", "answer"),
    },
}
_MIXTURE_SLOTS = (prompts.HIE_MATH_EXPERT_SLOT, prompts.HIE_CODE_EXPERT_SLOT, prompts.HIE_SCIENCE_EXPERT_SLOT)
_RESERVED = (*_SLOTS, *_MIXTURE_SLOTS, _ASSISTANT, prompts.HIE_FEEDBACK_SLOT, prompts.DISTILL_EXPERT_SLOT,
             prompts.DISTILL_FEEDBACK_SLOT, prompts.DELIBERATION_REFLECTOR_SLOT, prompts.DELIBERATION_FEEDBACK_SLOT)


def active_style_edges(style, rounds):
    """Use only structurally active links; do not decay or advance feedback at round one."""
    if style not in STYLE_RECORD_FIELDS:
        raise ValueError(f"unsupported teacher-forced training style: {style}")
    if rounds < 1:
        raise ValueError("recursion rounds must be positive")
    edges = FAMILY_EDGES[style]
    if rounds > 1:
        return tuple(edges)
    target = FAMILY_ROLES[style][-1]
    return tuple(edge for edge, (_, destination) in edges.items() if destination == target)


def _field(row, names):
    for name in names:
        value = row.get(name)
        if value is None or (type(value) is str and not value.strip()):
            continue
        value = _text(row, name)
        if any(marker in value for marker in _RESERVED):
            raise ValueError("link dataset contains a reserved marker")
        return value
    raise ValueError(f"link dataset requires nonempty {' or '.join(names)}")


@dataclass(frozen=True, slots=True)
class _SystemTokenizer:
    """Select the deliberation system prompt without changing the shared chat-packer contract."""

    tokenizer: object
    system: str

    @property
    def backend_tokenizer(self):
        return getattr(self.tokenizer, "backend_tokenizer", None)

    def apply_chat_template(self, messages, **kwargs):
        return self.tokenizer.apply_chat_template([{"role": "system", "content": self.system}, *messages[1:]], **kwargs)


def _multi_render(tokenizer, vocab, prompt, gold, date, slots):
    marked = _assistant_turn(tokenizer, prompt, _ASSISTANT, date)
    if marked.count(_ASSISTANT) != 1:
        raise ValueError("chat template must preserve exactly one gold assistant field")
    before, after = marked.split(_ASSISTANT)
    if _assistant_turn(tokenizer, prompt, gold, date) != before + gold + after:
        raise ValueError("chat template does not preserve the supplied gold assistant turn")
    if any(before.count(slot) != 1 or slot in after for slot in slots):
        raise ValueError("chat template must preserve each incoming latent slot exactly once before gold")
    fast = getattr(tokenizer, "backend_tokenizer", None)
    if fast is None or fast.truncation is not None or fast.padding is not None:
        raise ValueError("link chat packing requires an unpadded fast tokenizer without implicit truncation")

    prefix_ids = []
    slot_indices = []
    for slot in slots:
        prefix, present, before = before.partition(slot)
        if not present:
            raise ValueError("chat template must retain the ordered mixture latent slots")
        prefix_ids.extend(_ids(fast.encode(prefix, add_special_tokens=False).ids, vocab))
        slot_indices.append(len(prefix_ids))
    encoding = fast.encode(before + gold + after, add_special_tokens=False)
    gold_tokens = [i for i, (start, end) in enumerate(encoding.offsets)
                   if start < end and start < len(before) + len(gold) and end > len(before)]
    if not gold_tokens:
        raise ValueError("chat template/tokenizer retained no gold assistant tokens")
    offset = len(prefix_ids)
    prefix_ids.extend(_ids(encoding.ids, vocab))
    return StageTokens(tuple(prefix_ids), offset + gold_tokens[0], offset + gold_tokens[-1] + 1), tuple(slot_indices)


def _multi_slot_packer(stage, slots, model, cap):
    import mlx.core as mx

    from .losses import IGNORE_INDEX
    from .outer import StagePack

    ids = stage.input_ids
    bounds = (0, *slots, len(ids))
    # The final chunk contains the gold continuation, so it is always present.
    text = tuple(mx.stop_gradient(model.embed(ids[a:b])) if b > a else None
                 for a, b in zip(bounds[:-1], bounds[1:], strict=True))
    dtype = text[-1].dtype
    gold_labels = _labels(mx, ids[stage.assistant_start:], 0)

    def insert(*latents):
        latent_length = sum(x.shape[0] for x in latents)
        trim = max(0, len(ids) + latent_length - cap)
        left = trim
        pieces = []
        for part, signal in zip(text[:-1], latents, strict=True):
            if part is not None:
                if left < part.shape[1]:
                    pieces.append(part[:, left:])
                left = max(0, left - part.shape[1])
            if left < signal.shape[0]:
                pieces.append(signal[None, left:].astype(dtype))
            left = max(0, left - signal.shape[0])
        pieces.append(text[-1][:, left:])
        embeddings = mx.concatenate(pieces, axis=1)
        start = stage.assistant_start + latent_length - trim
        labels = mx.concatenate((mx.full((1, start), IGNORE_INDEX, dtype=mx.int32), gold_labels), axis=1)
        return StagePack(embeddings, labels, tuple(range(start, embeddings.shape[1])))

    return insert


@dataclass(frozen=True, slots=True)
class _StagePlan:
    tokens: StageTokens
    slots: tuple[int, ...]

    def bind(self, model, cap):
        if not self.slots:
            return _stage_pack(self.tokens, model)
        if len(self.slots) == 1:
            return _slot_packer(self.tokens, model, cap)
        return _multi_slot_packer(self.tokens, self.slots, model, cap)


@dataclass(frozen=True, slots=True)
class StylePack:
    """Frozen initial stages and differentiable slot inserts in catalog role order."""

    style: str
    initial: tuple[StagePack, ...]
    final: Callable[..., StagePack]
    feedback: tuple[StageWithSlot, ...]


@dataclass(frozen=True, slots=True)
class StyleTokens:
    """Host-side token plan, bound to frozen embeddings per differentiated example."""

    style: str
    initial: tuple[_StagePlan, ...]
    final: _StagePlan
    feedback: tuple[_StagePlan, ...]
    max_length: int

    @property
    def supervised_tokens(self):
        return self.final.tokens.supervised_tokens

    def bind(self, models):
        *sources, target = FAMILY_ROLES[self.style]
        return StylePack(
            self.style,
            tuple(stage.bind(models[role], self.max_length) for role, stage in zip(sources, self.initial, strict=True)),
            self.final.bind(models[target], self.max_length),
            tuple(stage.bind(models[role], self.max_length) for role, stage in zip(sources, self.feedback, strict=True))
            if self.feedback else (),
        )


def prepare_style(row, *, style, roles, max_length, rounds, chat_date="26 Jul 2024"):
    """Prepare real reference role text before differentiating the active stages."""
    active_style_edges(style, rounds)
    question = _field(row, ("question",))
    family = row.get("task_family")
    if family is None or (type(family) is str and not family.strip()):
        family = row.get("task") or "math"
    if type(family) is not str or family.strip().lower() not in {"math", "choice", "code"}:
        raise ValueError("unsupported style training task family")
    task_type = row.get("type") or "complete"
    if type(task_type) is not str:
        raise ValueError("style training type must be text")
    fn_name = row.get("fn_name")
    if type(fn_name) is str and not fn_name.strip():
        fn_name = None
    if fn_name is not None:
        fn_name = _field(row, ("fn_name",))
    args = {"mas_task": family.strip().lower(), "task_type": task_type, "fn_name": fn_name}
    gold = {role: _field(row, names) for role, names in STYLE_RECORD_FIELDS[style].items()}
    *sources, target = FAMILY_ROLES[style]

    def stage(role, prompt, markers=()):
        tokenizer, vocab = roles[role]
        if style == "deliberation":
            tokenizer = _SystemTokenizer(tokenizer, prompts.get_system_prompt(style))
        if len(markers) > 1:
            tokens, slots = _multi_render(tokenizer, vocab, prompt, gold[role], chat_date, markers)
        else:
            marker = markers[0] if markers else None
            tokens = _render_stage(tokenizer, vocab, prompt, gold[role], chat_date, slot=marker)
            slots = (tokens.slot_index,) if markers else ()
        # At least one token arrives per slot. Remove static prefixes that
        # cannot survive even that minimum before doing embedding lookups.
        discard = max(0, len(tokens.input_ids) + len(slots) - max_length)
        if slots and discard > slots[0]:
            raise ValueError(f"left truncation would erase a {role} latent slot")
        if discard >= tokens.assistant_end:
            raise ValueError(f"left truncation would erase the {role} gold assistant span")
        if discard:
            slots = tuple(index - discard for index in slots)
            tokens = StageTokens(tokens.input_ids[discard:], max(0, tokens.assistant_start - discard),
                                 tokens.assistant_end - discard, slots[0] if len(slots) == 1 else None)
        return _StagePlan(tokens, slots)

    if style == "mixture":
        initial = tuple(stage(role, prompts.build_hie_expert_prompt(question, f"hie_{role}_expert", **args))
                        for role in sources)
        final = stage(target, prompts.build_hie_summarizer_prompt_with_slots(question, **args), _MIXTURE_SLOTS)
        feedback = tuple(
            stage(role, prompts.build_hie_expert_prompt_with_feedback_slot(question, f"hie_{role}_expert", **args),
                  (prompts.HIE_FEEDBACK_SLOT,)) for role in sources
        ) if rounds > 1 else ()
    elif style == "distillation":
        initial = (stage("expert", prompts.build_distill_expert_prompt(question, **args)),)
        final = stage("learner", prompts.build_distill_learner_prompt_with_slot(question, **args),
                      (prompts.DISTILL_EXPERT_SLOT,))
        feedback = (stage("expert", prompts.build_distill_expert_prompt_with_feedback_slot(question, **args),
                          (prompts.DISTILL_FEEDBACK_SLOT,)),) if rounds > 1 else ()
    else:
        initial = (stage("reflector", prompts.build_deliberation_reflector_prompt(question, **args)),)
        final = stage("toolcaller", prompts.build_deliberation_toolcaller_prompt_with_slot(question, **args),
                      (prompts.DELIBERATION_REFLECTOR_SLOT,))
        feedback = (stage("reflector", prompts.build_deliberation_reflector_prompt_with_feedback_slot(question, **args),
                          (prompts.DELIBERATION_FEEDBACK_SLOT,)),) if rounds > 1 else ()
    return StyleTokens(style, initial, final, feedback, max_length)


def style_objective(style, models, inner_links, outer_links, pack, *, rounds, latent_steps,
                    nonfinal_loss_weight, recompute=False):
    """Compute sample CE; differentiate the caller's active outer parameters only."""
    active_style_edges(style, rounds)
    if style != pack.style or (rounds > 1 and not pack.feedback):
        raise ValueError("teacher-forced stages do not match the requested style and rounds")
    if latent_steps < 0:
        raise ValueError("latent token cap must be nonnegative")
    if style == "mixture":
        from .outer_mixture import mixture_objective as objective
    elif style == "distillation":
        from .outer_distillation import distillation_objective as objective
    else:
        from .outer_deliberation import deliberation_objective as objective
    return objective(models, inner_links, outer_links, pack, rounds=rounds, latent_steps=latent_steps,
                     nonfinal_loss_weight=nonfinal_loss_weight, recompute=recompute)
