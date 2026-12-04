"""Unpadded token plans for native sequential-light teacher forcing."""

import hashlib
import json
from dataclasses import dataclass
from types import SimpleNamespace

from recursive_mas import prompts

from .config import _unique

_SLOTS = (prompts.PLANNER_SLOT, prompts.REFINED_SLOT, prompts.FEEDBACK_SLOT)
_ASSISTANT = "<<NATIVE_GOLD_ASSISTANT_BOUNDARY>>"
_MAX_ROWS = 10_000
_MAX_LINE_BYTES = 1024 * 1024
_MAX_DATASET_BYTES = 64 * 1024**2


def read_dataset(path, prepare, *, budget):
    """Bind precisely the JSONL bytes used to construct the sampler's rows."""
    digest = hashlib.sha256()
    examples = []
    consumed = 0
    with path.open("rb") as stream:
        for line_no in range(1, _MAX_ROWS + 2):
            budget.check()
            line = stream.readline(_MAX_LINE_BYTES + 1)
            if not line:
                break
            consumed += len(line)
            if line_no > _MAX_ROWS or len(line) > _MAX_LINE_BYTES or consumed > _MAX_DATASET_BYTES:
                raise ValueError("link dataset exceeds its row, line or total byte limit")
            digest.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique)
                if type(row) is not dict:
                    raise ValueError("expected a JSON object")
                examples.append(prepare(row))
            except ValueError as exc:
                # JSONDecodeError may contain raw training data.
                reason = "malformed JSON" if isinstance(exc, json.JSONDecodeError) else str(exc)
                raise ValueError(f"link dataset line {line_no}: {reason}") from None
    if not examples:
        raise ValueError("link dataset contains no examples")
    return examples, digest.hexdigest()


def _ids(ids, vocab_size):
    if type(ids) is not list or any(type(i) is not int or not 0 <= i < vocab_size for i in ids):
        raise ValueError("input IDs must be a list of integers within the role vocabulary")
    return ids


def _mask(value, size):
    if (type(value) is not list or len(value) != size
            or any(type(v) not in (int, bool) or v not in (0, 1) for v in value)):
        raise ValueError("token mask must contain one binary value per input ID")
    return value


def _text(row, field):
    value = row.get(field)
    if type(value) is not str or not value.strip():
        raise ValueError(f"link dataset requires nonempty {field}")
    if any(marker in value for marker in (*_SLOTS, _ASSISTANT)):
        raise ValueError("link dataset contains a reserved marker")
    return value.strip()


def _assistant_turn(tokenizer, prompt, answer, date):
    messages = [{"role": "system", "content": prompts.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer}]
    kwargs = {"tokenize": False, "add_generation_prompt": False, "enable_thinking": False,
              "date_string": date}
    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError as exc:
        if "enable_thinking" not in str(exc):
            raise
        kwargs.pop("enable_thinking")
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    if type(rendered) is not str:
        raise ValueError("link training requires a real text chat template")
    return rendered


@dataclass(frozen=True, slots=True)
class StageTokens:
    input_ids: tuple[int, ...]
    assistant_start: int
    assistant_end: int
    slot_index: int | None = None

    @property
    def supervised_tokens(self):
        # Used for solver stats only; the validated slot keeps a preceding input.
        return len(self.input_ids) - self.assistant_start


def _render_stage(tokenizer, vocab_size, prompt, gold, date, *, slot=None):
    # Measure the actual assistant span of the completed turn. A generation
    # prompt is not necessarily its token prefix (e.g. a Qwen thinking scaffold).
    marked = _assistant_turn(tokenizer, prompt, _ASSISTANT, date)
    if marked.count(_ASSISTANT) != 1:
        raise ValueError("chat template must preserve exactly one gold assistant field")
    before, after = marked.split(_ASSISTANT)
    if _assistant_turn(tokenizer, prompt, gold, date) != before + gold + after:
        raise ValueError("chat template does not preserve the supplied gold assistant turn")
    # The pinned MLX-LM wrapper exposes public tokenizer attributes but is
    # not callable. Fast tokenizer offsets identify the completed turn's span.
    fast = getattr(tokenizer, "backend_tokenizer", None)
    if fast is None or fast.truncation is not None or fast.padding is not None:
        raise ValueError("link chat packing requires an unpadded fast tokenizer without implicit truncation")
    if slot is None:
        prefix_ids = []
    else:
        if before.count(slot) != 1 or slot in after:
            raise ValueError("chat template must preserve exactly one incoming latent slot before gold")
        prefix, before = before.split(slot)
        prefix_ids = _ids(fast.encode(prefix, add_special_tokens=False).ids, vocab_size)
    # Tokenize each side of the slot independently like the reference. Offsets
    # retain the first gold token even when its encoding includes prompt whitespace.
    encoding = fast.encode(before + gold + after, add_special_tokens=False)
    ids = _ids(encoding.ids, vocab_size)
    first, last = len(before), len(before) + len(gold)
    gold_tokens = [i for i, (start, end) in enumerate(encoding.offsets) if start < end and start < last and end > first]
    if not gold_tokens:
        raise ValueError("chat template/tokenizer retained no gold assistant tokens")
    prefix_length = len(prefix_ids)
    return StageTokens(tuple(prefix_ids + ids), prefix_length + gold_tokens[0],
                       prefix_length + gold_tokens[-1] + 1, prefix_length if slot is not None else None)


@dataclass(frozen=True, slots=True)
class InnerTokens:
    input_ids: tuple[int, ...]
    mask: tuple[int, ...] | None = None

    @property
    def supervised_tokens(self):
        return len(self.input_ids) - 1 if self.mask is None else sum(self.mask[1:])

    def example(self):
        import mlx.core as mx

        from .inner import InnerExample

        mask = None if self.mask is None else mx.array([self.mask], dtype=mx.bool_)
        return InnerExample(self.input_ids, latent_mask=mask)


def prepare_inner(row, *, role, tokenizer, vocab_size, max_length, chat_date="26 Jul 2024", solver_pre_question=False):
    """Pack a selected role's reference text row, or accept explicitly unpadded IDs."""
    if "input_ids" in row:
        ids = _ids(row["input_ids"], vocab_size)
        if not ids:
            raise ValueError("inner example requires input IDs")
        masks = {k: _mask(row[k], len(ids)) for k in ("attention_mask", "loss_mask", "latent_mask")
                 if row.get(k) is not None}
        if "attention_mask" in masks and not all(masks["attention_mask"]):
            raise ValueError("native inner examples must be unpadded")
        selected = masks.get("latent_mask", masks.get("loss_mask"))
        return InnerTokens(tuple(ids[:max_length]), None if selected is None else tuple(selected[:max_length]))
    question = _text(row, "question")
    if role == "planner":
        prompt, gold = prompts.build_math_planner_prompt(question), _text(row, "plan")
    elif role == "critic":
        prompt = prompts.build_math_refiner_prompt(question, _text(row, "plan"))
        gold = _text(row, "refined_plan")
    elif role == "solver":
        prompt = prompts.build_math_solver_prompt(question, _text(row, "refined_plan"),
                                                SimpleNamespace(solver_pre_question=int(solver_pre_question)))
        gold = _text(row, "answer")
    else:
        raise ValueError("unknown inner-link role")
    stage = _render_stage(tokenizer, vocab_size, prompt, gold, chat_date)
    ids = stage.input_ids[:max_length]
    if stage.assistant_start >= len(ids):
        raise ValueError("right truncation would erase the inner gold assistant span")
    return InnerTokens(ids, (0,) * stage.assistant_start + (1,) * (len(ids) - stage.assistant_start))


@dataclass(frozen=True, slots=True)
class OuterTokens:
    planner: StageTokens
    refiner: StageTokens
    solver: StageTokens
    feedback_planner: StageTokens | None
    max_length: int

    def example(self, models):
        from .outer import TeacherForcedPack

        return TeacherForcedPack(
            _stage_pack(self.planner, models["planner"]),
            _slot_packer(self.refiner, models["critic"], self.max_length),
            _slot_packer(self.solver, models["solver"], self.max_length),
            None if self.feedback_planner is None else _slot_packer(
                self.feedback_planner, models["planner"], self.max_length),
        )


def _token_stage(spec, vocab, *, slotted):
    if type(spec) is not dict:
        raise ValueError("prepared stage must be a JSON object")
    fields = {"input_ids", "assistant_start", "slot_index"} if slotted else {"input_ids", "assistant_start"}
    if spec.keys() != fields:
        raise ValueError("invalid prepared stage fields")
    ids = _ids(spec["input_ids"], vocab)
    start = spec["assistant_start"]
    if type(start) is not int or not 1 <= start < len(ids):
        raise ValueError("prepared stage assistant_start must select a nonempty target after the prompt")
    slot = spec.get("slot_index")
    if slotted and (type(slot) is not int or not 0 <= slot <= start):
        raise ValueError("prepared stage slot_index must precede the assistant target")
    return StageTokens(tuple(ids), start, len(ids), slot)


def prepare_outer(row, *, roles, max_length, rounds, chat_date="26 Jul 2024", solver_pre_question=False):
    """Prepare every used stage before allocating a differentiated recursion graph."""
    names = {"planner": "planner", "refiner": "critic", "solver": "solver"}
    if rounds > 1:
        names["feedback_planner"] = "planner"
    stages = {}
    if "stages" in row:
        prepared = row["stages"]
        if type(prepared) is not dict or prepared.keys() != names.keys():
            raise ValueError("prepared outer row must contain exactly its active stages")
        for name, role in names.items():
            stages[name] = _token_stage(prepared[name], roles[role][1], slotted=name != "planner")
    else:
        question, plan, refined, answer = (_text(row, key) for key in ("question", "plan", "refined_plan", "answer"))
        args = SimpleNamespace(solver_pre_question=int(solver_pre_question))
        rendered = {
            "planner": (prompts.build_math_planner_prompt(question), plan, None),
            "refiner": (prompts.build_math_refiner_prompt_with_slot(question), refined, prompts.PLANNER_SLOT),
            "solver": (prompts.build_math_solver_prompt_with_slots(question, args=args), answer, prompts.REFINED_SLOT),
        }
        if rounds > 1:
            rendered["feedback_planner"] = (
                prompts.build_math_planner_prompt_with_feedback_slot(question), plan, prompts.FEEDBACK_SLOT,
            )
        for name, role in names.items():
            prompt, gold, slot = rendered[name]
            stages[name] = _render_stage(*roles[role], prompt, gold, chat_date, slot=slot)
    for name, stage in stages.items():
        has_slot = stage.slot_index is not None
        # One latent is guaranteed. Remove the prefix that could not survive
        # even the shortest slot before looking up any of its embeddings.
        discard = max(0, len(stage.input_ids) + has_slot - max_length)
        if has_slot and discard > stage.slot_index:
            raise ValueError(f"left truncation would erase the {name} latent slot")
        if discard >= stage.assistant_end:
            raise ValueError(f"left truncation would erase the {name} gold assistant span")
        if discard:
            stages[name] = StageTokens(stage.input_ids[discard:], max(0, stage.assistant_start - discard),
                                       stage.assistant_end - discard, stage.slot_index - discard if has_slot else None)
    return OuterTokens(stages["planner"], stages["refiner"], stages["solver"], stages.get("feedback_planner"), max_length)


def _labels(mx, ids, start):
    return mx.array([(-100,) * start + ids[start:]], dtype=mx.int32)


def _stage_pack(stage, model):
    import mlx.core as mx

    from .outer import StagePack

    ids, start = stage.input_ids, stage.assistant_start
    return StagePack(mx.stop_gradient(model.embed(ids)), _labels(mx, ids, start), tuple(range(start, len(ids))))


def _slot_packer(stage, model, cap):
    import mlx.core as mx

    from .outer import StagePack

    split = stage.slot_index
    prefix_ids, suffix_ids = stage.input_ids[:split], stage.input_ids[split:]
    suffix_start = stage.assistant_start - split
    prefix = mx.stop_gradient(model.embed(prefix_ids)) if prefix_ids else None
    suffix = mx.stop_gradient(model.embed(suffix_ids))
    suffix_labels = _labels(mx, suffix_ids, suffix_start)

    def insert(latent):
        # Drop left-most positions before concatenation, but retain the surviving
        # part of the incoming slot in the derivative graph.
        trim = max(0, len(stage.input_ids) + latent.shape[0] - cap)
        kept_prefix = max(0, split - trim)
        incoming = latent[max(0, trim - split):][None].astype(suffix.dtype)
        pieces = (prefix[:, trim:], incoming, suffix) if kept_prefix else (incoming, suffix)
        slot_end = kept_prefix + incoming.shape[1]
        labels = mx.concatenate((mx.full((1, slot_end), -100, dtype=mx.int32), suffix_labels), axis=1)
        embeds = mx.concatenate(pieces, axis=1)
        return StagePack(embeds, labels, tuple(range(slot_end + suffix_start, embeds.shape[1])))

    return insert
