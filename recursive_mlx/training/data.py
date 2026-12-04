"""Group source problems before creating role-specific completion examples."""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain
from types import SimpleNamespace

from recursive_mas.contracts import canonical, identity
from recursive_mas.prompts import (
    FEEDBACK_SLOT,
    PLANNER_SLOT,
    REFINED_SLOT,
    build_math_planner_prompt,
    build_math_refiner_prompt,
    build_math_solver_prompt,
    render_native_chat,
)

_FIELDS = {"planner": (None, "plan"), "critic": ("plan", "refined_plan"), "solver": ("refined_plan", "answer")}
_WORD = re.compile(r"[^\W_]+(?:[.,]\d+)?|[+\-*/=<>%^]", re.UNICODE)
_MAX_ROWS = 10_000
_MAX_LINE = 128 * 1024
_MAX_TOTAL = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class RoleExample:
    source_id: str
    question: str
    task: str
    provenance: dict
    role: str
    predecessor: str | None
    target: str
    prompt: str
    solver_pre_question: bool
    group: str = ""


@dataclass(frozen=True, slots=True)
class RoleSource:
    sha256: str
    examples: dict[str, tuple[RoleExample, ...]]


@dataclass(frozen=True, slots=True)
class TokenizedExample:
    ids: tuple[int, ...]
    offset: int
    truncated: int

    @property
    def supervised(self):
        return len(self.ids) - self.offset


def _text(row, key):
    value = row.get(key)
    if type(value) is not str or not value.strip():
        raise ValueError(f"role dataset requires nonempty {key}")
    return value.strip()


def role_example(row, *, role, solver_pre_question=False, group=""):
    if role not in _FIELDS:
        raise ValueError("unsupported native role")
    task = row.get("task")
    provenance = row.get("provenance")
    if task not in ("math", "choice") or type(provenance) is not dict or not provenance:
        raise ValueError("role dataset requires a supported task and provenance object")
    question = _text(row, "question")
    before, target_key = _FIELDS[role]
    predecessor = _text(row, before) if before else None
    target = _text(row, target_key)
    for text in (question, predecessor, target):
        if text and any(slot in text for slot in (PLANNER_SLOT, REFINED_SLOT, FEEDBACK_SLOT)):
            raise ValueError("role data contains a reserved latent-slot marker")
    if role == "planner":
        prompt = build_math_planner_prompt(question)
    elif role == "critic":
        prompt = build_math_refiner_prompt(question, predecessor)
    else:
        prompt = build_math_solver_prompt(question, predecessor, args=SimpleNamespace(
            solver_pre_question=int(solver_pre_question),
        ))
    return RoleExample(_text(row, "source_id"), question, task, provenance, role, predecessor,
                       target, prompt, solver_pre_question, group)


def _words(question):
    return tuple(_WORD.findall(unicodedata.normalize("NFKC", question).casefold()))


def _groups(rows, budget):
    """Union original IDs, normalized questions and high trigram-overlap paraphrases.

    The same numeric terms are required for fuzzy matches, to avoid grouping
    otherwise similar arithmetic questions with different operands.
    """
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        x, y = sorted((find(i), find(j)))
        parent[y] = x

    by_id, exact = {}, {}
    shingles, buckets = {}, defaultdict(list)
    for i, row in enumerate(rows):
        if budget is not None:
            budget.check()
        source = _text(row, "source_id")
        join(i, by_id.setdefault(source, i))
        words = _words(_text(row, "question"))
        if not words:
            raise ValueError("role question has no comparable text")
        match = exact.setdefault(words, i)
        if match != i:
            join(i, match)
            continue
        if len(words) < 8:
            continue
        numbers = tuple(word for word in words if any(char.isdecimal() for char in word))
        grams = set(zip(words, words[1:], words[2:]))
        if len(grams) < 5:
            continue
        hits = Counter(chain.from_iterable(buckets[numbers, gram] for gram in grams))
        for j, overlap in hits.items():
            if 5 * overlap >= 4 * (len(grams) + shingles[j] - overlap):
                join(i, j)
        for gram in grams:
            buckets[numbers, gram].append(i)
        shingles[i] = len(grams)

    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[find(i)].append(row)
    return result.values()


def load_splits(path, *, role, seed, task="math", solver_pre_question=False, budget=None):
    """Read bounded local source JSONL once and bind disjoint role splits to its bytes."""
    rows, source = {}, hashlib.sha256()
    bytes_read = 0
    with open(path, "rb") as stream:
        for line_number in range(1, _MAX_ROWS + 2):
            line = stream.readline(_MAX_LINE + 1)
            if not line:
                break
            if budget is not None:
                budget.check()
            bytes_read += len(line)
            if line_number > _MAX_ROWS or len(line) > _MAX_LINE or bytes_read > _MAX_TOTAL:
                raise ValueError("role dataset exceeds its row or byte limit")
            source.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if type(row) is not dict or row.get("task") != task:
                raise ValueError("role dataset must contain objects for the configured task")
            rows.setdefault(canonical(row), row)
    groups = []
    for related in _groups(rows.values(), budget):
        key = identity(sorted({(_text(row, "source_id"), _text(row, "question")) for row in related}))
        groups.append((identity({"seed": seed, "group": key}), key, related))
    groups.sort()
    if len(groups) < 3:
        raise ValueError("role dataset needs at least three disjoint source groups")
    holdout = max(1, len(groups) // 10)
    partitions = (groups[2 * holdout:], groups[:holdout], groups[holdout:2 * holdout])
    examples = {
        split: tuple(
            role_example(row, role=role, solver_pre_question=solver_pre_question, group=key)
            for _, key, related in partition for row in sorted(related, key=canonical)
        )
        for split, partition in zip(("train", "valid", "test"), partitions)
    }
    return RoleSource(source.hexdigest(), examples)


def _ids(tokens, vocab_size):
    if (not isinstance(tokens, list)
            or any(type(token) is not int or not 0 <= token < vocab_size for token in tokens)):
        raise ValueError("chat template/tokenizer returned unsupported or out-of-vocabulary token IDs")
    return tokens


def tokenize_example(example, tokenizer, *, max_length, vocab_size, date=None):
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template.strip():
        raise ValueError("role training requires one explicit chat template")
    rendered = render_native_chat(tokenizer, example.prompt, tokenize=False, date=date)
    if not isinstance(rendered, str) or rendered.count(example.prompt) != 1:
        raise ValueError("chat template must preserve the complete user prompt exactly once")
    if not rendered.split(example.prompt, 1)[1].strip():
        raise ValueError("chat template must supply a generation suffix")
    prompt = _ids(render_native_chat(tokenizer, example.prompt, tokenize=True, date=date), vocab_size)
    if prompt != _ids(tokenizer.encode(rendered, add_special_tokens=False), vocab_size):
        raise ValueError("chat template text and token rendering disagree")
    # Keep the exact generation prefix. Retokenizing with target text can move
    # the last prompt token across the loss boundary on subword tokenizers.
    content = _ids(tokenizer.encode(example.target, add_special_tokens=False), vocab_size)
    if not content or not prompt:
        raise ValueError("role completion and chat prompt must both contain tokens")
    eos = _ids([tokenizer.eos_token_id], vocab_size)[0]
    if eos in content:
        raise ValueError("role completion contains an embedded end token")
    ids = prompt + content + [eos]
    if len(prompt) >= max_length:
        raise ValueError("truncation would erase the entire role target")
    return TokenizedExample(tuple(ids[:max_length]), len(prompt), max(0, len(ids) - max_length))
