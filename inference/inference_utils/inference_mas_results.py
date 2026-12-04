"""Backend-owned reference outcomes, independent of CLI presentation and Torch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceSample:
    sample_idx: int
    rollout_idx: int
    sample_seed: int
    question: str
    gold_answer_raw: str
    raw_output: str
    pred_answer_parsed: str | None
    correct: bool
    sample_id: str | None = None
    gold_answer_parsed: str | None = None
    pred_code_parsed: str | None = None
    code_evaluation: dict | None = None


@dataclass(frozen=True)
class ReferenceResult:
    dataset_name: str
    samples: tuple[ReferenceSample, ...]
    num_samples: int
    per_rollout_num_correct: tuple[int, ...]
    num_correct: int

    @property
    def metric_name(self) -> str:
        n = len(self.per_rollout_num_correct)
        return "accuracy" if n == 1 else f"pass@{n}"

    @property
    def metric_percent(self) -> float:
        return 100.0 * self.num_correct / self.num_samples if self.num_samples else 0.0


def reference_result(
    dataset_name, questions, gold_answers, outputs_by_rollout, rollout_seeds,
    rollout_correct_counts, pass_correct_total, *, math_grades=(), code_grades=(),
    sample_metadata=None,
) -> ReferenceResult:
    rows = []
    for index, (question, gold) in enumerate(zip(questions, gold_answers, strict=True)):
        metadata = sample_metadata[index] if sample_metadata is not None else None
        sample_id = metadata.get("sample_id") if isinstance(metadata, dict) else None
        for rollout, outputs in enumerate(outputs_by_rollout):
            grade = code_grades[rollout][index] if code_grades else None
            if grade is None:
                gold_parsed, pred_parsed, correct, _, _ = math_grades[rollout][index]
            else:
                gold_parsed = pred_parsed = None
                correct = grade["correct"]
            rows.append(ReferenceSample(
                sample_idx=index, rollout_idx=rollout, sample_seed=rollout_seeds[rollout],
                sample_id=sample_id, question=question, gold_answer_raw=gold,
                raw_output=outputs[index], pred_answer_parsed=pred_parsed, correct=bool(correct),
                gold_answer_parsed=gold_parsed,
                pred_code_parsed=grade["parsed_code"] if grade is not None else None,
                code_evaluation=grade["eval"] if grade is not None else None,
            ))
    return ReferenceResult(
        dataset_name, tuple(rows), len(questions), tuple(rollout_correct_counts), pass_correct_total,
    )


def discard_log(*values, **options) -> None:
    """The release CLI reports the aggregate rather than per-sample transcripts."""
