"""Legacy boxed and choice extraction used to decide whether generation retries."""

import re


ANSWER_RETRY_MAX_NEW_TOKENS = 16
ANSWER_RETRY_SUFFIXES = {"math": "Final Answer: \\boxed{", "choice": "Final Choice: \\boxed{"}


def extract_boxed_answer(text: str) -> str | None:
    text = "" if text is None else str(text)
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if not boxed:
        boxed = re.findall(r"\\boxed\{(.*)\}", text)
    return boxed[-1].strip() if boxed else None


def _extract_choice_core(text: str) -> str | None:
    text = ("" if text is None else str(text)).strip()
    if not text:
        return None

    # Prefer explicit "choice/answer/option" mentions.
    keyword_match = re.search(
        r"(?:final\s*(?:choice|answer)|correct\s*(?:choice|option|answer)|choice|option|answer)\s*[:\-]?\s*[\(\[]?\s*([A-Da-d])\b",
        text,
        flags=re.IGNORECASE,
    )
    if keyword_match:
        return keyword_match.group(1).upper()

    # Accept short direct forms like "A", "(B)", "C: ...".
    direct_match = re.match(r"^\s*[\(\[]?\s*([A-Da-d])(?:\s*[\)\]]|\s*[:\.\-]|$)", text)
    if direct_match:
        return direct_match.group(1).upper()

    return None


def extract_choice_answer(text: str, default: str | None = None) -> str | None:
    text = "" if text is None else str(text)
    candidates = []

    boxed = extract_boxed_answer(text)
    if boxed is not None:
        candidates.append(boxed)

    final_lines = re.findall(
        r"Final\s*(?:Choice|Answer)\s*:\s*(.+)$",
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if final_lines:
        candidates.append(final_lines[-1])

    candidates.append(text.strip())

    for candidate in candidates:
        letter = _extract_choice_core(candidate)
        if letter is not None:
            return letter

    if default is None:
        return None

    fallback = _extract_choice_core(default)
    return fallback if fallback is not None else "A"


def needs_answer_retry(text: str, task: str) -> bool:
    """Reference ``run_answer_retry_stage`` pending rule for the non-code tasks."""
    if task == "math":
        return extract_boxed_answer(text) is None
    if task == "choice":
        return extract_choice_answer(text) is None
    raise ValueError("unsupported answer-retry task")
