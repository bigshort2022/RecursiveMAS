"""Legacy boxed extraction used to decide whether generation retries."""

import re


ANSWER_RETRY_MAX_NEW_TOKENS = 16


def extract_boxed_answer(text: str) -> str | None:
    text = "" if text is None else str(text)
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if not boxed:
        boxed = re.findall(r"\\boxed\{(.*)\}", text)
    return boxed[-1].strip() if boxed else None
