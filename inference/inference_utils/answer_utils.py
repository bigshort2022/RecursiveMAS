# inference_utils.py
#
# Torch-free extraction, normalization and grading live in answer_grading.py;
# they are re-exported here so existing torch runners keep importing them
# from answer_utils.

import torch

from .answer_grading import (  # noqa: F401
    _AIME_KEYS,
    _GPQA_KEYS,
    _GSM8K_KEYS,
    _MATH500_KEYS,
    _MEDQA_KEYS,
    _dataset_key,
    _ensure_text,
    _extract_choice_core,
    _is_aime_dataset,
    _is_gsm8k_dataset,
    _is_math500_dataset,
    _normalize_option_text,
    _replace_simple_fractions,
    _replace_text_macros,
    compare_answers,
    ensure_choice_instruction,
    extract_boxed_answer,
    extract_choice_answer,
    extract_gold_answer,
    extract_gsm8k_gold_answer,
    extract_pred_answer,
    is_choice_dataset,
    is_gemma_model_name,
    is_gpqa_dataset,
    is_medqa_dataset,
    medqa_gold_to_choice,
    normalize_answer_string,
    normalize_date_string,
    normalize_freeform_answer_string,
    normalize_freeform_em_string,
    normalize_int_from_first_number,
    normalize_latex_text_string,
    normalize_raw_no_space,
    soften_planner_format_instruction,
    strip_choice_instruction_lines,
    truncate_text_chars,
)


def format_latent_info(latent: torch.Tensor) -> str:
    steps = int(latent.size(0)) if latent.ndim >= 1 else 0
    hidden = int(latent.size(1)) if latent.ndim >= 2 else 0
    dtype = str(latent.dtype).replace("torch.", "")
    return f"<latent_embedding steps={steps} hidden={hidden} dtype={dtype}>"
