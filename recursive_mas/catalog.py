"""Framework-independent release styles, task defaults, and role identities."""

SEQUENTIAL_ROLES = ("planner", "critic", "solver")
SEQUENTIAL_EDGES = {
    "outer_12": ("planner", "critic"),
    "outer_23": ("critic", "solver"),
    "outer_31": ("solver", "planner"),
}
TRAINING_ROLE = {"planner": "planner", "critic": "refiner", "solver": "solver"}

FAMILY_ROLES = {
    "sequential": SEQUENTIAL_ROLES,
    "mixture": ("math", "code", "science", "summarizer"),
    "distillation": ("expert", "learner"),
    "deliberation": ("reflector", "toolcaller"),
}
FAMILY_EDGES = {
    "sequential": SEQUENTIAL_EDGES,
    "mixture": {
        "outer_1s": ("math", "summarizer"),
        "outer_2s": ("code", "summarizer"),
        "outer_3s": ("science", "summarizer"),
        "outer_s1": ("summarizer", "math"),
        "outer_s2": ("summarizer", "code"),
        "outer_s3": ("summarizer", "science"),
    },
    "distillation": {"outer_el": ("expert", "learner"), "outer_le": ("learner", "expert")},
    "deliberation": {
        "outer_rt": ("reflector", "toolcaller"), "outer_tr": ("toolcaller", "reflector"),
    },
}

STYLE_SPECS = {
    "sequential_light": {
        "family": "sequential",
        "repos": {
            "planner": "RecursiveMAS/Sequential-Light-Planner-Qwen3-1.7B",
            "critic": "RecursiveMAS/Sequential-Light-Critic-Llama3.2-1B",
            "solver": "RecursiveMAS/Sequential-Light-Solver-Qwen2.5-Math-1.5B",
            "outer": "RecursiveMAS/Sequential-Light-Outerlinks",
        },
    },
    "sequential_scaled": {
        "family": "sequential",
        "repos": {
            "planner": "RecursiveMAS/Sequential-Scaled-Planner-Gemma3-4B",
            "critic": "RecursiveMAS/Sequential-Scaled-Critic-Llama3.2-3B",
            "solver": "RecursiveMAS/Sequential-Scaled-Solver-Qwen3.5-4B",
            "outer": "RecursiveMAS/Sequential-Scaled-Outerlinks",
        },
    },
    "mixture": {
        "family": "mixture",
        "repos": {
            "math": "RecursiveMAS/Mixture-Math-DeepSeek-R1-Distill-Qwen-1.5B",
            "code": "RecursiveMAS/Mixture-Code-Qwen2.5-Coder-3B",
            "science": "RecursiveMAS/Mixture-Science-BioMistral-7B",
            "summarizer": "RecursiveMAS/Mixture-Summarizer-Qwen3.5-2B",
            "outer": "RecursiveMAS/Mixture-Outerlinks",
        },
    },
    "distillation": {
        "family": "distillation",
        "repos": {
            "expert": "RecursiveMAS/Distillation-Expert-Qwen3.5-9B",
            "learner": "RecursiveMAS/Distillation-Learner-Qwen3.5-4B",
            "outer": "RecursiveMAS/Distillation-Outerlinks",
        },
    },
    "deliberation": {
        "family": "deliberation",
        "repos": {
            "reflector": "RecursiveMAS/Deliberation-Reflector-Qwen3.5-4B",
            "toolcaller": "RecursiveMAS/Deliberation-Toolcaller-Qwen3.5-4B",
            "outer": "RecursiveMAS/Deliberation-Outerlinks",
        },
    },
}


def style_topology(style):
    if not isinstance(style, str) or style not in STYLE_SPECS:
        raise ValueError("unsupported RecursiveMAS collaboration style")
    family = STYLE_SPECS[style]["family"]
    return FAMILY_ROLES[family], FAMILY_EDGES[family]


FINAL_ROLE = {
    "sequential_light": "solver", "sequential_scaled": "solver",
    "mixture": "summarizer", "distillation": "learner", "deliberation": "toolcaller",
}

DATASET_DEFAULT_SPLIT = {
    "math500": "test",
    "math-500": "test",
    "huggingfaceh4/math-500": "test",
    "gpqa": "train",
    "gpqa_diamond": "train",
    "idavidrein/gpqa": "train",
    "medqa": "train",
    "local/medqa": "train",
    "mbppplus": "test",
    "evalplus/mbppplus": "test",
    "aime25": "test",
    "math-ai/aime25": "test",
    "aime26": "train",
    "matharena/aime_2026": "train",
    "lcb": "test",
    "livecodebench": "test",
    "livecodebench/code_generation_lite": "test",
    "bamboogle": "test",
    "chiayewken/bamboogle": "test",
    "hotpotqa": "validation",
    "hotpot_qa": "validation",
}

# seed, batch size, latent length, recursion rounds, optional temperature.
_RELEASE_SETTINGS = {
    "sequential_light": {
        "math500": (42, 16, 32, 3), "medqa": (42, 16, 32, 2),
        "gpqa": (42, 16, 48, 3), "mbppplus": (42, 16, 48, 3),
        "aime25": (42, 15, 32, 3), "aime26": (42, 15, 32, 2),
    },
    "sequential_scaled": {
        "math500": (42, 16, 64, 2), "medqa": (42, 16, 32, 3),
        "gpqa": (42, 16, 32, 2), "mbppplus": (42, 16, 32, 3),
        "aime25": (42, 15, 48, 3), "aime26": (42, 15, 64, 3), "lcb": (42, 12, 48, 2, 0.2),
    },
    "distillation": {
        "math500": (42, 16, 64, 3), "medqa": (42, 16, 64, 2),
        "gpqa": (42, 16, 64, 3), "mbppplus": (42, 16, 16, 2),
        "aime25": (42, 15, 32, 3), "aime26": (42, 15, 32, 3), "lcb": (42, 12, 64, 2, 0.6),
    },
    "deliberation": {
        "math500": (42, 16, 16, 2), "medqa": (42, 16, 16, 2),
        "gpqa": (42, 16, 16, 3), "mbppplus": (42, 16, 16, 3),
        "aime25": (42, 15, 16, 3), "aime26": (42, 15, 16, 2), "lcb": (42, 12, 16, 3, 0.6),
        "bamboogle": (42, 8, 16, 3), "hotpotqa": (42, 8, 32, 2),
    },
    "mixture": {
        "math500": (42, 16, 64, 3), "medqa": (42, 16, 48, 2),
        "gpqa": (42, 16, 48, 3), "mbppplus": (42, 16, 32, 3),
        "aime25": (42, 15, 16, 3), "aime26": (42, 15, 32, 2), "lcb": (42, 12, 16, 2, 0.2),
    },
}
_RELEASE_FIELDS = ("seed", "batch_size", "latent_length", "num_recursive_rounds", "temperature")


def get_release_recommended_settings(style: str, dataset: str) -> dict[str, int | float]:
    return dict(zip(_RELEASE_FIELDS, _RELEASE_SETTINGS.get(style.lower(), {}).get(dataset.lower(), ())))
