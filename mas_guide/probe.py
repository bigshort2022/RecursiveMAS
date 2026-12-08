"""Host-side preflight: `probe --env mlx|conversion|cuda --root <repo>` on the host itself.

Stateless: it never reads `.guide/`. It reports this interpreter's Python version, whether
the environment's packages import (and, for mlx, match `requirements-mlx.txt`), free disk
at the repo, the Hugging Face login and access to the repos the host will download.
The guide never reads or prints the Hugging Face token: huggingface_hub reads its own
token inside `whoami` and `auth_check`.
"""

import importlib
import importlib.metadata
import shutil
import socket
import sys
from pathlib import Path

from .errors import StateError
from .variants import sequential_light as sl

ENVS = ("mlx", "conversion", "cuda")
MIN_PYTHON = (3, 10)
PINS_FILE = "requirements-mlx.txt"
_GB = 10**9
_GIB = 2**30
_MODULES = {
    "mlx": ("mlx.core", "mlx_lm", "transformers", "safetensors"),
    "conversion": ("torch", "mlx.core"),  # recursive_mlx convert-link needs both
    "cuda": ("torch", "accelerate", "datasets"),
}
_INSTALL = {
    "mlx": f"install the pinned MLX environment with pip install -r {PINS_FILE}",
    "conversion": "install torch and mlx into the conversion environment",
    "cuda": "install the training requirements (torch with CUDA, accelerate, datasets)",
}
# The conversion environment shares the mlx environment's disk, so it has no check.
_DISK_GB = {"mlx": sl.INFERENCE_DISK_GB, "cuda": sl.GPU_DISK_GB}


def python_version():
    return tuple(sys.version_info[:3])


def probe(env, root):
    if env not in ENVS:
        raise StateError("unknown_env", f"unknown env {env!r}; known: {', '.join(ENVS)}")
    root = Path(root)
    if not root.is_dir():
        raise StateError("invalid_root", f"--root {root} is not a directory")
    version = python_version()
    python_ok = version >= MIN_PYTHON
    checks = []
    hub, check = _import("huggingface_hub", "install it with pip install huggingface_hub")
    checks.append(check)
    checks += [_import(module, _INSTALL[env])[1] for module in _MODULES[env]]
    if env == "mlx":
        checks += _pins(root)
    if env == "cuda" and any(c["name"] == "import:torch" and c["ok"] for c in checks):
        checks.append(_cuda())
    if env in _DISK_GB:
        checks.append(_disk(root, _DISK_GB[env]))
    blocked = []
    targets = _access_targets(env, blocked)
    if hub is not None:
        utils = _hub_utils()
        checks.append(_hf_user(hub, utils))
        checks += [_access(hub, utils, *target) for target in targets]
    return {
        "env": env,
        "python": ".".join(map(str, version)),
        "python_ok": python_ok,
        "checks": checks,
        "blocked": blocked,
        "ok": python_ok and all(check["ok"] for check in checks),
    }


def _check(name, ok, detail):
    return {"name": name, "ok": ok, "detail": detail}


def _import(module, install):
    """(the module or None, its import check); any exception on import fails the check."""
    try:
        imported = importlib.import_module(module)
    except Exception as exc:  # a broken install raises more than ImportError
        return None, _check(
            f"import:{module}", False,
            f"{module} is not importable by {sys.executable} ({_describe(exc)}); {install}",
        )
    version = getattr(imported, "__version__", None)
    detail = "importable" if not isinstance(version, str) else f"{module} {version}"
    return imported, _check(f"import:{module}", True, detail)


def _hub_utils():
    try:
        return importlib.import_module("huggingface_hub.utils")
    except Exception:  # only used to classify errors; without it they read as generic
        return None


def _pins(root):
    path = root / PINS_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [_check("pins", False, f"cannot read {path}: {exc}")]
    checks = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, sep, pinned = (part.strip() for part in line.partition("=="))
        if not sep or not name or not pinned:
            checks.append(_check(
                f"pin:{line}", False, f"{PINS_FILE} line {line!r} is not an exact name==version pin"
            ))
            continue
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed == pinned:
            checks.append(_check(f"pin:{name}", True, f"{name} {installed} as pinned"))
        else:
            found = "is not installed" if installed is None else f"is {installed}"
            checks.append(_check(
                f"pin:{name}", False,
                f"{name} is pinned to {pinned} in {PINS_FILE} but {found}; "
                f"{_INSTALL['mlx']}",
            ))
    return checks


def _cuda():
    try:
        torch = importlib.import_module("torch")
        if not torch.cuda.is_available():
            version = getattr(torch, "__version__", "unknown version")
            return _check(
                "cuda", False,
                f"torch {version} sees no CUDA device (torch.cuda.is_available() is False); "
                "install a CUDA build of torch and check the NVIDIA driver",
            )
        name = torch.cuda.get_device_name(0)
        memory = torch.cuda.get_device_properties(0).total_memory / _GIB
    except Exception as exc:  # a broken torch install must not hide the other checks
        return _check("cuda", False, f"torch failed to query CUDA: {_describe(exc)}")
    return _check("cuda", True, f"{name}, {memory:.1f} GiB")


def _disk(root, need_gb):
    free_gb = shutil.disk_usage(root).free / _GB
    return _check(
        "disk", free_gb >= need_gb, f"{free_gb:.1f} GB free at {root}; need at least {need_gb} GB"
    )


def _hf_user(hub, utils):
    try:
        user = hub.whoami()
    except Exception as exc:
        if _is(exc, utils, "LocalTokenNotFoundError") or _status(exc) == 401:
            return _check(
                "hf_user", False,
                f"not logged in to Hugging Face: run `hf auth login` on {socket.gethostname()}",
            )
        return _check("hf_user", False, f"hf auth whoami failed: {_describe(exc)}")
    name = user.get("name") if isinstance(user, dict) else None
    if not isinstance(name, str):
        return _check("hf_user", False, "hf auth whoami returned no user name")
    return _check("hf_user", True, f"logged in as {name}")


def _access_targets(env, blocked):
    """(what, repo, repo_type) for every repo this host downloads; blocked roles go to `blocked`."""
    if env == "mlx":
        return [
            (f"{label} Reference Checkpoint @ {pinned.revision}", pinned.repo, "model")
            for label, pinned in sl.REFERENCE_REPOS.items()
        ]
    if env != "cuda":
        return []
    targets = []
    for role in sl.ROLES:
        spec = sl.ROLE_SPECS[role]
        if spec.training_backbone is None:
            blocked.append(
                {"role": role, "reason": "role_blocked", "detail": spec.training_backbone_reason}
            )
            continue
        pinned = spec.training_backbone
        targets.append((f"{role} training Backbone @ {pinned.revision}", pinned.repo, "model"))
    targets += [("training dataset", repo, "dataset") for repo in sl.TRAIN_DATASET_REPOS]
    return targets


def _access(hub, utils, what, repo, repo_type):
    name = f"access:{repo}"
    url = "https://huggingface.co/" + ("datasets/" if repo_type == "dataset" else "") + repo
    auth_check = getattr(hub, "auth_check", None)
    if auth_check is None:
        version = getattr(hub, "__version__", "unknown version")
        return _check(
            name, False,
            f"huggingface_hub {version} has no auth_check; upgrade it with "
            "pip install -U huggingface_hub",
        )
    try:
        auth_check(repo, repo_type=repo_type)
    except Exception as exc:
        if _is(exc, utils, "GatedRepoError"):
            detail = f"gated; accept the licence at {url}"
        elif _is(exc, utils, "RepositoryNotFoundError") or _status(exc) == 404:
            detail = f"{repo} not found, or private and not visible to this account ({url})"
        elif _status(exc) in (401, 403):
            detail = f"access denied; accept the licence at {url}"
        else:
            detail = f"could not check access: {_describe(exc)}"
        return _check(name, False, f"{what}: {detail}")
    return _check(name, True, f"{what}: accessible")


def _is(exc, utils, class_name):
    cls = getattr(utils, class_name, None)
    return isinstance(cls, type) and isinstance(exc, cls)


def _status(exc):
    return getattr(getattr(exc, "response", None), "status_code", None)


def _describe(exc):
    return f"{type(exc).__name__}: {exc}"
