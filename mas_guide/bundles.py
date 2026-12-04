"""Reference and trained Bundle builders, run on the Inference Host under its MLX Python.

`reference_downloads` renders the `hf download` commands the user runs (the guide never
downloads). `reference` checks those downloads against the pinned revisions, converts the
`(math)` inner and outer links with `recursive_mlx convert-link` under the conversion
Python, writes a hash-complete `bundle.json`, validates it with `recursive_mlx inspect`
and only then publishes the bundle directory. `trained` does the same for the links the
`transfer` Step copied here, reusing a Reference Bundle's Backbone files. Failures raise
StateError and publish nothing.
"""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from recursive_mas.catalog import SEQUENTIAL_EDGES as EDGES
from recursive_mlx.bundle import manifest_v2, validate_bundle
from recursive_mlx.results import atomic_json

from . import hfmeta
from .errors import StateError
from .state import VARIANT
from .steps import WORKSTATION_REPO
from .variants import sequential_light as sl

# estimated_peak_bytes = ceil(PEAK_FACTOR × (model safetensors + link weights)) + headroom.
PEAK_FACTOR_TENTHS = 12
PEAK_HEADROOM = 2 * 1024**3
ESTIMATE_NOTE = (
    "estimated_peak_bytes is a declared estimate, not a measurement: 1.2 x the bytes of the "
    "model safetensors and converted links, plus 2 GiB"
)
CONVERT_TIMEOUT = 900  # seconds per link; mostly importing torch and mlx
INSPECT_TIMEOUT = 1800  # seconds; inspect re-hashes ~10 GB of Backbones
_TAIL = 2000  # characters of a failed subprocess's output quoted in errors


def reference_downloads(sources):
    """The four pinned `hf download` commands that fill `sources` for `reference`."""
    sources = Path(sources).absolute()
    downloads = []
    for label, pinned in sl.REFERENCE_REPOS.items():
        subdir, files = sl.REFERENCE_SOURCES[label]
        argv = ["hf", "download", pinned.repo, "--revision", pinned.revision,
                "--local-dir", str(sources / subdir)]
        for name in files:
            argv += ["--include", name]  # hf takes one pattern per --include
        downloads.append({"label": label, "repo": pinned.repo, "revision": pinned.revision,
                          "argv": argv, "command": shlex.join(argv)})
    return {
        "sources": str(sources),
        "downloads": downloads,
        "note": "These commands need hf >= 1.0 (huggingface_hub >= 1.0): its --include takes "
        "one pattern per flag, repeated once per file.",
        "next": [
            f"python -m mas_guide bundle reference --sources {shlex.quote(str(sources))} "
            "--out OUT_DIR --conversion-python CONVERSION_PYTHON"
        ],
    }


def reference(sources, out, conversion_python, repo=WORKSTATION_REPO, run=None):
    """Build and publish the Reference Bundle at `out`; return its summary.

    `run` replaces subprocess.run for the convert-link and inspect subprocesses.
    """
    run = run or subprocess.run
    sources, out, repo = Path(sources).absolute(), Path(out).absolute(), Path(repo).absolute()
    if out.exists() or out.is_symlink():
        raise StateError("bundle_exists", f"--out {out} already exists; choose a new path")
    verified = _check_sources(sources)
    links = _link_jobs(sources)

    def fill(staging):
        known = {}  # staged path -> sha256 already computed while checking it
        for role in sl.ROLES:
            (staging / role).mkdir()
            for name in sl.REFERENCE_MODEL_FILES:
                rel = f"{role}/{name}"
                _place(sources / role / name, staging / rel)
                etag = verified[f"{sl.REFERENCE_SOURCES[role][0]}/{name}"]
                if hfmeta.etag_digest(staging / rel, etag) != etag:
                    raise StateError(
                        "source_mismatch",
                        f"staged {rel} does not match the etag {etag} its source was checked "
                        "against; the source changed during the build",
                    )
                if len(etag) == 64:
                    known[rel] = etag
        for source, rel, kind, in_dim, out_dim in links:
            shown = source.relative_to(sources).as_posix()
            etag = verified[shown]
            expected = etag if len(etag) == 64 else hfmeta.digest(source, hashlib.sha256())
            _convert_checked(run, conversion_python, repo, source, staging / rel, kind,
                             in_dim, out_dim, expected, shown)
        revisions = {role: sl.ROLE_SPECS[role].reference.revision for role in sl.ROLES}
        return _manifest(staging, known, "reference", revisions,
                         {"outer_revision": sl.OUTER_LINKS.repo.revision})

    manifest, total, bundle_id = _publish(out, run, repo, fill)
    return {
        "bundle": str(out / sl.BUNDLE_MANIFEST),
        "bundle_id": bundle_id,
        "estimated_peak_bytes": manifest["estimated_peak_bytes"],
        "revisions": {label: pinned.revision for label, pinned in sl.REFERENCE_REPOS.items()},
        "files": len(manifest["files"]),
        "bytes": total,
    }


def trained(reference, links, out, conversion_python, repo=WORKSTATION_REPO, run=None):
    """Build and publish the trained Bundle at `out` from the Reference Bundle manifest
    `reference` and the trained links the `transfer` Step put under `links`.

    Each role's Backbone files are reused from the Reference Bundle (hardlinked or copied,
    then re-hashed): Task 3 found them identical to the Backbone training started from. A
    role whose identity is not `identical` is refused. `run` replaces subprocess.run for the
    convert-link and inspect subprocesses.
    """
    run = run or subprocess.run
    reference, links = Path(reference).absolute(), Path(links).absolute()
    out, repo = Path(out).absolute(), Path(repo).absolute()
    if out.exists() or out.is_symlink():
        raise StateError("bundle_exists", f"--out {out} already exists; choose a new path")
    for role in sl.ROLES:
        spec = sl.ROLE_SPECS[role]
        if spec.backbone_identity != "identical":
            raise StateError(
                "role_blocked",
                f"{role}: the Reference Bundle's Backbone is reused only for a role whose "
                f"training Backbone was found identical to it, but {role} is "
                f"{spec.backbone_identity} ({spec.training_backbone_reason})",
            )
    missing = [path for _, path in sl.TRANSFER_FILES if not (links / path).is_file()]
    if missing:
        raise StateError(
            "missing_artifact",
            f"{links} is missing {', '.join(missing)}; run the transfer Step first",
        )
    # Cheap checks first: configs, adapter types and dims, before hashing ~10 GB.
    hidden = _reference_hidden(reference)
    jobs = _trained_link_jobs(links, hidden)
    data, ref_root, reference_id = _reference_bundle(reference)
    models, checked_hidden = _reference_models(data, ref_root)
    if checked_hidden != hidden:
        raise StateError(
            "reference_invalid", f"{reference}'s model configs changed while it was checked"
        )
    sources = {}  # links-relative path -> sha256, hashed before any conversion
    for _, path in sl.TRANSFER_FILES:
        sources[path] = hfmeta.digest(links / path, hashlib.sha256())

    def fill(staging):
        known = {}
        for role in sl.ROLES:
            for source, name, digest in models[role]:
                rel = f"{role}/{name}"
                (staging / rel).parent.mkdir(parents=True, exist_ok=True)
                _place(source, staging / rel)
                if hfmeta.digest(staging / rel, hashlib.sha256()) != digest:
                    raise StateError(
                        "reference_invalid",
                        f"staged {rel} does not match the sha256 {digest} the Reference "
                        "Bundle records; it changed during the build",
                    )
                known[rel] = digest
        for source, rel, kind, in_dim, out_dim in jobs:
            shown = source.relative_to(links).as_posix()
            _convert_checked(run, conversion_python, repo, source, staging / rel, kind,
                             in_dim, out_dim, sources[shown], shown)
        revisions = {role: data["roles"][role]["revision"] for role in sl.ROLES}
        return _manifest(staging, known, "trained", revisions,
                         {"reference_bundle_id": reference_id, "trained_links": sources})

    manifest, total, bundle_id = _publish(out, run, repo, fill)
    return {
        "bundle": str(out / sl.BUNDLE_MANIFEST),
        "bundle_id": bundle_id,
        "reference_bundle_id": reference_id,
        "estimated_peak_bytes": manifest["estimated_peak_bytes"],
        "trained_links": sources,
        "files": len(manifest["files"]),
        "bytes": total,
    }


def _reference_bundle(manifest):
    """validate_bundle's (data, root, bundle id) for a Reference Bundle of this variant at
    the pinned revisions; else reference_invalid."""
    try:
        data, root, bundle_id = validate_bundle(manifest)
    except (OSError, ValueError) as exc:
        raise StateError(
            "reference_invalid", f"{manifest} is not a valid Bundle: {exc}"
        ) from None
    if data.get("source") != "reference" or data.get("variant") != VARIANT:
        raise StateError(
            "reference_invalid",
            f"{manifest} is a {data.get('source')!r} Bundle of variant "
            f"{data.get('variant')!r}, not a {VARIANT} Reference Bundle",
        )
    for role in sl.ROLES:
        pinned = sl.ROLE_SPECS[role].reference.revision
        if data["roles"][role]["revision"] != pinned:
            raise StateError(
                "reference_invalid",
                f"{manifest} holds {role} at revision {data['roles'][role]['revision']}, "
                f"not the pinned {pinned} whose Backbone identity was checked",
            )
    return data, root, bundle_id


def _reference_hidden(manifest):
    """{role: hidden_size} from the Reference Bundle's model configs, read without hashing
    anything (validate_bundle checks every file afterwards); else reference_invalid."""
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        models = {role: data["roles"][role]["model"] for role in sl.ROLES}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StateError(
            "reference_invalid", f"{manifest} is not a readable Bundle manifest: {exc!r}"
        ) from None
    return {role: _hidden_size(manifest.parent, model) for role, model in models.items()}


def _hidden_size(root, model):
    shown = f"{model}/config.json"
    try:
        config = json.loads((root / model / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise StateError("reference_invalid", f"cannot read {shown}: {exc!r}") from None
    size = config.get("hidden_size") if isinstance(config, dict) else None
    if type(size) is not int or size <= 0:
        raise StateError("reference_invalid", f"{shown} has no positive hidden_size")
    return size


def _reference_models(data, root):
    """{role: [(file, path inside the model dir, sha256)]} for every file of each role's
    model directory, and {role: hidden_size}."""
    models, hidden = {}, {}
    inventory = data["files"]
    for role in sl.ROLES:
        model = data["roles"][role]["model"].rstrip("/")
        models[role] = [
            (root / rel, rel[len(model) + 1:], digest)
            for rel, digest in sorted(inventory.items())
            if rel.startswith(f"{model}/")
        ]
        hidden[role] = _hidden_size(root, model)
    return models, hidden


def _trained_link_jobs(links, hidden):
    """(source .pt, bundle subpath, kind, in_dim, out_dim) for the six trained links.

    The links must have the only layouts the MLX runtime implements (INNER_ADAPTER_TYPE,
    OUTER_ADAPTER_TYPE). Inner links are square at the role's hidden_size; outer dims come
    from outer_adapter_config.json (outer_XY_in_dim/out_dim) and must equal the source and
    target roles' hidden_size.
    """
    jobs = []
    for role in sl.ROLES:
        save_dir = sl.inner_save_dir(role)
        adapter_type = _json(links / save_dir / "adapter_config.json").get("adapter_type")
        if adapter_type != sl.INNER_ADAPTER_TYPE:
            raise StateError(
                "config_mismatch",
                f"{save_dir}/adapter_config.json has adapter_type {adapter_type!r}; the MLX "
                f"runtime only implements {sl.INNER_ADAPTER_TYPE!r}",
            )
        jobs.append((links / save_dir / "adapter.pt", sl.BUNDLE_INNER_LINKS[role], "inner",
                     hidden[role], hidden[role]))
    shown = f"{sl.OUTER_SAVE_DIR}/outer_adapter_config.json"
    config = _json(links / shown)
    if config.get("mas_task") != sl.TRAIN_TASK:
        raise StateError(
            "config_mismatch",
            f"{shown} has mas_task {config.get('mas_task')!r}, expected {sl.TRAIN_TASK!r}",
        )
    for _, edge in sl.OUTER_LINKS.files:
        adapter_type = config.get(f"{edge}_type")
        if adapter_type != sl.OUTER_ADAPTER_TYPE:
            raise StateError(
                "config_mismatch",
                f"{shown} has {edge}_type {adapter_type!r}; the MLX runtime only implements "
                f"{sl.OUTER_ADAPTER_TYPE!r}",
            )
    for _, edge in sl.OUTER_LINKS.files:
        src, dst = EDGES[edge]
        dims = (config.get(f"{edge}_in_dim"), config.get(f"{edge}_out_dim"))
        if not all(type(d) is int and d > 0 for d in dims):
            raise StateError(
                "invalid_config",
                f"{shown} {edge}_in_dim/{edge}_out_dim {dims} are not positive ints",
            )
        if dims != (hidden[src], hidden[dst]):
            raise StateError(
                "config_mismatch",
                f"{shown} gives {edge} in_dim/out_dim {dims[0]}/{dims[1]}, "
                f"but {src}/{dst} hidden_size is {hidden[src]}/{hidden[dst]}",
            )
        jobs.append((links / sl.OUTER_SAVE_DIR / f"{edge}.pt", sl.BUNDLE_OUTER_LINKS[edge],
                     "outer", *dims))
    return jobs


def _check_sources(sources):
    """Every needed file exists and matches its `hf download` metadata: the pinned commit,
    and an etag equal to the content's sha256 (LFS) or git blob sha1 (plain git file).

    Returns the verified etag of each file, keyed "<subdir>/<name>".
    """
    problems, verified = [], {}
    for label, pinned in sl.REFERENCE_REPOS.items():
        subdir, files = sl.REFERENCE_SOURCES[label]
        for name in files:
            shown = f"{subdir}/{name}"
            etag, problem = hfmeta.check_file(sources / subdir, name, pinned, shown)
            if problem:
                problems.append(problem)
            else:
                verified[shown] = etag
    if problems:
        rerun = "python -m mas_guide bundle reference-downloads --sources " + shlex.quote(
            str(sources)
        )
        raise StateError(
            "source_mismatch", "; ".join(problems) + f". Re-run the commands from `{rerun}`"
        )
    return verified


def _link_jobs(sources):
    """(source .pt, bundle subpath, kind, in_dim, out_dim) for the six links.

    Inner links are square at the role's hidden_size; outer dims come from
    outerlink_config.json and must equal the source and target roles' hidden_size.
    """
    hidden = {}
    jobs = []
    for role in sl.ROLES:
        config = _json(sources / role / "config.json")
        size = config.get("hidden_size")
        if type(size) is not int or size <= 0:
            raise StateError("invalid_config", f"{role}/config.json has no positive hidden_size")
        hidden[role] = size
        inner = _json(sources / role / sl.INNERLINK_CONFIG)
        mapped = _task(inner, f"{role}/{sl.INNERLINK_CONFIG}").get("adapter.pt")
        if mapped != sl.INNER_LINK_FILE:
            raise StateError(
                "config_mismatch",
                f"{role}/{sl.INNERLINK_CONFIG} maps the {sl.TRAIN_TASK} adapter.pt to "
                f"{mapped!r}, expected {sl.INNER_LINK_FILE!r}",
            )
        jobs.append((sources / role / sl.INNER_LINK_FILE, sl.BUNDLE_INNER_LINKS[role],
                     "inner", size, size))
    shown = f"outer/{sl.OUTERLINK_CONFIG}"
    adapters = _task(_json(sources / "outer" / sl.OUTERLINK_CONFIG), shown).get("adapters")
    if not isinstance(adapters, list) or not all(isinstance(a, dict) for a in adapters):
        raise StateError(
            "invalid_config", f"{shown} tasks.{sl.TRAIN_TASK}.adapters is not a list of objects"
        )
    by_key = {}
    for adapter in adapters:
        key = adapter.get("legacy_key")
        if not isinstance(key, str) or key not in EDGES or key in by_key:
            raise StateError(
                "invalid_config",
                f"{shown} has an unknown or duplicate {sl.TRAIN_TASK} legacy_key {key!r}",
            )
        by_key[key] = adapter
    for name, edge in sl.OUTER_LINKS.files:
        entry = by_key.get(edge)
        if entry is None or entry.get("filename") != name:
            raise StateError(
                "config_mismatch", f"{shown} has no {sl.TRAIN_TASK} adapter {edge} -> {name}"
            )
        src, dst = EDGES[edge]
        dims = (entry.get("in_dim"), entry.get("out_dim"))
        if not all(type(d) is int and d > 0 for d in dims):
            raise StateError(
                "invalid_config", f"{shown} {edge} in_dim/out_dim {dims} are not positive ints"
            )
        if dims != (hidden[src], hidden[dst]):
            raise StateError(
                "config_mismatch",
                f"{shown} gives {edge} in_dim/out_dim {dims[0]}/{dims[1]}, "
                f"but {src}/{dst} hidden_size is {hidden[src]}/{hidden[dst]}",
            )
        jobs.append((sources / "outer" / name, sl.BUNDLE_OUTER_LINKS[edge], "outer", *dims))
    return jobs


def _task(config, shown):
    """config["tasks"][TRAIN_TASK], which must be an object."""
    tasks = config.get("tasks")
    task = tasks.get(sl.TRAIN_TASK) if isinstance(tasks, dict) else None
    if not isinstance(task, dict):
        raise StateError("invalid_config", f"{shown} has no object tasks.{sl.TRAIN_TASK}")
    return task


def _place(source, dest):
    """Hardlink when on the same filesystem, else copy (never symlink out of the bundle)."""
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)


def _publish(out, run, repo, fill):
    """Stage a bundle next to `out` with fill(staging) -> (manifest, total bytes), write the
    manifest last, run inspect on it and only then rename the staging dir to `out`.

    Returns (manifest, total bytes, bundle id); on any failure removes the staging dir.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging-", dir=out.parent))
    try:
        manifest, total = fill(staging)
        manifest = manifest_v2(manifest, staging)
        atomic_json(staging / sl.BUNDLE_MANIFEST, manifest)  # written last
        bundle_id = _inspect(run, repo, staging / sl.BUNDLE_MANIFEST)
        if out.exists() or out.is_symlink():
            raise StateError("bundle_exists", f"--out {out} appeared while building")
        os.rename(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    _fsync_dir(out.parent)
    return manifest, total, bundle_id


def _convert_checked(run, python, repo, source, dest, kind, in_dim, out_dim, expected, shown):
    """Convert one link; the source sha256 convert-link read must be the `expected` one."""
    converted = _convert(run, python, repo, source, dest, kind, in_dim, out_dim)
    if converted != expected:
        raise StateError(
            "source_mismatch",
            f"convert-link read {shown} with sha256 {converted}, not the verified "
            f"{expected}; the source changed during the build",
        )


def _convert(run, python, repo, source, dest, kind, in_dim, out_dim):
    """Run convert-link; return the source_sha256 its conversion.json records."""
    argv = [python, "-m", "recursive_mlx", "convert-link", str(source), str(dest),
            "--kind", kind, "--in-dim", str(in_dim), "--out-dim", str(out_dim)]
    done = _run(run, argv, repo, CONVERT_TIMEOUT, "conversion_failed")
    if done.returncode != 0:
        raise StateError("conversion_failed", _failure(argv, done))
    for name in (sl.LINK_WEIGHTS, "conversion.json"):
        if not (dest / name).is_file():
            raise StateError("conversion_failed", f"{shlex.join(argv)} left no {dest / name}")
    try:
        record = json.loads((dest / "conversion.json").read_text(encoding="utf-8"))
        return record["source_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StateError(
            "conversion_failed", f"{dest / 'conversion.json'} has no source_sha256: {exc!r}"
        ) from None


def _manifest(staging, known, source, revisions, extra):
    """The manifest (bundle.json not yet written) and the bundle's total bytes. `known`
    maps staged paths to sha256 digests already computed from those staged files;
    `revisions` maps roles to their model revision; `extra` adds top-level fields."""
    files, total, weights = {}, 0, 0
    for path in sorted(staging.rglob("*")):
        if path.is_file():
            rel = path.relative_to(staging).as_posix()
            files[rel] = known.get(rel) or hfmeta.digest(path, hashlib.sha256())
            size = path.stat().st_size
            total += size
            if path.suffix == ".safetensors":  # model weights and converted links
                weights += size
    peak = -(-weights * PEAK_FACTOR_TENTHS // 10) + PEAK_HEADROOM
    manifest = {
        "schema": 2,
        "style": "sequential_light",
        "source": source,
        "variant": VARIANT,
        "estimated_peak_bytes": peak,
        "estimate_note": ESTIMATE_NOTE,
        "roles": {
            role: {
                "model": role,
                "inner": f"{sl.BUNDLE_INNER_LINKS[role]}/{sl.LINK_WEIGHTS}",
                "revision": revisions[role],
            }
            for role in sl.ROLES
        },
        "outer": {edge: f"{sl.BUNDLE_OUTER_LINKS[edge]}/{sl.LINK_WEIGHTS}"
                  for _, edge in sl.OUTER_LINKS.files},
        **extra,
        "files": files,
    }
    return manifest, total


def _inspect(run, repo, manifest):
    argv = [sys.executable, "-m", "recursive_mlx", "inspect", str(manifest)]
    done = _run(run, argv, repo, INSPECT_TIMEOUT, "inspect_failed")
    try:
        bundle_id = json.loads(done.stdout)["bundle_id"] if done.returncode == 0 else None
    except (json.JSONDecodeError, KeyError, TypeError):
        bundle_id = None
    if not isinstance(bundle_id, str):
        raise StateError("inspect_failed", _failure(argv, done))
    return bundle_id


def _run(run, argv, cwd, timeout, code):
    try:
        return run(argv, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
                   encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise StateError(
            code, f"{shlex.join(argv)} timed out after {timeout} s; stderr: {_tail(exc.stderr)!r}"
        ) from None
    except OSError as exc:
        raise StateError(code, f"could not run {shlex.join(argv)}: {exc}") from None


def _failure(argv, done):
    return (f"{shlex.join(argv)} exited {done.returncode}; stdout: {_tail(done.stdout)!r}; "
            f"stderr: {_tail(done.stderr)!r}")


def _tail(text):
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return (text or "")[-_TAIL:]


def _json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StateError("invalid_config", f"cannot read {path}: {exc}") from None
    if not isinstance(data, dict):
        raise StateError("invalid_config", f"{path} is not a JSON object")
    return data


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
