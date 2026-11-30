"""Checks of files fetched with `hf download --revision <sha> --local-dir DIR`.

`hf download --local-dir` records each file's commit and etag under
`DIR/.cache/huggingface/download/<name>.metadata` (line 1: commit sha, line 2: etag). A file
is verified when it exists, that commit is the pinned revision and its content matches the
etag: the sha256 of an LFS file (64 hex) or the git blob sha1 of a plain git file (40 hex).
"""

import hashlib
import re
from pathlib import Path

# Where `hf download --local-dir DIR` records each file's commit and etag, relative to DIR.
METADATA_DIR = Path(".cache", "huggingface", "download")
_CHUNK = 1 << 20


def check_file(local_dir, name, pinned, shown):
    """(etag, None) when `local_dir/name` is the pinned revision's file, else (None, problem).

    `pinned` is a PinnedRepo; `shown` names the file in the problem text.
    """
    path = Path(local_dir) / name
    meta = Path(local_dir) / METADATA_DIR / f"{name}.metadata"
    if not path.is_file():
        return None, f"{shown} is missing"
    if not meta.is_file():
        return None, f"{shown} has no hf download metadata ({meta})"
    lines = meta.read_text(encoding="utf-8", errors="replace").splitlines()
    commit = lines[0].strip() if lines else ""
    etag = lines[1].strip().strip('"') if len(lines) > 1 else ""
    if commit != pinned.revision:
        return None, (
            f"{shown} was downloaded at revision {commit or '?'}, not the pinned "
            f"{pinned.revision} of {pinned.repo}"
        )
    found = etag_digest(path, etag)
    if found is None:
        return None, f"{shown} metadata has an unrecognised etag {etag!r}"
    if found != etag:
        scheme = "sha256" if len(etag) == 64 else "git blob sha1"
        return None, f"{shown} {scheme} differs from its etag {etag}"
    return etag, None


def check_snapshot(local_dir, required, pinned, shown):
    """Problems with a `--local-dir` snapshot of `pinned`: every `required` file must be
    present, and every file present (outside .cache) must be the pinned revision's file.

    Returns (problems, {name: etag} of the verified files).
    """
    local_dir = Path(local_dir)
    if not local_dir.is_dir():
        return [f"{shown} is missing"], {}
    present = {
        path.relative_to(local_dir).as_posix()
        for path in local_dir.rglob("*")
        if path.is_file() and path.relative_to(local_dir).parts[0] != METADATA_DIR.parts[0]
    }
    problems, verified = [], {}
    for name in sorted(present | set(required)):
        etag, problem = check_file(local_dir, name, pinned, f"{shown}/{name}")
        if problem:
            problems.append(problem)
        else:
            verified[name] = etag
    return problems, verified


def etag_digest(path, etag):
    """`path`'s digest in the scheme of a Hub etag: sha256 for an LFS file (64 hex), git
    blob sha1 for a plain git file (40 hex); None for an unrecognised etag."""
    path = Path(path)
    if re.fullmatch(r"[0-9a-f]{64}", etag):
        return digest(path, hashlib.sha256())
    if re.fullmatch(r"[0-9a-f]{40}", etag):
        return digest(path, hashlib.sha1(b"blob %d\0" % path.stat().st_size))
    return None


def digest(path, hasher):
    with Path(path).open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            hasher.update(chunk)
    return hasher.hexdigest()
