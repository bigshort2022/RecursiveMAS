"""Compare a Reference Checkpoint Backbone with its base model, tensor by tensor.

Stdlib only so it runs on a bare ``python3``. Reads safetensors headers directly
and streams each tensor's byte range into sha256; files are never loaded whole.

Accepts a directory holding ``model.safetensors`` or a sharded directory holding
``model.safetensors.index.json``. Prints one JSON object to stdout. Exit codes:
0 identical/different, 1 error (JSON ``error`` object), 2 usage.
"""

import argparse
import hashlib
import json
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

SINGLE = "model.safetensors"
INDEX = "model.safetensors.index.json"
MAX_HEADER_BYTES = 100 * 1024 * 1024
CHUNK = 8 * 1024 * 1024


class UsageError(ValueError):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def read_header(path):
    """Return {name: (dtype, shape, abs_start, abs_end)} for one safetensors file."""
    size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors prefix")
        (n,) = struct.unpack("<Q", prefix)
        if n > MAX_HEADER_BYTES or 8 + n > size:
            raise ValueError(f"{path}: invalid header length {n}")
        header = json.loads(f.read(n).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: header is not a JSON object")
    data_start = 8 + n
    out = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype, shape = entry["dtype"], list(entry["shape"])
            start, end = entry["data_offsets"]
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"{path}: malformed entry for {name!r}") from exc
        if not isinstance(dtype, str):
            raise ValueError(f"{path}: bad dtype for {name!r}")
        if not (isinstance(entry["shape"], list) and all(is_count(d) for d in shape)):
            raise ValueError(f"{path}: bad shape for {name!r}")
        if not (is_count(start) and is_count(end) and start <= end):
            raise ValueError(f"{path}: bad data_offsets for {name!r}")
        if data_start + end > size:
            raise ValueError(f"{path}: data_offsets for {name!r} exceed file size")
        out[name] = (dtype, shape, data_start + start, data_start + end)
    return out


def is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_str_map(value):
    return isinstance(value, dict) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    )


def load_tensors(directory):
    """Return {name: (path, dtype, shape, abs_start, abs_end)}; at least one tensor."""
    directory = Path(directory)
    out = load_index(directory) if (directory / INDEX).is_file() else load_single(directory)
    if not out:
        raise ValueError(f"{directory}: model has no tensors")
    return out


def load_single(directory):
    single = directory / SINGLE
    if not single.is_file():
        raise ValueError(f"{directory}: neither {SINGLE} nor {INDEX} found")
    return {name: (single, *t) for name, t in read_header(single).items()}


def load_index(directory):
    index = directory / INDEX
    data = json.loads(index.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not is_str_map(data.get("weight_map")):
        raise ValueError(f"{index}: weight_map must be an object of string to string")
    weight_map = data["weight_map"]
    shards = {}
    for shard in sorted(set(weight_map.values())):
        if shard in ("", ".", "..") or Path(shard).name != shard:
            raise ValueError(f"{index}: shard {shard!r} is outside the directory")
        shards[shard] = read_header(directory / shard)
    out = {}
    for name, shard in weight_map.items():
        if name not in shards[shard]:
            raise ValueError(f"{index}: {name!r} not present in {shard}")
        out[name] = (directory / shard, *shards[shard][name])
    for shard, header in shards.items():
        extra = sorted(header.keys() - weight_map.keys())
        if extra:
            raise ValueError(f"{directory / shard}: {extra[0]!r} missing from weight_map")
    return out


def tensor_sha256(path, start, end, handles, view):
    """sha256 of bytes [start, end) of path, read through the caller's buffer view."""
    f = handles.get(path)
    if f is None:
        f = handles[path] = path.open("rb")
    f.seek(start)
    digest = hashlib.sha256()
    remaining = end - start
    while remaining:
        n = f.readinto(view[: min(len(view), remaining)])
        if not n:
            raise ValueError(f"{path}: unexpected end of file")
        digest.update(view[:n])
        remaining -= n
    return digest.hexdigest()


def compare(reference_dir, base_dir):
    ref = load_tensors(reference_dir)
    base = load_tensors(base_dir)
    common = sorted(ref.keys() & base.keys())
    differing = []
    handles = {}
    view = memoryview(bytearray(CHUNK))
    try:
        for name in common:
            rpath, rdtype, rshape, rs, re_ = ref[name]
            bpath, bdtype, bshape, bs, be = base[name]
            if rdtype != bdtype:
                differing.append({"name": name, "reason": "dtype"})
            elif rshape != bshape:
                differing.append({"name": name, "reason": "shape"})
            elif re_ - rs != be - bs or tensor_sha256(
                rpath, rs, re_, handles, view
            ) != tensor_sha256(bpath, bs, be, handles, view):
                differing.append({"name": name, "reason": "bytes"})
    finally:
        for f in handles.values():
            f.close()
    only_ref = sorted(ref.keys() - base.keys())
    only_base = sorted(base.keys() - ref.keys())
    return {
        "status": "different" if (differing or only_ref or only_base) else "identical",
        "only_in_reference": only_ref,
        "only_in_base": only_base,
        "differing": differing,
        # Number of tensor names present in both and compared.
        "tensor_count": len(common),
    }


def parser():
    p = Parser(description="Compare a Reference Checkpoint Backbone with its base model.")
    p.add_argument("--role", required=True)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--reference-repo")
    p.add_argument("--reference-revision")
    p.add_argument("--base-repo")
    p.add_argument("--base-revision")
    return p


def main(argv=None):
    try:
        args = parser().parse_args(argv)
        result = compare(args.reference, args.base)
        out = {
            "role": args.role,
            "reference_repo": args.reference_repo,
            "reference_revision": args.reference_revision,
            "base_repo": args.base_repo,
            "base_revision": args.base_revision,
            **result,
            "compared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        print(json.dumps(out))
        return 0
    except UsageError as exc:
        print(json.dumps({"error": {"code": "usage", "message": str(exc)}}))
        return 2
    except (ValueError, OSError) as exc:
        print(json.dumps({"error": {"code": type(exc).__name__, "message": str(exc)}}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
