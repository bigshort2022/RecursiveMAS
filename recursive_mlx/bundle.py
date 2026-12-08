"""Local-only, hash-verified bundle admission; no MLX or network imports."""

import hashlib
import json
import os
import re
import shutil
from copy import deepcopy
from pathlib import Path

from recursive_mas.artifacts import builtin_model_config, text_model_config
from recursive_mas.catalog import SEQUENTIAL_ROLES, style_topology
from recursive_mas.contracts import identity

from .results import atomic_json



def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_file(root, relative, digest):
    root = Path(root).resolve()
    p = Path(relative)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError("artifact path escapes bundle")
    path = (root / p).resolve()
    if path != (root / p) or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("artifact missing or outside bundle")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid sha256")
    if sha256(path) != digest:
        raise ValueError("artifact checksum mismatch: " + relative)
    return path


def validate_bundle(manifest, *, schema=None):
    manifest = Path(manifest).resolve()
    if manifest.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("bundle manifest exceeds 8 MiB")
    data = json.loads(manifest.read_text())
    if not isinstance(data, dict):
        raise ValueError("bundle manifest must be an object")
    for key in ("roles", "outer", "files"):
        if not isinstance(data.get(key), dict):
            raise ValueError("bundle requires object: " + key)
    version = data.get("schema")
    style = data.get("style")
    if type(version) is not int or version not in (1, 2) or (version == 1 and style != "sequential_light"):
        raise ValueError("expected schema 1 sequential_light or schema 2 bundle")
    roles, edges = style_topology(style)
    if schema is not None and version != schema:
        raise ValueError(f"execution requires schema {schema}; migrate preview bundles explicitly")
    if set(data["roles"]) != set(roles) or set(data["outer"]) != set(edges):
        raise ValueError("bundle roles and directed edges must match its style")
    root, inventory = manifest.parent, data.get("files", {})
    if not inventory:
        raise ValueError("bundle requires complete file checksums")
    paths = {
        name: checked_file(root, name, digest) for name, digest in inventory.items()
    }
    configs = {}
    for role in roles:
        row = data["roles"][role]
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k]
            for k in ("model", "inner", "revision")
        ):
            raise ValueError("role requires model, inner and revision strings")
        model_dir = row["model"]
        local = (root / model_dir).resolve()
        if (
            Path(model_dir).is_absolute()
            or not local.is_relative_to(root)
            or not local.is_dir()
        ):
            raise ValueError("model directory must be local to bundle")
        for p in local.rglob("*"):
            if p.is_file() and p.relative_to(root).as_posix() not in inventory:
                raise ValueError("unhashed model file: " + str(p.relative_to(root)))
        cfg_path = local / "config.json"
        if cfg_path.relative_to(root).as_posix() not in paths:
            raise ValueError("missing model configuration")
        configs[role] = cfg = builtin_model_config(local, expected_family=_expected_family(style, role))
        if version == 1 and (cfg.get("quantization") or cfg.get("quantization_config")):
            raise ValueError("schema 1 requires unquantized roles")
        if row["inner"] not in paths:
            raise ValueError("missing inner link")
        if not any(local.glob("*.safetensors")):
            raise ValueError("model safetensors missing")
    for name in edges:
        if not isinstance(data["outer"][name], str) or data["outer"][name] not in paths:
            raise ValueError("missing outer link")
    peak = data.get("estimated_peak_bytes")
    if type(peak) is not int or peak <= 0:
        raise ValueError(
            "positive estimated_peak_bytes required; it is not a measured guarantee"
        )
    if version == 2:
        expected = manifest_v2(data, root, configs=configs)
        if data != expected:
            raise ValueError("incomplete or inconsistent schema 2 model/link lineage")
        seen = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p != manifest}
        if seen != set(inventory):
            raise ValueError("schema 2 inventory does not cover every bundle file")
    return data, root, identity(data)


_LIGHT_FAMILIES = dict(zip(SEQUENTIAL_ROLES, ("qwen3", "llama", "qwen2")))


def _expected_family(style, role):
    # The released light profile remains exact. Other style candidates admit
    # supported decoders independently; their bundle is not the released one.
    return _LIGHT_FAMILIES[role] if style == "sequential_light" else None


def _directory_files(inventory, name):
    directory = Path(name)
    return {
        path.relative_to(directory).as_posix(): digest
        for key, digest in inventory.items()
        if (path := Path(key)).is_relative_to(directory)
    }


def manifest_v2(data, root, *, configs=None):
    """Seal file-bound effective models and directed link endpoints."""
    root = Path(root)
    data = deepcopy(data)
    data["schema"] = 2
    data.setdefault("link_origin", "unqualified_local")
    _, edges = style_topology(data["style"])
    if data["link_origin"] not in ("unqualified_local", "preview_migration", "training_seed", "trained"):
        raise ValueError("invalid link lineage origin")
    inventory = data["files"]
    effective = {}
    for role, row in data["roles"].items():
        model_dir = row["model"]
        cfg = (
            builtin_model_config(root / model_dir, expected_family=_expected_family(data["style"], role))
            if configs is None else configs[role]
        )
        width = text_model_config(cfg).get("hidden_size")
        if type(width) is not int or width <= 0:
            raise ValueError(f"{role} requires a logical hidden size")
        quant = cfg.get("quantization")
        files = _directory_files(inventory, model_dir)
        if "fusion.json" in files:
            from .fusion import verify_fused

            proof = verify_fused(root / model_dir, files, cfg)
            if proof["role"] != role or "adapter" in row or "conversion.json" in files:
                raise ValueError("fused artifact must match its elected role without an additional adapter")
            if data["link_origin"] not in ("training_seed", "trained"):
                raise ValueError("fused role requires post-fusion link training")
        elif quant is not None:
            if (
                not isinstance(quant, dict) or quant.get("mode") != "affine"
                or quant.get("bits") not in (4, 8) or quant.get("group_size") != 64
                or "conversion.json" not in files
            ):
                raise ValueError("quantized roles require affine4/8 group64 with conversion lineage")
            conversion = json.loads((root / model_dir / "conversion.json").read_text())
            if (
                not isinstance(conversion, dict) or conversion.get("kind") != "quantized_base"
                or conversion.get("logical_width") != width
                or conversion.get("quantization") != quant
                or conversion.get("files") != {k: v for k, v in files.items() if k != "conversion.json"}
            ):
                raise ValueError("quantization conversion lineage does not match role inventory")
        elif cfg.get("quantization_config"):
            raise ValueError("quantization config lacks admitted MLX metadata")
        model_id = identity({"revision": row["revision"], "files": files})
        adapter = row.get("adapter")
        if adapter is not None:
            from .training.artifacts import base_identity_from_files, verify_adapter

            if not isinstance(adapter, str) or Path(adapter).is_absolute() or ".." in Path(adapter).parts:
                raise ValueError("adapter must be an inventoried local directory")
            adapter_files = _directory_files(inventory, adapter)
            if "adapter_manifest.json" not in adapter_files:
                raise ValueError("bundle lacks adapter inventory")
            base = base_identity_from_files(files)
            proof = verify_adapter(root / adapter, base_sha256=base.model_sha256, role=role)
            model_id = identity({"base": model_id, "adapter": proof["adapter_sha256"]})
            row["adapter_base_sha256"] = base.model_sha256
            if data["link_origin"] not in ("training_seed", "trained"):
                raise ValueError("adapted roles need post-adapter trained links; use training_seed for initialization")
        row.update(hidden_size=width, effective_model=model_id,
                   weight_policy="float" if quant is None else f"affine{quant['bits']}-g64")
        effective[role] = model_id
    data["link_lineage"] = {
        f"inner_{role}": {"source": effective[role], "target": effective[role],
                          "sha256": inventory[row["inner"]]}
        for role, row in data["roles"].items()
    }
    data["link_lineage"].update({
        edge: {"source": effective[src], "target": effective[dst], "sha256": inventory[data["outer"][edge]]}
        for edge, (src, dst) in edges.items()
    })
    if data["link_origin"] == "trained":
        _verify_trained_links(root, data, effective)
    return data


def migrate_bundle(source, destination, *, budget):
    """Verify and copy a preview bundle; the new manifest is published last."""
    budget.check()
    data, root, origin = validate_bundle(source, schema=1)
    destination = Path(destination).absolute()
    target = destination.resolve()
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError("migration destination cannot overlap the source bundle")
    destination.mkdir(mode=0o700)
    for name, digest in data["files"].items():
        budget.check()
        path = destination / name
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (root / name).open("rb") as src, path.open("xb") as out:
            shutil.copyfileobj(src, out, length=1024**2)
            out.flush()
            os.fsync(out.fileno())
        checked_file(destination, name, digest)
    data["link_origin"] = "preview_migration"
    data["preview_bundle_id"] = origin
    migrated = manifest_v2(data, destination)
    budget.check()
    path = destination / "bundle.json"
    atomic_json(path, migrated)
    return {"schema": 2, "bundle": str(path), "bundle_id": identity(migrated)}


def _verify_trained_links(root, data, effective):
    lineage = data["link_lineage"]
    markers = data.get("training_provenance")
    if not isinstance(markers, dict) or set(markers) != set(lineage):
        raise ValueError("trained bundle requires a training marker for every link")
    loaded = {}
    for key, name in markers.items():
        if not isinstance(name, str) or name not in data["files"]:
            raise ValueError("missing trained link marker inventory")
        if name not in loaded:
            path = root / name
            if path.stat().st_size > 1024 * 1024:
                raise ValueError("trained link marker exceeds 1 MiB")
            loaded[name] = json.loads(path.read_text(encoding="utf-8"))
        record = loaded[name]
        if not isinstance(record, dict) or record.get("schema_version") != 1:
            raise ValueError("invalid trained link marker schema")
        links, inputs = record.get("links", {}), record.get("inputs", {})
        if not isinstance(links, dict) or not isinstance(inputs, dict) or not isinstance(links.get(key, {}), dict):
            raise ValueError("invalid trained link marker schema")
        endpoints = links.get(key, {})
        if inputs.get("effective_models") != effective or any(
            endpoints.get(field) != value for field, value in lineage[key].items()
        ):
            raise ValueError("trained link lineage does not match effective model or weight")
        if not key.startswith("inner_") and inputs.get("inner_links") != {
            name: row for name, row in lineage.items() if name.startswith("inner_")
        }:
            raise ValueError("trained outer links were not optimized against these inner links")


def seal_bundle(layout, destination, *, budget):
    """Hash an explicitly prepared local asset tree and publish a v2 manifest."""
    from .results import RunLock, StorageUncertain

    root = Path(destination)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("seal requires a prepared real local directory")
    root = root.resolve()
    layout = Path(layout).resolve()
    path = root / "bundle.json"
    if layout.is_relative_to(root):
        raise ValueError("seal cannot embed its layout input")
    if not layout.is_file() or layout.stat().st_size > 1024 * 1024:
        raise ValueError("seal layout must be a bounded regular JSON file")
    data = json.loads(layout.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(data.get(key), dict) for key in ("roles", "outer")):
        raise ValueError("layout must declare style roles and edges")
    data.setdefault("style", "sequential_light")
    roles, edges = style_topology(data["style"])
    if set(data["roles"]) != set(roles) or set(data["outer"]) != set(edges):
        raise ValueError("layout must declare roles and edges matching its style")
    lock_dir = root.parent / f".{root.name}.seal"
    with RunLock(lock_dir):
        info = root.stat()
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("bundle directory must be private and owner controlled")
        if path.exists() or path.is_symlink():
            raise FileExistsError("bundle already has a manifest")
        data["files"] = {}
        for item in root.rglob("*"):
            budget.check()
            if item.is_symlink() or not (item.is_file() or item.is_dir()):
                raise ValueError("bundle tree must contain regular files and real directories")
            if item.is_file():
                data["files"][item.relative_to(root).as_posix()] = sha256(item)
        for row in data["roles"].values():
            if not isinstance(row, dict) or not all(
                isinstance(row.get(key), str) and row[key] for key in ("model", "inner", "revision")
            ) or Path(row["model"]).is_absolute() or ".." in Path(row["model"]).parts:
                raise ValueError("layout role must use a local model directory")
        sealed = manifest_v2(data, root)
        temp = root / ".bundle-verification.json"
        if temp.exists() or temp.is_symlink():
            raise ValueError("refusing to replace an existing verification file")
        atomic_json(temp, sealed)
        try:
            _, _, bundle_id = validate_bundle(temp, schema=2)
            budget.check()
            os.link(temp, path)
        finally:
            temp.unlink()
        try:
            directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError as exc:
            raise StorageUncertain("bundle manifest is visible but directory sync failed") from exc
    return {"schema": 2, "bundle": str(path), "bundle_id": bundle_id}
