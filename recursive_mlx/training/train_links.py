"""Worker-owned optimization and immutable export of normalized-residual links."""

import json
import math
import os
import platform
import random
import tempfile
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path

from recursive_mas.artifacts import builtin_model_config, text_model_config
from recursive_mas.catalog import FINAL_ROLE, style_topology
from recursive_mas.contracts import chat_date, identity

from .. import bundle, runner
from ..results import RunLock, StorageUncertain, atomic_json
from . import artifacts, checkpoint, link_data
from .config import _local, _unique


@dataclass(frozen=True, slots=True)
class _Config:
    bundle: Path
    dataset: Path
    updates: int
    role: str | None = None
    task: str = "math"
    max_length: int = 1024
    batch_size: int = 1
    accumulation_steps: int = 1
    learning_rate: float = 5e-4
    schedule: str = "constant"
    warmup_steps: int = 0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    cosine_weight: float = 1.0
    mse_weight: float = 0.0
    rounds: int = 1
    max_latent_tokens: int = 80
    supervise_final_only: bool = True
    non_last_loss_weight: float = 0.1
    recompute: bool = False
    seed: int = 42
    chat_date: str = "26 Jul 2024"
    solver_pre_question: bool = False
    checkpoint_every: int = 0
    resume: Path | None = None

    @classmethod
    def read(cls, path, operation):
        if not path.is_file() or path.stat().st_size > 64 * 1024:
            raise ValueError("link training configuration must be a local JSON file of at most 64 KiB")
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        inner = {"role", "accumulation_steps", "cosine_weight", "mse_weight"}
        outer = {"rounds", "max_latent_tokens", "supervise_final_only", "non_last_loss_weight", "recompute"}
        # Reference-sensitive recipe fields are explicit: native defaults are not the reference recipe.
        required = {"bundle", "dataset", "updates", "schedule", "warmup_steps", "batch_size", "max_length"}
        required |= {"role", "accumulation_steps"} if operation == "inner_train" else {"rounds"}
        invalid = outer if operation == "inner_train" else inner
        if type(raw) is not dict:
            raise ValueError("link training configuration must be a JSON object")
        missing = sorted(required - raw.keys())
        if missing:
            raise ValueError(f"link training configuration must set the reference recipe fields: {', '.join(missing)}")
        if not raw.keys() <= ({f.name for f in fields(cls)} - invalid):
            raise ValueError("invalid configuration fields for the link training operation")
        for key in ("bundle", "dataset", "resume"):
            if key != "resume" or raw.get(key) is not None:
                raw[key] = _local(path.parent, raw[key], directory=key == "resume")
        cfg = cls(**raw)
        if ((operation == "inner_train" and (type(cfg.role) is not str or not cfg.role))
                or cfg.task not in ("math", "choice", "code") or cfg.schedule not in ("constant", "cosine")):
            raise ValueError("unsupported link training role, task or schedule")
        for key, low, high in (("updates", 1, 10_000), ("max_length", 2, 32768), ("batch_size", 1, 32),
                               ("accumulation_steps", 1, 1024), ("rounds", 1, 16), ("max_latent_tokens", 0, 32768),
                               ("seed", 0, 2**32 - 1), ("warmup_steps", 0, cfg.updates),
                               ("checkpoint_every", 0, 10_000)):
            value = getattr(cfg, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} must be an integer in {low}..{high}")
        for key in ("learning_rate", "weight_decay", "max_grad_norm", "cosine_weight", "mse_weight", "non_last_loss_weight"):
            value = getattr(cfg, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative number")
        if not 0 < cfg.learning_rate <= 1 or cfg.cosine_weight + cfg.mse_weight <= 0:
            raise ValueError("training requires a positive learning rate and alignment weight")
        if cfg.warmup_steps == cfg.updates == 1:
            raise ValueError("the single configured update would use zero learning rate")
        for key in ("recompute", "solver_pre_question", "supervise_final_only"):
            if type(getattr(cfg, key)) is not bool:
                raise ValueError(f"{key} must be boolean")
        chat_date(cfg.chat_date)
        return cfg

    def effective(self):
        # Locations and checkpoint cadence are not numerical run parameters.
        return {k: v for k, v in asdict(self).items() if k not in {"bundle", "dataset", "resume", "checkpoint_every"}}


def _bindings(operation, cfg, style):
    if operation == "inner_train":
        return {f"inner_{cfg.role}": (cfg.role, cfg.role)}
    _, edges = style_topology(style)
    if style in ("sequential_light", "sequential_scaled"):
        from .outer import active_outer_edges

        active = active_outer_edges(cfg.rounds)
    else:
        from .style_data import active_style_edges

        active = active_style_edges(style, cfg.rounds)
    return {edge: edges[edge] for edge in active}


def _estimate_bytes(cfg, data, root, endpoints, *, inner, budget):
    """Reserve inventory and training-specific workspace before loading any roles."""
    budget.check()
    resident = sum((root / path).stat().st_size for path in data["files"])
    work = 0
    for role in ((cfg.role,) if inner else data["roles"]):
        budget.check()
        model = text_model_config(builtin_model_config(root / data["roles"][role]["model"]))
        width = data["roles"][role]["hidden_size"]
        layers, heads, ff, vocab = (model.get(k) for k in ("num_hidden_layers", "num_attention_heads", "intermediate_size", "vocab_size"))
        if any(type(v) is not int or v <= 0 for v in (layers, heads, ff, vocab)):
            raise ValueError(f"{role} lacks dimensions for training memory admission")
        context = cfg.max_length
        # Full causal stage representation, conservatively counting attention
        # scores even if the backend uses fused SDPA. Recompute does not relax admission.
        per_layer = 4 * (2 * heads * context**2 + context * (12 * width + 4 * ff))
        stage = per_layer * (1 if inner else layers)
        if role == FINAL_ROLE[data["style"]] and not inner:
            stage += 4 * 4 * context * vocab  # projected logits, CE and their gradients
        work += stage * (cfg.batch_size if inner else cfg.rounds)
    link_elements = 0
    for src, dst in endpoints.values():
        s, d = (data["roles"][role]["hidden_size"] for role in (src, dst))
        link_elements += (2 * s**2 + 6 * s) if inner else (3 * s * d + 2 * d**2 + 2 * s + 6 * d)
    return max(data["estimated_peak_bytes"], resident) + work + 4 * 10 * link_elements


class _Sampler:
    """Reference ``DataLoader(shuffle=True, drop_last=True)``: full batches, remainder dropped each epoch."""

    def __init__(self, size, batch_size, generator):
        if size < batch_size:
            raise ValueError("link training dataset is smaller than one batch; the reference drop_last loader is empty")
        self.size, self.batch_size, self.generator = size, batch_size, generator
        self.end = size // batch_size * batch_size
        self.epoch = self.cursor = 0
        self.permutation = ()

    @property
    def epoch_finished(self):
        return self.cursor == self.end

    def take(self):
        if not self.permutation or self.epoch_finished:
            self.epoch += bool(self.permutation)
            self.permutation = tuple(map(int, self.generator.permutation(self.size)))
            self.cursor = 0
        start = self.cursor
        self.cursor = start + self.batch_size
        return self.permutation[start:self.cursor]

    def restore(self, progress, cfg):
        window = self.batch_size * cfg.accumulation_steps
        cursor = progress.sampler_cursor
        completed_in_epoch = (cursor + window - 1) // window
        updates_per_epoch = (self.end + window - 1) // window
        if (len(progress.sampler_permutation) != self.size or not cursor
                or cursor != min(completed_in_epoch * window, self.end)
                or progress.update != progress.sampler_epoch * updates_per_epoch + completed_in_epoch):
            raise ValueError("link checkpoint sampler does not match the configured update boundary")
        self.epoch, self.cursor, self.permutation = progress.sampler_epoch, cursor, progress.sampler_permutation


def _runtime(mx, *, budget):
    directory = Path(__file__).parent
    names = ("train_links.py", "link_data.py", "inner.py", "outer.py", "losses.py", "optim.py",
             "checkpoint.py", "config.py", "style_data.py", "outer_mixture.py",
             "outer_distillation.py", "outer_deliberation.py")
    environment = identity({"domain": "native-link-environment-v1", "runtime": runner.runtime_identity(),
                            "platform": platform.platform(), "device": str(mx.default_device()),
                            "sources": {p: artifacts.file_sha256(directory / p, budget=budget) for p in names}})
    return checkpoint.CheckpointRuntime.current(environment)


def _check_peak(mx, budget):
    budget.check()
    if mx.get_peak_memory() > budget.memory_budget_bytes:
        raise MemoryError("observed link training MLX peak exceeds its admitted budget")


def _optimizer_slots(parameters):
    return {f"{kind}.{name}": value for name, value in parameters.items() for kind in ("mean", "variance")}


def _restore(cfg, sampler, run, parameters):
    from .optim import AdamWMoments

    loaded = checkpoint.load_checkpoint(cfg.resume, expected_identity=run, expected_trainable=parameters,
                                        expected_optimizer=_optimizer_slots(parameters))
    progress, state = loaded.progress, loaded.optimizer_state
    update = progress.update
    if (not 0 < update <= cfg.updates or progress.accumulation_steps != cfg.accumulation_steps
            or progress.schedule_state != {"name": cfg.schedule, "next_update": update}
            or len(progress.step_history) != update or progress.step_history[-1].get("update") != update
            or state != {"name": "adamw", "steps": dict.fromkeys(parameters, update)}):
        raise ValueError("link checkpoint update, schedule or optimizer state does not match")
    sampler.restore(progress, cfg)
    loaded.restore_rng(sampler.generator)
    moments = {name: AdamWMoments(update, loaded.optimizer_tensors[f"mean.{name}"],
                                 loaded.optimizer_tensors[f"variance.{name}"]) for name in parameters}
    return update, loaded.trainable, moments, list(progress.step_history)


def _save(cfg, sampler, run, output, weights, moments, history):
    update = len(history)
    # The codec stores nominal update slots (even at the short epoch tail).
    # The history preserves the actual number of evaluated microbatches.
    progress = checkpoint.TrainingProgress(update * cfg.accumulation_steps, update, cfg.accumulation_steps,
                                           sampler.epoch, sampler.permutation, sampler.cursor,
                                           {"name": cfg.schedule, "next_update": update}, tuple(history))
    optimizer = _moment_arrays(moments)
    try:
        checkpoint.save_checkpoint(output / f"checkpoint-{update}", identity=run, progress=progress,
                                   trainable=weights, optimizer_tensors=optimizer,
                                   optimizer_state={"name": "adamw", "steps": {k: m.step for k, m in moments.items()}},
                                   numpy_generator=sampler.generator)
    except checkpoint.CheckpointDurabilityError as exc:
        raise StorageUncertain(str(exc)) from exc


def _train(operation, cfg, rows, models, inner, outer, *, endpoints, run, output, budget, emit, style="sequential_light"):
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx.utils import tree_flatten, tree_unflatten

    from .inner import apply_link, inner_objective
    from .optim import accumulate_gradients, adamw_step, inner_gradient_scale, learning_rate_at
    from .outer import outer_objective

    is_inner = operation == "inner_train"
    styled = style not in ("sequential_light", "sequential_scaled")
    trainable = nn.Module()
    trainable.links = {name: inner[cfg.role] if is_inner else outer[name] for name in endpoints}
    trainable.set_dtype(mx.float32)
    parameters = dict(tree_flatten(trainable.trainable_parameters()))
    mx.eval(parameters)

    if is_inner:
        def differentiated(examples):
            result = inner_objective(models[cfg.role], partial(apply_link, trainable.links[f"inner_{cfg.role}"]),
                                     examples, cosine_weight=cfg.cosine_weight, mse_weight=cfg.mse_weight)
            return result["loss"], result["adapter_cosine_loss"], result["adapter_mse_loss"]

        names = ("loss", "cosine_loss", "mse_loss")
    else:
        frozen = {role: partial(apply_link, module) for role, module in inner.items()}

        def differentiated(pack):
            projected = {edge: partial(apply_link, module) for edge, module in trainable.links.items()}
            if styled:
                from .style_data import style_objective

                result = style_objective(
                    style, models, frozen, projected, pack, rounds=cfg.rounds,
                    latent_steps=cfg.max_latent_tokens,
                    nonfinal_loss_weight=0.0 if cfg.supervise_final_only else cfg.non_last_loss_weight,
                    recompute=cfg.recompute,
                )
            else:
                result = outer_objective(models, frozen, projected, pack, rounds=cfg.rounds,
                                         max_latent_tokens=cfg.max_latent_tokens, supervise_final_only=cfg.supervise_final_only,
                                         non_last_loss_weight=cfg.non_last_loss_weight, recompute=cfg.recompute)
            return result["loss"], *result["round_losses"]

        names = ("loss", *(f"round_{i + 1}_loss" for i in range(cfg.rounds)))
    value_grad = nn.value_and_grad(trainable, differentiated)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    mx.random.seed(cfg.seed)
    sampler = _Sampler(len(rows), cfg.batch_size, np.random.default_rng(cfg.seed))
    history, moments = [], {}
    completed = 0
    if cfg.resume is not None:
        completed, parameters, moments, history = _restore(cfg, sampler, run, parameters)
        trainable.update(tree_unflatten(list(parameters.items())))
    start = "fresh" if cfg.resume is None else "exact_resume"

    def due(update):
        return update == cfg.updates or (cfg.checkpoint_every and update % cfg.checkpoint_every == 0)

    checkpoint.require_unpublished(output, filter(due, range(completed + 1, cfg.updates + 1)))
    emit({"type": "training_started", "operation": operation, "start": start, "update": completed})

    for update in range(completed + 1, cfg.updates + 1):
        sums = dict.fromkeys(names, 0.0)
        gradients, examples, supervised, microbatches = {}, 0, 0, 0

        def accumulate(minibatch, weight):
            nonlocal gradients
            _check_peak(mx, budget)
            values, nested = value_grad(minibatch)
            gradients = accumulate_gradients(gradients, dict(tree_flatten(nested)))
            mx.eval(values, gradients)
            for name, value in zip(names, values, strict=True):
                number = value.item()
                if not math.isfinite(number):
                    raise ValueError("nonfinite link training objective")
                sums[name] += weight * number
            _check_peak(mx, budget)

        for _ in range(cfg.accumulation_steps):
            _check_peak(mx, budget)
            batch = [rows[i] for i in sampler.take()]
            microbatches += 1
            examples += len(batch)
            if is_inner:
                supervised += sum(row.supervised_tokens for row in batch)
                accumulate([row.example() for row in batch], len(batch))
            else:
                for row in batch:
                    if styled:
                        supervised += row.supervised_tokens * cfg.rounds
                        accumulate(row.bind(models), 1)
                    else:
                        supervised += row.solver.supervised_tokens * cfg.rounds
                        accumulate(row.example(models), 1)
            if sampler.epoch_finished:
                break  # The reference synchronizes its short last accumulation window.

        lr = learning_rate_at(cfg.learning_rate, update - 1, schedule=cfg.schedule,
                              warmup_steps=cfg.warmup_steps, total_steps=cfg.updates)
        if not _finite(mx, gradients):
            raise ValueError("nonfinite link gradients")
        parameters, moments = adamw_step(parameters, gradients, moments, learning_rate=lr, weight_decay=cfg.weight_decay,
                                         max_grad_norm=cfg.max_grad_norm, inner=is_inner,
                                         gradient_scale=inner_gradient_scale(cfg.accumulation_steps) if is_inner else 1 / examples)
        mx.eval(parameters, moments)
        if not _finite(mx, parameters) or not _finite(mx, _moment_arrays(moments)):
            raise ValueError("nonfinite link optimizer state")
        trainable.update(tree_unflatten(list(parameters.items())))
        _check_peak(mx, budget)
        record = {"update": update, "examples": examples, "supervised_tokens": supervised,
                  "microbatches": microbatches, "learning_rate": lr, **{k: v / examples for k, v in sums.items()}}
        history.append(record)
        emit({"type": "optimizer_update", "operation": operation, **record})
        if due(update):
            _check_peak(mx, budget)
            _save(cfg, sampler, run, output, parameters, moments, history)
            emit({"type": "training_checkpoint", "operation": operation, "update": update})
    metrics = {"start": start, "resumed_update": completed, "updates": cfg.updates, "dataset_examples": len(rows),
               "loss": history[-1]["loss"], "peak_mlx_bytes": mx.get_peak_memory(),
               **{key: sum(row[key] for row in history) for key in ("examples", "microbatches", "supervised_tokens")}}
    if not is_inner:
        metrics["round_losses"] = [history[-1][name] for name in names[1:]]
    else:
        metrics.update({name: history[-1][name] for name in names[1:]})
    return trainable.links, history, metrics


def _finite(mx, tensors):
    return mx.all(mx.stack([mx.all(mx.isfinite(value)) for value in tensors.values()])).item()


def _moment_arrays(moments):
    return {f"{kind}.{name}": getattr(moment, kind) for name, moment in moments.items() for kind in ("mean", "variance")}


def _publish(output, operation, cfg, *, modules, endpoints, data, bundle_id, run, history, metrics, estimate, budget):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    models = {name: row["effective_model"] for name, row in data["roles"].items()}
    run_id = identity(asdict(run))
    trained, inventory = {}, {}
    lineage = data["link_lineage"]
    inputs = {"effective_models": models,
              "inner_links": {f"inner_{role}": lineage[f"inner_{role}"] for role in models} if operation == "outer_train" else {},
              "initial_links": {name: lineage[name] for name in endpoints}}
    with tempfile.TemporaryDirectory(prefix=".pending-links-", dir=output) as tmp:
        stage = Path(tmp)
        for key, (src, dst) in endpoints.items():
            budget.check()
            file = f"{key}.safetensors"
            endpoint = {"source_role": src, "target_role": dst, "source": models[src], "target": models[dst]}
            with (stage / file).open("xb") as stream:
                mx.save_safetensors(stream, dict(tree_flatten(modules[key].parameters())),
                                    metadata={**endpoint, "operation": operation, "input_bundle": bundle_id,
                                              "training_identity": run_id})
                stream.flush()
                os.fsync(stream.fileno())
            inventory[file] = artifacts.file_sha256(stage / file, budget=budget)
            trained[key] = {**endpoint, "file": file, "sha256": inventory[file]}
        receipt = "training_receipt.json"
        atomic_json(stage / receipt, {"schema_version": 1, "config": cfg.effective(), "link_dtype": "float32",
                                     "identity": asdict(run),
                                     "initialization": "input_bundle_links", "estimated_peak_bytes": estimate,
                                     "qualification": "supported_unqualified", "step_history": history, **metrics})
        inventory[receipt] = artifacts.file_sha256(stage / receipt, budget=budget)
        manifest = "link_manifest.json"
        atomic_json(stage / manifest, {"schema_version": 1, "operation": operation, "bundle_id": bundle_id,
                                      "inputs": inputs, "links": trained, "files": inventory})
        manifest_id = artifacts.file_sha256(stage / manifest, budget=budget)
        _check_peak(mx, budget)
        artifacts.publish_directory(stage, output / "links")
    return str(output / "links" / manifest), manifest_id


def train_links(operation, config_path, output, *, budget, emit):
    """Train a role's inner links or a style's directed outer edges."""
    if operation not in ("inner_train", "outer_train"):
        raise ValueError("unsupported link training operation")
    budget.check()
    limit = budget.memory_budget_bytes
    if type(limit) is not int or limit <= 0:
        raise ValueError("link training requires a positive admitted memory budget")
    config_path = Path(config_path).resolve(strict=True)
    cfg = _Config.read(config_path, operation)
    budget.check(cfg.max_length)
    output = Path(output).absolute()
    target = output.resolve()
    # In particular, RunLock must not create a directory inside a sealed bundle.
    for path in (cfg.bundle.parent, cfg.dataset, config_path):
        if target.is_relative_to(path) or path.is_relative_to(target):
            raise ValueError("link training output may not overlap its approved inputs")
    if cfg.resume is not None and target.is_relative_to(cfg.resume):
        raise ValueError("link training output may not be inside a checkpoint")
    data, root, bundle_id = bundle.validate_bundle(cfg.bundle, schema=2)
    style = data["style"]
    role_names, _ = style_topology(style)
    is_inner = operation == "inner_train"
    if is_inner and cfg.role not in role_names:
        raise ValueError("inner role is not present in the bundle's style")
    styled = style not in ("sequential_light", "sequential_scaled")
    if cfg.task == "code" and (is_inner or not styled):
        raise ValueError("the code task family is supported only for mixture, distillation and deliberation outer training")
    endpoints = _bindings(operation, cfg, style)
    estimate = _estimate_bytes(cfg, data, root, endpoints, inner=is_inner, budget=budget)
    if estimate > limit:
        raise MemoryError("estimated link training peak exceeds supplied memory budget")
    with RunLock(output):
        if os.path.lexists(output / "links"):
            raise FileExistsError("immutable link training output already exists")
        import mlx.core as mx

        models, inner, outer = runner.load_roles(root, data, budget, limit)
        for backend in models.values():
            backend.enable_input_gradients()
        roles = {name: (backend.tokenizer, backend.args.vocab_size) for name, backend in models.items()}
        shared = {"max_length": cfg.max_length, "chat_date": cfg.chat_date, "solver_pre_question": cfg.solver_pre_question}
        if is_inner:
            tokenizer, vocab_size = roles[cfg.role]
            prepare = partial(link_data.prepare_inner, role=cfg.role, tokenizer=tokenizer, vocab_size=vocab_size, **shared)
        elif styled:
            from .style_data import prepare_style

            if cfg.solver_pre_question:
                raise ValueError("solver_pre_question applies to sequential training only")
            prepare = partial(prepare_style, style=style, roles=roles, rounds=cfg.rounds,
                              max_length=cfg.max_length, chat_date=cfg.chat_date)
        else:
            prepare = partial(link_data.prepare_outer, roles=roles, rounds=cfg.rounds, **shared)

        def prepare_row(row):
            if row.get("task", row.get("task_family", cfg.task)) != cfg.task or row.get("task_family", cfg.task) != cfg.task:
                raise ValueError("row task differs from the configured task")
            if styled and is_inner and "input_ids" not in row:
                raise ValueError("non-sequential inner training requires the role's pre-tokenized teacher-forced row")
            return prepare({"task": cfg.task, **row})

        rows, source_digest = link_data.read_dataset(cfg.dataset, prepare_row, budget=budget)
        if is_inner and not any(row.supervised_tokens for row in rows):
            raise ValueError("inner training dataset contains no next-token supervision")
        # Effective model IDs already bind all approved tokenizer files, so this
        # conservative tokenizer identity never accepts a changed tokenizer.
        tokenizer = identity({role: data["roles"][role]["effective_model"]
                              for role in ((cfg.role,) if is_inner else role_names)})
        run = checkpoint.CheckpointIdentity(operation, bundle_id, source_digest, tokenizer,
                                            identity({"domain": "native-link-config-v1", **cfg.effective()}), _runtime(mx, budget=budget))
        modules, history, metrics = _train(operation, cfg, rows, models, inner, outer, endpoints=endpoints,
                                           run=run, output=output, budget=budget, emit=emit, style=style)
        manifest, digest = _publish(output, operation, cfg, modules=modules, endpoints=endpoints, data=data,
                                    bundle_id=bundle_id, run=run, history=history, metrics=metrics, estimate=estimate, budget=budget)
    return {"link_manifest": manifest, "link_manifest_sha256": digest, "bundle_id": bundle_id,
            "dataset_sha256": source_digest, "active_links": list(endpoints), "qualification": "supported_unqualified", **metrics}
