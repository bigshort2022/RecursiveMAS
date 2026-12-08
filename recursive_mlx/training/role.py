"""Single-role MLX-LM SFT under a supervised worker's resource budget."""

import hashlib
import math
import os
import platform
import random
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from recursive_mas import prompts
from recursive_mas.artifacts import FULL_HISTORY_FAMILIES, builtin_model_config
from recursive_mas.contracts import canonical, identity

from ..results import RunLock, StorageUncertain
from . import artifacts, checkpoint, config, data


def _runtime(mx, *, budget):
    sources = (Path(__file__), Path(artifacts.__file__), Path(checkpoint.__file__),
               Path(config.__file__), Path(data.__file__), Path(prompts.__file__))
    environment = identity({
        "domain": "role-sft-environment-v1", "system": platform.platform(),
        "machine": platform.machine(), "device": str(mx.default_device()),
        "tf32": os.getenv("MLX_ENABLE_TF32"),
        "packages": {name: version(name) for name in ("mlx", "mlx-lm", "transformers", "tokenizers", "numpy")},
        "sources": {path.name: artifacts.file_sha256(path, budget=budget) for path in sources},
    })
    return checkpoint.CheckpointRuntime.current(environment)


def _local_base(cfg, metadata):
    from mlx_lm.utils import load_model, load_tokenizer

    quantization = metadata.get("quantization")
    text_config = metadata.get("text_config") or {}
    legacy = metadata.get("quantization_config") or text_config.get("quantization_config")
    if metadata.get("quantize_activations") or (quantization is None and legacy):
        raise ValueError("role training supports a float or native MLX affine base, not legacy or activation quantization")
    if quantization is not None:
        if type(quantization) is not dict:
            raise ValueError("invalid base quantization metadata")
        for profile in (quantization, *(v for v in quantization.values() if isinstance(v, dict))):
            if profile.get("bits") not in (4, 8) or profile.get("group_size") != 64 or profile.get("mode", "affine") != "affine":
                raise ValueError("role training requires affine4/affine8 group-64 quantization")
    rope = metadata.get("rope_parameters")
    overrides = None
    if rope is not None:
        if not isinstance(rope, dict) or "rope_theta" not in rope:
            raise ValueError("rope_parameters requires a flat object with rope_theta")
        scaling = {key: value for key, value in rope.items() if key != "rope_theta"}
        overrides = {"rope_theta": rope["rope_theta"],
                     "rope_scaling": None if scaling.get("rope_type") == "default" else scaling}
    model, resolved = load_model(cfg.model_dir, model_config=overrides)
    tokenizer = load_tokenizer(cfg.model_dir, {"trust_remote_code": False, "local_files_only": True,
                                               "chat_template_type": False, "tool_parser_type": None},
                               eos_token_ids=resolved.get("eos_token_id"))
    return model, tokenizer


def _prepare_splits(cfg, splits, tokenizer, vocab_size, stage, budget):
    batches, records = {}, {}
    for name, examples in splits.items():
        rows, digest, truncated, prompt_tokens, supervised = [], hashlib.sha256(), 0, 0, 0
        with (stage / f"{name}.jsonl").open("xb") as stream:
            for example in examples:
                budget.check()
                row = data.tokenize_example(example, tokenizer, max_length=cfg.max_length,
                                            vocab_size=vocab_size, date=cfg.chat_date)
                rows.append((row.ids, row.offset))
                truncated += row.truncated
                prompt_tokens += row.offset
                supervised += row.supervised
                line = (canonical({**asdict(example), "completion_offset": row.offset, "tokens": row.ids,
                                   "truncated_tokens": row.truncated}) + "\n").encode()
                stream.write(line)
                digest.update(line)
            stream.flush()
            os.fsync(stream.fileno())
        batches[name] = tuple(rows)
        records[name] = {"sha256": digest.hexdigest(), "examples": len(rows),
                         "groups": len({example.group for example in examples}),
                         "truncated_tokens": truncated,
                         "prompt_tokens": prompt_tokens, "supervised_tokens": supervised}
    return batches, records


def _attach_for_training(mx, model, loader):
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    expected = artifacts.expected_tensors(model, loader)
    model.freeze()
    frozen = dict(tree_flatten(model.parameters()))
    if tree_flatten(model.trainable_parameters()):
        raise ValueError("role base could not be frozen")
    params = loader["lora_parameters"]
    linear_to_lora_layers(model, loader["num_layers"], params)
    names = set(params["keys"])
    frozen = {
        f"{prefix}.linear.{leaf}" if prefix in names else name: tensor
        for name, tensor in frozen.items()
        for prefix, _, leaf in (name.rpartition("."),)
    }

    def guard():
        weights = dict(tree_flatten(model.trainable_parameters()))
        if weights.keys() != expected.keys() or any(
            tensor.dtype != mx.float32 or list(tensor.shape) != expected[name]["shape"]
            for name, tensor in weights.items()
        ):
            raise ValueError("only the exact selected LoRA A/B leaves may be trainable")
        current = dict(tree_flatten(model.parameters()))
        if len(current) != len(frozen) + len(weights) or any(current.get(name) is not initial
                                                               for name, initial in frozen.items()):
            raise ValueError("role training modified or replaced a frozen base parameter")
        return weights

    guard()
    return guard, expected


class _Sampler:
    def __init__(self, generator, size):
        self.generator = generator
        self.size = size
        self.epoch = self.cursor = 0
        self.permutation = ()

    def next(self, count):
        batch = []
        while len(batch) < count:
            if self.cursor == len(self.permutation):
                if self.permutation:
                    self.epoch += 1
                self.permutation = tuple(map(int, self.generator.permutation(self.size)))
                self.cursor = 0
            take = min(count - len(batch), self.size - self.cursor)
            batch.extend(self.permutation[self.cursor:self.cursor + take])
            self.cursor += take
        return batch

    def restore(self, progress, batch_size):
        if (len(progress.sampler_permutation) != self.size or not progress.sampler_cursor
                or progress.sampler_epoch * self.size + progress.sampler_cursor != progress.microstep * batch_size):
            raise ValueError("checkpoint sampler counters do not match the effective dataset and batch size")
        self.epoch = progress.sampler_epoch
        self.cursor = progress.sampler_cursor
        self.permutation = progress.sampler_permutation


def _batch(mx, iterate_batches, rows, cap):
    tokens, lengths = next(iterate_batches(rows, len(rows), cap))
    # v0.31.3 batches report exclusive ends; its loss uses an inclusive mask.
    # Without this conversion it supervises a padding token after shorter rows.
    return tokens, lengths - mx.array([0, 1], dtype=mx.int32)


def _evaluate(mx, model, rows, cfg, *, update, budget, loss, make_batch):
    model.eval()
    loss_total, tokens = 0.0, 0
    for index in range(0, len(rows), cfg.batch_size):
        budget.check()
        value, n = loss(model, *make_batch(rows[index:index + cfg.batch_size]))
        mx.eval(value, n)
        n = n.item()
        value = value.item()
        if not n or not math.isfinite(value):
            raise ValueError("role evaluation produced empty or nonfinite supervision")
        tokens += n
        loss_total += value * n
    budget.check()
    return {"update": update, "loss": loss_total / tokens, "supervised_tokens": tokens, "examples": len(rows)}


def _check_peak(mx, budget):
    budget.check()
    limit = getattr(budget, "memory_budget_bytes", None)
    if limit is not None and mx.get_peak_memory() > limit:
        raise MemoryError("observed role training MLX peak exceeds its admitted budget")


def _restore(cfg, *, optimizer, model, sampler, trainable, identity, flatten, unflatten, optimizer_spec):
    loaded = checkpoint.load_checkpoint(cfg.resume, expected_identity=identity, expected_trainable=trainable,
                                        expected_optimizer=dict(flatten(optimizer.state)))
    progress = loaded.progress
    warm_hash = loaded.optimizer_state.get("warm_start_adapter_sha256")
    if (not 0 < progress.microstep <= cfg.microsteps or progress.accumulation_steps != cfg.accumulation_steps
            or len(progress.step_history) != progress.update
            or loaded.optimizer_state != {**optimizer_spec, "warm_start_adapter_sha256": warm_hash}
            or (warm_hash is not None and not artifacts.is_sha256(warm_hash))
            or progress.schedule_state != {"name": cfg.schedule, "next_update": progress.update}
            or loaded.optimizer_tensors["step"].item() != progress.update):
        raise ValueError("checkpoint training counters, schedule or optimizer do not match")
    sampler.restore(progress, cfg.batch_size)
    model.load_weights(list(loaded.trainable.items()), strict=False)
    optimizer.state = unflatten(list(loaded.optimizer_tensors.items()))
    optimizer.init(model.trainable_parameters())
    loaded.restore_rng(sampler.generator)
    return progress.update, list(progress.step_history), warm_hash


def accumulate_microbatches(loss_grad, model, microbatches):
    """Token-weighted mean loss and gradient over microbatches, as if they were one batch."""
    import mlx.core as mx
    from mlx.utils import tree_map

    combined = None
    token_count, loss_total = 0, 0.0
    for batch in microbatches:
        (loss, n), grads = loss_grad(model, *batch)
        weighted = tree_map(lambda g: g * n, grads)
        combined = weighted if combined is None else tree_map(lambda a, b: a + b, combined, weighted)
        mx.eval(loss, n, combined)
        count, value = n.item(), loss.item()
        if not count or not math.isfinite(value):
            raise ValueError("role training produced empty or nonfinite supervision")
        token_count += count
        loss_total += value * count
    return tree_map(lambda g: g / token_count, combined), loss_total / token_count, token_count


def _run_training(cfg, *, model, loader, base, batches, run_identity, output, budget, emit):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.tuner.trainer import default_loss, iterate_batches

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    mx.random.seed(cfg.seed)
    sampler = _Sampler(np.random.default_rng(cfg.seed), len(batches["train"]))
    guard, expected = _attach_for_training(mx, model, loader)
    total_updates = cfg.microsteps // cfg.accumulation_steps
    schedule = cfg.learning_rate
    if cfg.schedule == "cosine":
        schedule = optim.cosine_decay(cfg.learning_rate, total_updates)
    cls = optim.AdamW if cfg.optimizer == "adamw" else optim.Adam
    options = {"betas": [0.9, 0.999], "eps": 1e-8, "bias_correction": True}
    if cfg.optimizer == "adamw":
        options["weight_decay"] = 0.01
    optimizer_spec = {"name": cfg.optimizer, **options}
    optimizer = cls(schedule, **options)
    optimizer.init(model.trainable_parameters())
    mx.eval(model.trainable_parameters(), optimizer.state)
    start = "fresh"
    history = []
    completed = 0
    warm_hash = None
    if cfg.resume:
        completed, history, warm_hash = _restore(
            cfg, optimizer=optimizer, model=model, sampler=sampler, trainable=guard(),
            identity=run_identity, flatten=tree_flatten, unflatten=tree_unflatten, optimizer_spec=optimizer_spec,
        )
        start = "exact_resume"
    elif cfg.warm_start:
        manifest = artifacts.verify_adapter(cfg.warm_start, base_sha256=base.model_sha256, role=cfg.role, budget=budget)
        if manifest["loader"] != loader or manifest["tensors"] != expected:
            raise ValueError("warm-start loader config or tensor specs do not match")
        warm = checkpoint.load_warm_start(cfg.warm_start / artifacts.WEIGHTS, expected_trainable=guard())
        model.load_weights(list(warm.items()), strict=False)
        warm_hash = manifest["adapter_sha256"]
        start = "warm_start"

    def due(update):
        microstep = update * cfg.accumulation_steps
        return microstep == cfg.microsteps or (cfg.checkpoint_every and microstep % cfg.checkpoint_every == 0)

    checkpoint.require_unpublished(output, filter(due, range(completed + 1, total_updates + 1)))
    emit({"type": "training_started", "role": cfg.role, "start": start, "update": completed})
    loss_grad = nn.value_and_grad(model, default_loss)

    def make_batch(rows):
        return _batch(mx, iterate_batches, rows, cfg.max_length)

    def microbatches():
        for _ in range(cfg.accumulation_steps):
            budget.check()
            yield make_batch([batches["train"][i] for i in sampler.next(cfg.batch_size)])

    for update in range(completed + 1, total_updates + 1):
        model.train()
        grads, mean_loss, token_count = accumulate_microbatches(loss_grad, model, microbatches())
        finite = mx.all(mx.stack([mx.all(mx.isfinite(g)) for _, g in tree_flatten(grads)]))
        if not finite.item():
            raise ValueError("nonfinite LoRA gradients")
        optimizer.update(model, grads)
        weights = guard()
        optimizer_tensors = dict(tree_flatten(optimizer.state))
        finite = mx.all(mx.stack([mx.all(mx.isfinite(tensor))
                                  for tensor in (*weights.values(), *optimizer_tensors.values())]))
        if not finite.item():
            raise ValueError("nonfinite updated LoRA weights or optimizer state")
        _check_peak(mx, budget)
        microstep = update * cfg.accumulation_steps
        record = {"microstep": microstep, "update": update, "loss": mean_loss,
                  "supervised_tokens": token_count, "learning_rate": optimizer.learning_rate.item()}
        if cfg.eval_every and microstep % cfg.eval_every == 0 and update < total_updates:
            record["validation"] = _evaluate(mx, model, batches["valid"], cfg, update=update, budget=budget,
                                             loss=default_loss, make_batch=make_batch)
        history.append(record)
        emit({"type": "optimizer_update", "role": cfg.role, **record})
        if due(update):
            _check_peak(mx, budget)
            progress = checkpoint.TrainingProgress(microstep, update, cfg.accumulation_steps, sampler.epoch,
                                                   sampler.permutation, sampler.cursor,
                                                   {"name": cfg.schedule, "next_update": update}, tuple(history))
            target = output / f"checkpoint-{update}"
            try:
                checkpoint.save_checkpoint(target, identity=run_identity, progress=progress, trainable=weights,
                                           optimizer_tensors=optimizer_tensors, numpy_generator=sampler.generator,
                                           optimizer_state={**optimizer_spec, "warm_start_adapter_sha256": warm_hash})
            except checkpoint.CheckpointDurabilityError as exc:
                raise StorageUncertain(str(exc)) from exc
            emit({"type": "training_checkpoint", "role": cfg.role, "update": update, "microstep": microstep})
    validation, final = (_evaluate(mx, model, batches[name], cfg, update=total_updates, budget=budget,
                                   loss=default_loss, make_batch=make_batch) for name in ("valid", "test"))
    _check_peak(mx, budget)
    emit({"type": "training_final_evaluation", "role": cfg.role, "validation": validation, "test": final})
    return guard(), {"start": start, "warm_start_adapter_sha256": warm_hash, "resumed_update": completed,
                     "updates": total_updates, "microsteps": cfg.microsteps, "final_validation": validation,
                     "final_eval": final, "step_history": history,
                     "optimizer": optimizer_spec,
                     "weighting": "equal_per_supervised_token_across_accumulated_microbatches",
                     "peak_mlx_bytes": mx.get_peak_memory()}


def train_role(config_path, output, *, budget, emit):
    """Train one role from explicit local files and publish its unfused adapter."""
    budget.check()
    cfg = config.RoleConfig.read(config_path)
    budget.check(cfg.max_length)
    metadata = builtin_model_config(cfg.model_dir)
    if metadata["model_type"] not in FULL_HISTORY_FAMILIES:
        raise ValueError("role LoRA currently requires an admitted full-history decoder family")
    context = metadata.get("max_position_embeddings")
    if context is not None and (type(context) is not int or cfg.max_length > context):
        raise ValueError("training sequence limit exceeds the base's declared context")
    if version("mlx-lm") != "0.31.3":
        raise ValueError("role training requires pinned mlx-lm 0.31.3")
    output = Path(output).absolute()
    resolved = output.resolve()
    for path in (cfg.model_dir, cfg.dataset, Path(config_path).resolve(), cfg.warm_start):
        if path is not None and (resolved.is_relative_to(path) or path.is_relative_to(resolved)):
            raise ValueError("training output must not overlap its approved inputs")
    if cfg.resume is not None and resolved.is_relative_to(cfg.resume):
        raise ValueError("training output must not be inside a checkpoint")
    with RunLock(output):
        adapter = output / "adapter"
        if os.path.lexists(adapter):
            raise FileExistsError("immutable adapter output already exists")
        source = data.load_splits(cfg.dataset, role=cfg.role, task=cfg.task, seed=cfg.split_seed,
                                  solver_pre_question=cfg.solver_pre_question, budget=budget)
        if len(source.examples["train"]) < cfg.batch_size:
            raise ValueError("train split must contain at least batch_size examples")
        source_sha256 = source.sha256
        base = artifacts.base_identity(cfg.model_dir, budget=budget)
        with tempfile.TemporaryDirectory(prefix=".pending-splits-", dir=output) as temporary:
            budget.check()
            import mlx.core as mx
            import mlx.nn as nn

            runtime = _runtime(mx, budget=budget)
            model, tokenizer = _local_base(cfg, metadata)
            _check_peak(mx, budget)
            actual_quantized = {key: {"mode": leaf.mode, "bits": leaf.bits, "group_size": leaf.group_size}
                                for key, leaf in model.named_modules()
                                if isinstance(leaf, (nn.QuantizedLinear, nn.QuantizedEmbedding))}
            if bool(metadata.get("quantization")) != bool(actual_quantized):
                raise ValueError("declared quantization does not match the base's actual loaded modules")
            loader = artifacts.loader_config(model, targets=cfg.targets, num_layers=cfg.num_layers,
                                             rank=cfg.rank, scale=cfg.scale, dropout=cfg.dropout)
            stage = Path(temporary)
            batches, splits = _prepare_splits(cfg, source.examples, tokenizer, model.args.vocab_size, stage, budget)
            del source
            dataset_sha256 = identity({"domain": "role-sft-dataset-v1", "source": source_sha256, "splits": splits})
            run_identity = checkpoint.CheckpointIdentity("train-role:" + cfg.role, base.model_sha256,
                                                         dataset_sha256, base.tokenizer_sha256, cfg.sha256, runtime)
            weights, metrics = _run_training(cfg, model=model, loader=loader, base=base, batches=batches,
                                             run_identity=run_identity, output=output, budget=budget, emit=emit)
            # Splits carry gold data in a separate private directory, never in
            # the adapter consumed by inference.
            budget.check()
            destination = output / "splits"
            if destination.exists():
                for name, details in splits.items():
                    if artifacts.file_sha256(destination / f"{name}.jsonl", budget=budget) != details["sha256"]:
                        raise ValueError("existing immutable splits do not match this run")
            else:
                artifacts.publish_directory(stage, destination)
            receipt = {"schema_version": 1, "identity": asdict(run_identity), "config": cfg.effective,
                       "render_policy": "native-shared-nonthinking", "adapter_config": loader,
                       "base_quantized_modules": actual_quantized, "source_sha256": source_sha256,
                       "splits": splits, **metrics}
            manifest = artifacts.publish_adapter(adapter, base=base, role=cfg.role, loader=loader,
                                                 receipt=receipt, weights=weights, budget=budget)
    return {"adapter": str(adapter), "role": cfg.role, "base_sha256": base.model_sha256,
            "adapter_sha256": manifest["adapter_sha256"], "dataset_sha256": dataset_sha256,
            **{key: value for key, value in metrics.items() if key != "step_history"}}
