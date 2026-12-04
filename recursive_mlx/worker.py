"""One request per child. Terminal records travel on the inherited private socket."""

import json
import os
import signal
import socket
import sys
import threading

from recursive_mas.contracts import Budget, Cancelled, Limits, RunRequest, canonical

from .admission import CapacityError
from .controller import MAX_FRAME
from .resources import admit
from .results import StorageUncertain


def _execute(request, budget, emit):
    if request.operation == "migrate":
        from .bundle import migrate_bundle

        return migrate_bundle(request.bundle, request.output, budget=budget)
    if request.operation == "seal":
        from .bundle import seal_bundle

        return seal_bundle(request.config, request.output, budget=budget)
    if not request.dry_run:
        emit({"type": "admitted", **admit(request.memory_budget_bytes, request.reserve_bytes)})
    budget.memory_budget_bytes = request.memory_budget_bytes
    if request.operation == "benchmark":
        budget.check()
        from .benchmark.measure import measure

        return measure(request, budget, emit)
    if request.operation == "soak":
        from .benchmark.soak import soak

        return soak(request, budget, emit)
    budget.check()
    if request.operation == "infer":
        from .runner import run

        return run(request, request.limits, budget=budget, on_event=emit)
    if request.operation in ("quantize", "fuse", "role_train", "inner_train", "outer_train"):
        import mlx.core as mx

        mx.set_memory_limit(request.memory_budget_bytes)
        mx.set_cache_limit(0)
        budget.check()
        if request.operation == "quantize":
            from pathlib import Path
            from .bundle import sha256
            from .quantization import convert_base

            result = convert_base(request.input, request.output, bits=request.bits,
                                  budget=budget, emit=emit, keep_float=request.keep_float)
            return {
                "quantization": result["quantization"], "coverage": result["coverage"],
                "logical_width": result["logical_width"], "output": request.output,
                "conversion_sha256": sha256(Path(request.output) / "conversion.json"),
            }
        if request.operation == "fuse":
            from pathlib import Path
            from .bundle import sha256
            from .fusion import fuse_base

            result = fuse_base(request.input, request.adapter, request.output, bits=request.bits,
                               budget=budget, emit=emit)
            return {"output": request.output, "fusion_sha256": sha256(Path(request.output) / "fusion.json"),
                    "quantization": result["quantization"], "logical_width": result["logical_width"],
                    "qualification": "unqualified"}
        if request.operation == "role_train":
            from .training.role import train_role

            return train_role(request.config, request.output, budget=budget, emit=emit)
        from .training.train_links import train_links

        return train_links(request.operation, request.config, request.output, budget=budget, emit=emit)
    if request.operation == "smoke":
        from .engine import smoke
        import mlx.core as mx

        mx.set_memory_limit(request.memory_budget_bytes)
        mx.set_cache_limit(0)
        result = smoke(
            budget=budget, emit=emit, cache=request.cache, compile_selection=request.compile_selection,
            chunk_size=request.prefill_chunk_size, stream_tokens=request.stream_tokens,
        )
        if result["peak_mlx_bytes"] > request.memory_budget_bytes:
            raise MemoryError("observed MLX peak bytes exceed budget")
        return result
    if request.operation == "convert":
        from .conversion import convert_link

        budget.check()
        return convert_link(request.input, request.output, request.link_kind, request.in_dim, request.out_dim)
    raise ValueError("operation not supported by the installed worker")


def main():
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        def send(frame):
            data = canonical({"schema": 1, **frame}).encode() + b"\n"
            if len(data) > MAX_FRAME:
                raise ValueError("worker IPC frame exceeds its byte limit")
            channel.sendall(data)

        sample = threading.Event()
        for signo in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signo, lambda *_: sample.set())
        os.environ.update(
            MLX_ENABLE_TF32="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
        )

        def emit(event):
            send({"type": "event", "event": {"schema": 1, **event}})

        try:
            encoded = sys.stdin.buffer.read(MAX_FRAME + 1)
            if len(encoded) > MAX_FRAME:
                raise ValueError("request exceeds worker IPC byte limit")
            payload = json.loads(encoded)
            budget = Budget(Limits(**payload.pop("limits")), cancelled=sample.is_set,
                            deadline=payload.pop("deadline"))
            request = RunRequest(limits=budget.limits, **payload)
            budget.check()
            emit({"type": "worker_started", "operation": request.operation, "pid": os.getpid(),
                  "replicate": request.replicate})
            result = _execute(request, budget, emit)
            budget.check()
            send({"type": "terminal", "status": "ok", "result": result})
            return 0
        except Exception as exc:
            status = _error_code(exc)
            send({"type": "terminal", "status": status,
                  "error": {"code": status, "message": str(exc)[:4096]}})
            return 1


def _error_code(exc):
    for kinds, code in (
        (CapacityError, "capacity"), (Cancelled, "cancelled"), (TimeoutError, "deadline"),
        (StorageUncertain, "storage_uncertain"), (MemoryError, "out_of_memory"),
        ((ValueError, TypeError, FileNotFoundError), "invalid"), (OSError, "storage"),
    ):
        if isinstance(exc, kinds):
            return code
    return "worker_failed"


if __name__ == "__main__":
    raise SystemExit(main())
