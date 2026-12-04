---
status: in-progress
depends: [mlx-production-contracts]
specs:
  - docs/specs/mlx-production.md
---
# Plan: supervised worker and durable production execution

## Scope

Safe local Python/CLI lifecycle for inference, conversion and training. One cooperating host accelerator admission domain, dedicated workers, complete deadlines, observable cancellation and storage-failure behavior. No HTTP service, tenant sandbox, hard OS memory guarantee or distributed lease.

## Implements

`docs/specs/mlx-production.md` sections 4 and 9.

## Files and ownership

Create `recursive_mlx/{controller,worker,admission,resources}.py` and `tests_mlx/test_worker.py`. Modify `recursive_mlx/{runner,contracts,results,cli}.py`, existing recovery/runner tests and `docs/MLX_GUIDE.md`. Integration owner registers CLI/API commands once; training/cache owners use this lifecycle rather than adding another supervisor.

## Approach

- [ ] Turn `runner.run` into an internal typed worker operation; keep MLX imports, signals, environment, resource and allocator mutations entirely inside a fresh interpreter child. Public controller accepts `RunRequest` and returns `RunOutcome` from any caller thread.
- [ ] For `benchmark`, one fresh child serves one finite operation: load role models once, retain them over explicit warmup/sample/trial caps from the frozen protocol, and allocate fresh stage KV every trial. Apply the operation-wide deadline through startup/hash/load/compile, samples, durable receipts and confirmed teardown; hold the host lease until confirmed exit. No persistent daemon or model reuse across ordinary CLI invocations.
- [ ] Establish the parent deadline before parsing/hashing/loading and enforce it through confirmed process reaping. Spawn without a shell; pass an allowlisted environment, bounded structured IPC and explicit operation/profile references.
- [ ] Implement one accelerator lease shared by cooperating inference/training/conversion workers and a separate result-directory write lock. Preserve lease ownership while the child remains alive after parent death; replacement ownership must reconcile the child, not trust stale PID metadata.
- [ ] Admission includes full resident role bundle, cache allocated capacity, LoRA/links, context/output/latent limits, loading/conversion transients and training optimizer/graph estimates. Validate operator reserve and measured-profile provenance. Reject unknown capacity; report allocator limits as cooperative guidelines.
- [ ] Account for bounded compiled specializations, export/import artifacts, first-execution and loading peaks as well as KV. Reusable model/LoRA/link/config/runtime/export/compile signatures are separate from fresh stage state; evaluator-only changes do not invalidate generation.
- [ ] Implement cancellation states, cooperative signal, recorded configurable five-second default grace, escalation, kill and reap. Retain admission while exit is unconfirmed. Distinguish invalid input, capacity denial, cancellation, deadline, storage uncertainty and crash in stable outcomes.
- [ ] Drain event pipes continuously with bounded queues; a blocked/disconnected consumer cannot block deadline enforcement. Add `doctor`, `capabilities` and `status` as thin views of actual profile and ownership state; stage silence is not proof of death.
- [ ] Extend existing atomic receipts rather than replace them. Emit `sample_committed` only after durable publication. Handle ENOSPC, quota, permissions, failed rename/fsync, cancellation-publication races and lost terminal messages. Reconcile visible valid receipts after uncertain directory fsync without blind overwrite.
- [ ] Require private owner-controlled local output roots and bound event/checkpoint growth. Preserve payload privacy and immutable input artifacts. Fail closed on code/tool execution without a separately qualified boundary.
- [ ] Launch tiny actual worker operations from both CLI and a non-main-thread API caller. Run crash/cancellation/admission drills, then record operational behavior and update guide.
- [ ] If measured residual headroom and the benchmark plan's paired gates justify C++, host only the spec's prepared whole-stage executor in this same worker. Explicit MLX array/cache ownership lasts through completed work; expose offsets/valid lengths/capacity and cancellation/completion ordering, with no per-token Python callback/copy. Binding/GIL policy must allow cancellation notification; Python retains semantic orchestration, tokenization/retries, receipts and evaluation. No native dependency is required for worker, inference or training release.

## Validation

- [ ] Parent signal handlers/environment/resource limits/Metal state remain unchanged after successful and failed API calls.
- [ ] Concurrent jobs in different output directories, including inference versus training, admit at most one managed accelerator worker.
- [ ] Killing the parent cannot release admission while an owned child survives; a new controller either reconciles/stops it or refuses admission.
- [ ] Cancellation during hashing, import, loading, latent stages, decoding and persistence yields a truthful terminal state; stopped implies observed/reaped exit, not a request acknowledgment.
- [ ] Blocked event consumers cannot prevent escalation and reaping. Stable error/event schemas parse; routine events contain no prompts/golds/outputs/latents/secrets.
- [ ] Kill before/after receipt publication and before summary publication preserves committed samples and restarts only incomplete samples.
- [ ] Storage faults never yield a false completed summary; post-rename fsync uncertainty is reconciled, corruption fails closed, and cancellation does not erase already committed work.
- [ ] Actual offline worker smoke succeeds from an installed environment; startup-to-exit timings include preflight and cleanup.
- [ ] A bounded benchmark operation loads once, resets stage KV for each warmup/trial, enforces sample/trial caps and a single deadline, and retains admission until confirmed exit even on timeout or parent death. Resident sample-to-durable-receipt timings, whole-operation totals and fresh-process cold pairs remain distinct; reused receipts cannot be timing samples.

Proposed checks: `python -m unittest discover -s tests_mlx -p test_worker.py -v`, existing recovery tests, and `recursive-mas-mlx smoke` using the production controller. New command name is an implementation target. Real model pressure/soak belongs to release qualification.

## Risks / unknowns

Metal kernels and OS scheduling do not provide real-time termination guarantees. File locks are scoped to an approved local host/filesystem and do not police unrelated programs. Actual memory estimates and reserve values require approved hardware measurements; OOM diagnosis may be indeterminate without OS evidence and must not be invented.

## Notes

The owned controller covers CLI/API operations, inherited host lease, bounded private IPC, cancellation and reaping. Existing receipts remain the recovery authority. Full-profile memory and process/storage fault qualification remains open.

## Follow-ups

Multi-tenant service authentication, queues, fairness and hostile code isolation require a separate approved project, not an implicit extension of this plan.
