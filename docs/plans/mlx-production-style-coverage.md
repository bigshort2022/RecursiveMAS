---
status: in-progress
depends: [mlx-production-release]
specs:
  - docs/specs/mlx-production.md
---
# Plan: graduate additional families and collaboration styles

## Scope

Extend native inference/training beyond sequential-light one exact family/topology at a time: sequential-scaled, mixture, distillation, then deliberation. Retain explicit algorithms and independently scoped qualification. Tool-enabled production requires an external isolation/broker contract; ordinary local subprocess execution is not accepted as a sandbox.

## Implements

`docs/specs/mlx-production.md` sections 1, 5, 8 and 11, additional-style scope; tool restrictions inherit [`mlx-port.md`](../specs/mlx-port.md) section 12.

## Files and ownership

Create `recursive_mlx/styles/{__init__,mixture,distillation,deliberation}.py`, corresponding `recursive_mlx/training/outer_{mixture,distillation,deliberation}.py`, `tests_mlx/test_styles.py`, and `docs/MLX_CAPABILITIES.md`. Extend existing sequential engine/shared catalog, family adapters, bundle/profile admission and qualification matrix. Do not create a generic graph scheduler.

## Approach

- [ ] Inventory exact released model revisions and decoder seams per proposed style; unsupported Gemma/Qwen3.5/other architectures do not become supported because mlx-lm can generate text. Verify supplied-embedding hidden states, tied heads, mask/position semantics, native sliding/hybrid/recurrent cache types and input-gradient support independently.
- [ ] Sequential-scaled: preserve planner/critic/solver/feedback semantics with qualified new family configurations and complete bundle resource admission.
- [ ] Mixture: implement three specialist->summarizer plus summarizer feedback edges, role prompts and inference/training round semantics from reference. Independent specialist execution is an optional measured scheduling profile, not permission to multiply memory beyond admission.
- [ ] Distillation: implement expert<->learner and separate teacher-forced outer training. Document that both roles still execute at inference; do not advertise standalone distilled-model deployment without a separate trained/exported design.
- [ ] Deliberation: first implement numerical/reflection transitions with deterministic pre-recorded tool-result fixtures for semantic checks. Real production tool calls require an allowlisted broker with credentials, budget/rate bounds, audit and independently qualified filesystem/network/process isolation. A mock tool path never qualifies real tool support.
- [ ] Add compatible data/role/mask contracts and strict evaluation per style. Port each outer objective with frozen-base input-gradient/optimizer parity and update-boundary checkpoint support; do not reinterpret role SFT as style-link training.
- [ ] Run actual uncached/cached/quantized style inference and corresponding training on admitted local fixtures, then approved full-model quality/resource campaigns. Graduate each exact profile separately; retain visible unsupported states for absent tool brokers or families.
- [ ] Update capability docs and guides only with verified family/style/inference/training distinctions and tool isolation limits. Remove obsolete hardcoded sequential assumptions only when all callers migrate to the existing static catalog.

## Validation

- [ ] Each added family proves supplied-embedding hidden/logit/cache/gradient behavior and numerical tolerances; full history/sliding/hybrid semantics are not silently replaced.
- [ ] Multi-round style transitions, role/link mappings, feedback dtype and final output match independent reference fixtures.
- [ ] Native outer losses/gradients/updates preserve each style's objective, inactive edges and checkpoint continuation.
- [ ] Distillation correctly reports two-model inference; mixture resource accounting includes all resident roles; tool-enabled status never graduates from fixtures alone.
- [ ] Actual style CLI/API workflow executes, and approved full-model task-quality/resource reports bind exact profile identity.
- [ ] Unsupported family/tool combinations fail before allocation or side effects; no uncaged generated-code execution enters a production qualification run.

Proposed check: `python -m unittest discover -s tests_mlx -p test_styles.py -v`, followed by each new style's actual worker run and qualification protocol. Fixture tests prove numerical integration only; they do not substitute for an unavailable real broker or trained checkpoint.

## Risks / unknowns

Scaled/hybrid families can lack embedding or gradient APIs required by latent cooperation. New role counts may not fit the target host. Search results and external judges add nondeterminism, spend and dependency availability; report them separately from backend-only speed. Tool-security design requires a separately accepted environment, not an invented local sandbox guarantee.

## Notes

Local schema 2 bundles now exercise sequential-scaled, mixture, distillation and replay-only deliberation through the owned worker. The native teacher-forced outer jobs export their exact active edge sets, with independent Torch objective fixtures. Gemma, Mistral and Qwen3.5 preserve their natural sliding/recurrent forms on tiny inputs. These runs do not qualify released revisions, hardware envelopes, or a live tool broker.

## Follow-ups

Any family or tool broker that cannot satisfy the contract remains a named external blocker with evidence; never substitute text-only coordination, fake tools or a narrower checkpoint under the same profile name.
