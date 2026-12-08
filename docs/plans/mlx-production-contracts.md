---
status: in-progress
depends: []
specs:
  - docs/specs/mlx-production.md
---
# Plan: semantic contracts and reference-preserving refactor

## Scope

One canonical owner for task/style metadata, prompt construction/render profiles, artifact identities and structured execution results. Installable packages with isolated dependency profiles. Preserve reference mathematical operations, accepted CLI arguments and explicit legacy metric behavior. No cache optimization or training objective changes in this node.

## Implements

`docs/specs/mlx-production.md` sections 2–4 and the shared-policy parts of sections 9–10.

## Files and ownership

Create `pyproject.toml`, `recursive_mas/{__init__,contracts,catalog,prompts,artifacts,evaluation}.py` and `tests_mlx/test_semantics.py`. Modify `inference/run.py`, `inference/system_loader.py`, `inference/load_from_repo.py`, `inference/inference_utils/inference_mas{,_mixture,_distill,_deliberation}.py`, `train/data.py`, `train/outer/{common,sequential,mixture,distillation,deliberation}.py`, `recursive_mlx/{bundle,runner,engine,cli}.py`, dependency files and existing user guides. Move prompt implementations and reflector notes from `inference/prompts.py`, `train/mas_prompt.py`, and their transitive helper to the canonical owner; delete obsolete modules once all callers migrate. Keep Torch model/link numerical classes backend-owned.

## Approach

- [ ] Capture a throwaway baseline corpus spanning four topologies, math/code/choice modes, solver question ordering, chat-template policies, feedback rounds, slot token boundaries, artifact resolution and legacy metrics. Pin source/runtime identities. Do not change the hardcoded feedback wording during extraction.
- [ ] Define immutable `RunRequest`, `ResolvedProfile`, `VerifiedArtifact`, event/outcome and evaluation-reference records with separate generation-profile, generation-run/resume, evaluation and qualification identity projections. Exclude sample/replicate IDs from reusable qualification keys and exclude evaluators/gold from numerical generation identity. Validate unsupported combinations before framework import. Explicitly map runtime `critic` to training `refiner`.
- [ ] Extract the static catalog and prompt builders; keep distinct named render policies where reference/native/training behavior differs. Migrate every import consumer in one cutover, including direct script launch modes and MLX prompt-source fingerprinting. Hash transitive generation-relevant sources, not a directory glob that also couples scoring changes to generation resume.
- [ ] Unify reference path resolution with explicit overrides/acquisition policy so CLI and loader resolve the same roles/links. Native admission retains strict offline containment/hash/trust rules rather than inheriting permissive legacy acquisition behavior.
- [ ] In each existing reference family module expose `execute(config, resolved_paths, ...) -> structured result`. Pass generation settings explicitly instead of `_GEN_*` globals. Make `main()` parse/render only; replace `run.py` CLI-string composition, `sys.argv` mutation, buffered stdout capture and regex metric extraction with direct calls. Delete dead plumbing after the last family migrates.
- [ ] Extract pure legacy scoring as a named version without changing its permissive behavior. Leave tensor formatting with Torch. Associate gold/evaluation manifests by sample ID outside generation inputs. Strict scoring is owned by the benchmark plan.
- [ ] Define bundle schema v2 and explicit v1-to-v2 copy migration: immutable identity, logical widths, base/LoRA/link lineage, prompt/evaluator/cache/quantization policy and complete artifact inventory. Production loading rejects `model_file`/custom executable architecture overrides before mlx-lm; never infer code authorization from hashes.
- [ ] Package a lightweight shared core and native console entrypoint. Keep separate compatible locks/extras for native inference, native training (`mlx-lm[train]`) and Torch reference/conversion. Preserve documented reference script commands. Help/inspect remain dependency-light.
- [ ] Compare the baseline corpus and run an actual packaged smoke outside the checkout. Update README, inference/training guides and MLX guide with exact public commands and schema cutover; remove the throwaway extraction corpus/script.

## Validation

- [ ] Direct reference APIs and CLIs resolve identical roles/overrides and preserve generation settings, numerical ordering and legacy metric presentation across all four families.
- [ ] Throwaway extraction comparison finds no unexplained token/slot/render-policy changes; permanent tests cover latent-slot preservation, unsupported template forms, task-policy precedence and semantic identity invalidation, not wording copies.
- [ ] No obsolete prompt modules, imports, `sys.argv` execution bridge or metric-regex protocol remains after cutover.
- [ ] Native/shared imports, help and inspect work in a Torch-free installed environment outside the source tree without network or Metal initialization.
- [ ] Wrong role endpoints, conflicting lineage, corrupt hashes, executable `model_file` configs and schema ambiguity fail before model loading. Validate malicious model-file metadata without executing it.
- [ ] New runs cannot resume into incompatible v1 receipts; historical receipts remain available to the explicit reader/migrator without mutation.
- [ ] Corrected evaluators can rescore old generation and resume interrupted generation without invalidating receipts/caches; dependent qualification is recomputed. New sample/replicate IDs reuse in-envelope qualification, while changed semantics/hardware or out-of-envelope limits require new evidence.
- [ ] Actual `python -m recursive_mlx smoke` and installed console smoke execute; independent Torch numerical fixtures retain existing preapproved tolerances.

Proposed focused check: `python -m unittest discover -s tests_mlx -p test_semantics.py -v`. Baseline regression: existing `test_contracts.py`, `test_runner.py` and native/reference suite in their proper environments. Expected: semantic behaviors above pass, no acquisitions; not a production-quality claim.

## Risks / unknowns

Largest risk is changing tokenization or defaults while removing duplication. Release adapters support a narrower type allowlist than training; do not widen it during extraction. Packaging must not merge incompatible reference/native dependency sets. Source identity changes intentionally invalidate resume and need a documented clean cutover.

## Notes

Shared prompt builders, artifact admission, schema 2, separate identities, structured reference execution and package installation are implemented as candidate surfaces. Historical schema 1 bundles require explicit migration before new execution. Qualification remains independent of artifact validation.

## Follow-ups

Optimization, training and full-size qualification remain in the companion plans.
