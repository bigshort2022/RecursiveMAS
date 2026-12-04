---
status: planned
depends: [mlx-production-worker, mlx-production-benchmarks, mlx-production-kv-cache, mlx-production-quantization, mlx-production-qlora, mlx-production-link-training]
specs:
  - docs/specs/mlx-production.md
---
# Plan: end-to-end integration and production profile graduation

## Scope

Integrate and qualify approved full-size sequential-light inference profiles and the complete role-QLoRA -> inner-link -> outer-link -> inference workflow. Publish installable code/docs and immutable evidence without model uploads or deployment. Release is denied if required gates remain failed/inconclusive; no synthetic substitute for full artifacts.

## Implements

`docs/specs/mlx-production.md` sections 1 and 4–10, first production profile.

## Files and ownership

Integrate `recursive_mlx/{backend,bundle,runner,controller,cli}.py`, shared profile/evaluation contracts and `training/{data,checkpoint,role,inner,outer}.py`. Add `tests_mlx/test_training_pipeline.py`, trusted-runner workflows in `.github/workflows/{contracts,mlx-qualification}.yml`, immutable schema examples under `qualification/`, `docs/MLX_PRODUCTION.md` and release notes. Numerical reports containing private payloads stay outside Git; commit only approved redacted evidence references.

## Approach

- [ ] Review the proposed design, thresholds, target hosts, artifact permissions and exact local bundle/data revisions. Freeze numerical tolerances/protocols before scored trials. Record asset/hardware/budget blockers explicitly; do not fetch multi-GB assets by default.
- [ ] Integrate full-state checkpoint/loading with native inner/outer worker operations. Run actual role tuning, freeze resulting base+adapter, train inner links, train outer links and construct a new lineage-complete inference bundle. Existing links can be retained only with explicit requalification against effective models.
- [ ] Qualify float uncached native versus matched reference on approved model revisions; then cached-only and float cache combinations; then affine8/4 with dense links; then tuned roles and separately fused/requantized variants. Profile status is independent: a failed quant profile cannot borrow float qualification.
- [ ] Run strict held-out paired quality and numerical gates, cold/warm end-to-end timing, load/transient memory, actual cancellation/storage/admission recovery and >=30-minute sustained workload under approved host reserve. Include single-solver controls and account for every error/timeout. Do not pool deterministic timing repeats into quality N.
- [ ] Require targeted benefit from role fine-tuning plus general-task non-inferiority and whole-MAS quality. Compare adapter disabled/enabled per role; lower validation perplexity alone does not promote an adapter. Qualify quantized-base input gradients/checkpoint continuation separately from inference.
- [ ] Store schema-valid protocol/results/evaluation/qualification artifacts, numerical tolerances, contingency tables and confidence bounds. Bind qualification keys to model/LoRA/links/prompt/cache/evaluator/source/lock/hardware/task semantics and a validated limits envelope, excluding individual sample/replicate IDs. Bind campaign runs/receipts separately. New in-envelope requests may use matching successful evidence; changed evaluator requires rescoring/requalification but not regeneration. An unapproved profile stays explicitly experimental.
- [ ] Add CPU/offline contracts CI, trusted Apple Silicon tiny semantic/recovery tier, and manually authorized full approved-artifact tier. Untrusted PR code must not run with privileged self-hosted credentials/model access. Reference and native jobs use separate environments.
- [ ] Build/install release artifacts in clean environments outside the checkout; exercise console/API commands, help/doctor, offline inference, QLoRA and both trainers from documented examples. No Torch dependency in native inference. Dependencies have reproducible platform-qualified locks/artifact hashes.
- [ ] Drill rollback to the prior immutable application environment plus bundle/profile using its own results directory. Never downgrade an environment in place or force incompatible resume. Review licenses, private paths, secrets and evidence redaction.
- [ ] Obtain independent numerical/operational review, update README and guides with exact supported profiles/hardware/bounds, include observed limitations and measured results only, and mark plan validation only from exercised evidence. Do not label the whole model family or all collaboration styles production-ready.

## Validation

- [ ] Approved full-sized bundles satisfy predeclared numerical/prompt/role semantics; strict quality non-inferiority is established per advertised task/profile rather than inferred from canaries.
- [ ] Cache/weight-quantization/QLoRA effects are independently attributable; speed claims meet the spec's median/confidence/p95 targets or are omitted. Capacity-only profiles disclose latency tradeoffs.
- [ ] Actual full training pipeline exports compatible role and link artifacts, restarts deterministically from update-boundary checkpoints, and generates/scored answers in native inference without hidden fallback.
- [ ] Host reserve/memory/pressure/deadline/teardown and storage recovery gates pass; inference/training contend for one host lease. All observed failures are in reports.
- [ ] CPU and trusted Metal tiers pass, full-model evidence is reproducible, clean install works offline and rollback reproduces the prior release's supported behavior.
- [ ] Capability status and required opt-ins match qualification records; docs never imply all styles, model quality, hard memory isolation, speedup, or deployed service support beyond exercised profiles.

Proposed campaign: `recursive-mas-mlx benchmark --protocol /approved/protocol.json --output /private/qualification-run`; `recursive-mas-mlx qualify --reports /private/qualification-run --policy /approved/policy.json`; `recursive-mas-mlx doctor --profile /approved/profile.json`. All are planned command surfaces and must be implemented/documented before use. Focused integration check: `python -m unittest discover -s tests_mlx -p test_training_pipeline.py -v`, plus actual CLI/API workflow and full qualified suites once after coherent integration.

## Risks / unknowns

Approved checkpoints or full cross-round training may not fit the intended Mac. That is a blocked capability/hardware result, not a reason to weaken the objective or replace the advertised model. Tight NI bounds may require larger representative disjoint sets. Changed runtime/family/dtype invalidates evidence. Code publication is not weight redistribution authorization.

## Notes

No production metrics, release, model acquisition or training completion is claimed by this proposed plan.

## Follow-ups

Advanced profiles and additional collaboration coverage are assigned to their own plans; they cannot inherit this first-profile qualification.
