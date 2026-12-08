---
status: in-progress
depends: [mlx-production-contracts, mlx-production-worker]
specs:
  - docs/specs/mlx-production.md
---
# Plan: immutable quantized base artifacts and loader correctness

## Scope

Local float/MLX-affine8/affine4 base-model artifacts with dense RecursiveLinks, strict loader admission and measured resource lineage. Enable QLoRA-compatible bases, not generic CUDA QLoRA/NF4 compatibility. No link or KV quantization in this node.

## Implements

`docs/specs/mlx-production.md` sections 4 and 6.

## Files and ownership

Create `recursive_mlx/quantization.py`, `tests_mlx/test_quantization.py` and `docs/MLX_QUANTIZATION.md`. Modify `recursive_mlx/{bundle,backend,conversion}.py`; integration owner coordinates CLI/profile/estimator changes and training owner owns role-LoRA attachment. Existing link conversion remains a separate operation.

Worker is a completion dependency: pure artifact schema/logical-width work may begin after contracts, but actual conversion, reload/model allocation and CLI acceptance must run inside the admitted owned worker. Do not introduce a parallel in-process lifecycle to finish this node.

## Approach

- [ ] Add schema-v2 quantization/lineage records: declared versus actual module mode/bits/group/packed dtype, exclusions, source/revision/config/tokenizer hashes, converter lock and semantic profile. Keep links in their source FP32/FP16/BF16 dtype; do not describe all dense links as universally FP32.
- [ ] Replace embedding packed-weight shape inference with architectural logical hidden size, cross-check embedding output and link endpoints, and validate tied/untied projection APIs. Model-family allowlists and built-in-only `model_file` rejection remain active.
- [ ] Implement local base conversion with pinned `mlx_lm.convert.convert` or admitted low-level `quantize_model`. Initial allowlist affine bits4/8, group64. Require explicit local source and new staging destination; reject source/output overlap, existing destination and implicit download/upload. Do not invent a conversion CLI `--revision` unsupported by the pinned version; pin/hash local acquisitions separately.
- [ ] Derive actual coverage: upstream can skip non-group-divisible matrices. Record float exceptions and effective storage including scales/biases and nonquantized modules. Logical dimensions, not packed shapes or nominal4-bit labels, determine compatibility.
- [ ] Materialize/reload quantized embeddings and logits, links and a bounded actual latent/decode path before manifest-last publication. Preserve original dtype boundaries, especially FP32 solver feedback.
- [ ] Integrate resource estimates for all three roles, float links, packed weights/metadata and conversion/loading transients. Return insufficient/unknown capacity rather than trusting disk size or removing the preview's rejection check without replacement policy.
- [ ] Provide optional explicit per-role/per-module mixed profiles; tied embedding logits need their own rule, not merely a high-precision `lm_head`. Keep these unqualified until whole-system evaluation.
- [ ] Smoke local conversion->reload->inference and create paired float/8/4 evidence candidates for benchmark/release plans. Update artifact and conversion guide, with no weight publication.

## Validation

- [ ] Compatible synthetic width>=64 fixtures actually contain QuantizedLinear/QuantizedEmbedding with expected bits/group/packed dtype; tiny width8 cannot produce a false-positive quantization test.
- [ ] Logical width and incoming-latent dimensions remain correct with quantized embeddings; tied `as_linear` and untied heads yield finite correctly shaped logits.
- [ ] Source bundle is unchanged; partial/failed conversion never publishes a ready manifest; wrong modes/groups, executable config, missing hashes and source/output overlap fail before execution.
- [ ] Actual module exclusions/effective bits are reported and survive save/reload; float-links policy remains enforced.
- [ ] Mismatched quantization or converter/LoRA lineage invalidates cache/resume/qualification; old float qualification does not promote the new profile.
- [ ] After worker integration, real CLI local conversion->reload->inference executes on a small admitted fixture inside the owned worker with its lease/deadline/resource policy; hardware/full-model quality and capacity remain separately unqualified until release gates pass.

Proposed check: `python -m unittest discover -s tests_mlx -p test_quantization.py -v`. Source-verified upstream conversion example (local approved source only):

```sh
mlx_lm.convert --hf-path /approved/local-base --mlx-path /new/local-base-q4 -q --q-bits 4 --q-group-size 64 --q-mode affine
```

Confirm installed parser spelling during execution; the project wrapper must additionally enforce trust, admission and atomic promotion. No conversion was run in planning.

## Risks / unknowns

Quantized embedding storage invalidates naive width/memory estimates. Quantization can harm latent alignment even when standalone text quality looks acceptable. Affine4 is not NF4; installed newer online documentation cannot widen the pinned mode allowlist. Float and quantized artifacts need compatible licenses and acquisition approvals.

## Notes

`quantize-base` publishes checked affine4/8 candidates with actual module coverage and tokenizer identity. Schema 2 seals the full conversion inventory and logical widths. Local fixture evidence does not establish production quality or capacity.

## Follow-ups

Role attachment/fusion: `mlx-production-qlora`. Quantized KV and sensitivity-guided bit recipes: `mlx-production-advanced-profiles`.
