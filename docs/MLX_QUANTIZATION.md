# Affine weight conversion (experimental)

Use the isolated native environment. `quantize-base` accepts a pre-acquired local built-in model and a **new** directory; it does not access the Hub or publish weights.

```sh
recursive-mas-mlx quantize-base --source /approved/base-model --output /private/base-q4 \
  --bits 4 --memory-budget-bytes "$MLX_BUDGET" --host-reserve-bytes "$HOST_RESERVE"
```

`--bits` accepts 4 or 8. Both candidates use MLX affine group 64, not CUDA NF4. The converter materializes and reloads the result, checks tokenizer behavior and logical embedding and logits widths, and publishes `conversion.json` only after successful checks. Its module inventory distinguishes packed weights, scale and bias metadata, and float exceptions. For tied heads, the embedding also supplies the output projection. RecursiveLinks remain dense in the source floating dtype. Weight quantization does not imply quantized attention KV.

Repeat `--keep-float MODULE` for an exact eligible module path. For a tied output projection, preserve `model.embed_tokens`, not `lm_head`. The conversion record lists the mutually exclusive requested and structural float exceptions. Choose sensitive modules on separate calibration data, then measure the fixed recipe on held-out inputs.

Place the intact converted model directory (including `conversion.json`) in a newly sealed schema 2 bundle. Conversion lineage is not link training evidence or authorization to redistribute weights. Float, affine8, and affine4 need separate numerical, quality, and host-budget qualification. Tiny conversion/reload does not establish useful answer quality or an end-to-end memory or speed improvement.

`recursive-mas-mlx fuse-role --base /approved/base --adapter /approved/adapter --output /private/fused --memory-budget-bytes "$MLX_BUDGET"` verifies the original effective base and unfused adapter before exporting a new float model. Optional `--bits 4` or `--bits 8` requantizes **after** merging. `fusion.json` binds the exact original inventory and adapter. Seal fused roles as `training_seed`, then retrain and bind their downstream links; existing unfused link training is not fusion evidence.
