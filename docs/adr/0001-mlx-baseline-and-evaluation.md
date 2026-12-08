# Baseline and Evaluation run on MLX on the Inference Host, not on the PyTorch reference

The guided workflow scores both the Baseline (Reference Checkpoint) and the Evaluation (trained system) with the MLX Backend on an Apple Silicon Inference Host (an M4 Pro with 64 GB). The rented CUDA GPU Host is used only for the Inner and Outer Loop. We chose this because local inference costs nothing per run, and because scoring both systems on the same Backend with the same settings (greedy decoding, 3 Recursion Rounds, latent length 32, seed 42) keeps the comparison valid. The cost is that the scores are not directly comparable to the paper's PyTorch numbers, which used sampling at temperature 0.6.

## Consequences

- MLX accuracy on full-size checkpoints was not established when this decision was made (see `docs/MLX_VERIFICATION.md`). Before the guide allows an MLX Baseline, a one-time developer check must exist in the repo: greedy MLX and greedy PyTorch answers compared on the first 20 math500 problems for the Sequential-Light Reference Checkpoint.
- Trained Inner and Outer Links must be converted to MLX (`recursive_mlx convert-link`), which needs PyTorch and MLX in one environment on Apple Silicon. The math500 scorer must be importable without PyTorch.
- Only Sequential-Light can follow this path until the MLX Backend supports other Collaboration Styles.
