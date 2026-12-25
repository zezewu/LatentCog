# Implementation guide

The code documents an experimental route to latent visual reasoning. Use the paper for the study protocol and the CSVs for its reported outcomes. The repository has no per-item predictions, final evaluation harness or per-seed logs.

## Where the implementations differ

| Component | Published study | Included prototype |
|---|---|---|
| Puzzle data | I-RAVEN | Original RAVEN Parquet and XML schema |
| Probe targets | Shape, count, color, size, position | Type, count, color, size, angle. Uses the first answer object for non-count labels. |
| Latent steps | Eight at inference | Up to six curriculum slots by default |
| Probe supervision | Differentiable auxiliary loss weighted by 0.08 | Scalar bonus of 0.3 times the fraction of correct attributes |
| RL | Eight rollouts per prompt, 5% replay | Five rollouts in a reference launcher, no replay pipeline included |

The rollout adapter requires a trained probe, pooled latent state and attribute labels. Without them, it scores answer correctness alone. Standard text rollouts do not supply that state. The launcher is guarded because the custom rollout integration is missing. Enabling a shell flag alone cannot implement the paper's objective.

## Working with the RAVEN prototype

For optional experiments use an isolated environment and locally obtained, trusted files. The dependencies in requirements.txt are starting points, not a locked training environment. Choose compatible PyTorch, CUDA and flash-linear-attention builds for the Qwen wrapper. The launcher also requires separate verl and vLLM installations. No GPU training run is implied by the CPU tests.

1. Inspect the configuration names in [raven_const.py](../code/raven_const.py). The reader expects a directory per configuration and files named like `train-00000-of-00001.parquet`, with matching validation and test shards. Missing files are skipped. Use a fresh output directory because preprocessing overwrites JSONL files.
2. Try a tiny conversion from the repository root with the optional dependencies installed.

```bash
python3 code/preprocess_raven.py --raven_dir data/RAVEN_hf --out_dir data/preview --max_per_split 2
```

3. Inspect the row totals and generated images. [prepare_rl_parquet.py](../code/prepare_rl_parquet.py) converts latent RL JSONL rows to prompts and metadata. Keep ground-truth labels out of model inputs.
4. [sft_config.yaml](../code/sft_config.yaml) specifies local paths for full preprocessing outputs and model weights. [train_sft_coconut.py](../code/train_sft_coconut.py) handles perception and latent stages. Its smoke mode still loads the model.
5. [train_prober.py](../code/train_prober.py) fits independent linear heads to standardized pooled states. Use a newly generated `checkpoints/prober.pt` with [verl_reward.py](../code/verl_reward.py). The public scripts use torch.save and restricted weights-only loading. Legacy pickles are unsupported. Remote model code loading is disabled.

The synthetic tests cover XML extraction, count encoding, answer scoring and weighted probe consistency. They do not validate model gradients, rollout integration, data splits or benchmark accuracy.
