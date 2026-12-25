# LatentCog

**Perception-Grounded Latent Reasoning for Visual Abstract Problems**  
Haoze Wu and Yuzhen Ruan · Equal contribution · IEEE ISPML 2026, pp. 398–401  
[Paper](https://doi.org/10.1109/ISPML71546.2026.11782546) · [Results](results/) · [Implementation notes](docs/implementation.md) · [BibTeX](citation.bib)

Can a vision–language model shorten its reasoning while retaining the visual details needed to solve a matrix puzzle? We studied this question by comparing answer accuracy, the attributes recoverable from hidden states, and inference latency.

> **Release scope** — This companion contains selected RAVEN prototype code and aggregate results from the published I-RAVEN study. The final training pipeline and checkpoints are unavailable here. See the [differences](docs/implementation.md) before using the code.

## How the paper approaches the problem

1. **Ground perception.** Train Qwen3.5-9B to describe the visual attributes of puzzle panels.
2. **Compress reasoning.** Gradually replace written reasoning steps with continuous hidden states.
3. **Check what survives.** During reinforcement learning, a frozen probe supplies an auxiliary loss for recovering visual attributes. At inference, the model takes eight latent steps and decodes an answer without the probe.

## What changed on I-RAVEN?

| Method | Answer accuracy | Probe accuracy | Generated positions | Latency |
|:--|--:|--:|--:|--:|
| Direct answer | 46.2% | 38.5% | 7 | 238 ms |
| Text CoT + RL | 69.5% | 70.1% | 58 | 472 ms |
| Latent RL without probe | 66.8% | 64.2% | 12 | 329 ms |
| **LatentCog** | **70.8%** | **82.7%** | **12** | **338 ms** |

The comparison at **12 generated positions** isolates a useful trade-off. LatentCog scored 4.0 percentage points higher than latent RL without the probe and took 9 ms longer. Against text CoT + RL, it generated 79.3% fewer positions but reduced latency by only 28.4%. Each latent step still requires a sequential forward pass.

Answer accuracy averages seven configurations. The study reports means over seeds 13, 29 and 47. Timing used one A100 80 GB, batch size one, 50 warm-up items and 1,000 timed items. These differences are descriptive. The aggregates cannot establish statistical significance.

## Check the numbers locally

Run from the repository root with Python 3.10 or later. Both commands work offline without model weights.

```bash
python3 scripts/check_results.py
python3 -m unittest discover -s tests -v
```

The first command checks shared values across the three CSVs and calculates differences from the paper's rounded results. The second tests synthetic panel annotations and, when PyTorch is installed, answer parsing and probe scoring.

| File | Source and units |
|---|---|
| [iraven.csv](results/iraven.csv) | Table 1, selected aggregate columns. Accuracy in percent, latency in milliseconds. |
| [transfer.csv](results/transfer.csv) | Table 2, zero-shot transfer and retention scores in percent. |
| [ablation.csv](results/ablation.csv) | Table 3, component ablations. Scores in percent, latency in milliseconds. |

## Explore the prototype

Start with the [continuous-state wrapper](code/coconut_qwen.py), the [curriculum trainer](code/train_sft_coconut.py) and the [linear probe](code/latent_rewards.py). The [implementation guide](docs/implementation.md) maps the remaining files to their roles and explains which steps require additional work.

## Attribution

Please cite the [published paper](https://doi.org/10.1109/ISPML71546.2026.11782546) using [BibTeX](citation.bib) or [CITATION.cff](CITATION.cff). The prototype builds on [Coconut](https://github.com/facebookresearch/coconut), [RAVEN](https://github.com/WellyZhang/RAVEN), Qwen, Hugging Face Transformers and [verl](https://github.com/verl-project/verl). The attribute mappings in raven_const.py follow the RAVEN conventions.

Datasets, model weights, external frameworks and the publisher PDF are excluded. Their respective terms apply. No software license is granted in this release.
