# mathink: reading handwritten maths with a small vision-language model

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE-MIT)
[![Data: CC BY-NC-SA 4.0](https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-lightgrey)](LICENSE-CC-BY-NC-SA)

Fine-tuning a 3-billion-parameter open vision-language model (Qwen2.5-VL-3B) to transcribe handwritten
mathematical expressions into LaTeX, measured with a reusable evaluation harness and compared against
a frontier model.

## Key results

On 1,000 held-out **test** formulas (`test_1k`), evaluated once with the final model:

| Model | Correct maths (SymPy) ↑ | Fully correct (normalized) ↑ | CER ↓ | Latency (p50) |
|---|---|---|---|---|
| Qwen2.5-VL-3B, untrained | 26.6% | 17.8% | 0.368 | — |
| Gemini 3.8 Flash (zero-shot) | 59.5% | 46.4% | 0.150 | 5.97 s |
| **mathink: Qwen2.5-VL-3B + LoRA** | **74.6%** | **65.9%** | **0.076** | **0.30 s** |

- A 3B open model, LoRA fine-tuned on about 230k handwritten samples on one GPU, beats Gemini 3.8 Flash
  by **+15.0 points** on mathematical correctness (paired 95% CI +11.3 to +18.8) and **+19.5 points**
  on fully correct transcriptions (+16.0 to +23.0), at **about 20× lower latency**.
- Where the two models disagree, mathink is right about three times as often (288 vs 93 formulas
  on normalized match).
- Quality grew steadily with training data and had not saturated; a larger LoRA rank helped most
  when data was limited (see [Fine-tuning](#fine-tuning)).
- The model scored about 10 points lower on the test set than on the development set, while zero-shot
  models scored nearly the same on both (see [Development vs test](#development-vs-test)).

## The task

Input: a handwritten formula as an image. Output: its LaTeX, for example `\frac{dC_{U}}{dC_{W}}`.
Handwriting is ambiguous (`1`/`l`/`|`, `x`/`\times`, superscript vs subscript placement, fractions vs
division), which makes this a demanding test of both visual reading and structured output.

## Data

[MathWriting](https://arxiv.org/abs/2404.10690) (Google, 2024): about 230k human-written and 400k
synthetic handwritten expressions as pen strokes (InkML), each with a LaTeX label and a normalized label.
Licence CC BY-NC-SA 4.0, which also applies to everything derived from it here (rendered images,
fine-tuned weights).

- **Rendering:** strokes are drawn to images with one fixed setting (height 128 px, padding 8 px,
  stroke width 4 px), recorded in `manifests/manifest_meta.json` and shared by training and evaluation.
- **Frozen evaluation sets** with fingerprints: `test_1k` (test split, used once for the final number),
  `dev_300` and `dev_1k` (validation split, for all model selection; `dev_1k` contains `dev_300`).
- **Training data:** the human-written train split only, shuffled once with a fixed seed so that 10k,
  50k and full subsets are nested. A check rejects any test sample.
- The manifests rebuild byte-for-byte on a fresh Linux GPU machine (fingerprints unchanged), confirming
  the sets are reproducible.

## Evaluation

A model-agnostic harness (`mathink/`): any OpenAI-compatible endpoint (vLLM, llama.cpp, Gemini,
OpenAI) plugs in through one adapter, with the same prompt, output cleaning and metrics for every model.

| Metric | What it measures |
|---|---|
| **SymPy equivalence** | Same mathematics as the label, regardless of notation; reported where the label parses (~76–80% of samples) |
| **Normalized match** | Identical to the label after removing spacing, sizing commands and single-character braces |
| Exact match | Identical to the label character for character |
| CER | Corpus character error rate on normalized LaTeX |
| Renders | Output typesets with matplotlib's mathtext (approximate: mathtext supports only part of LaTeX) |

SymPy equivalence is the primary comparison: normalized match and CER partly reward writing the labels'
exact LaTeX style, which favours fine-tuned models over zero-shot ones.

Every run stores raw replies, cleaned predictions and per-sample scores, so runs can be re-scored when
scoring rules change (`scripts/rescore.py`) and compared sample by sample with paired bootstrap
confidence intervals (`scripts/compare_runs.py`).

**What building it taught**
- **Models format answers differently** (`$...$`, `\[...\]`, `\(...\)`, trailing notes). A sanity check
  (a 7B model scoring below its 3B sibling, with only 53% valid LaTeX) exposed a missing extraction rule;
  all models were then re-scored with identical rules.
- **Cut-off replies count as no answer** (CER capped at 1), so one runaway reply can't dominate the mean.
- **Small samples mislead:** 20-sample runs overstated scores by up to 30 points; all reported results
  use 1,000 samples with confidence intervals.
- **Equal scores can hide different errors:** a fine-tuned model and Gemini with statistically tied
  accuracy disagreed on 33% of formulas, pointing to complementary blind spots.
- **Reasoning models are non-deterministic** even at temperature 0, so their numbers carry intervals.

## Zero-shot baselines

On `test_1k` (1,000 test samples):

| Model | Served with | SymPy equiv. ↑ | Normalized ↑ | CER ↓ | Exact ↑ | Renders ↑ |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B-Instruct | vLLM, bf16 | 26.6% | 17.8% | 0.368 | 0.5% | 97.8% |
| Qwen2.5-VL-7B-Instruct | vLLM, bf16 | 34.0% | 24.3% | 0.304 | 0.8% | 97.9% |
| Gemini 3.8 Flash | API | 59.5% | 46.4% | 0.150 | 3.1% | 93.7% |
| *mathink (fine-tuned 3B), for reference* | vLLM, bf16 | *74.6%* | *65.9%* | *0.076* | *65.9%* | *93.5%* |

The untrained models almost always write valid LaTeX; their weakness is reading the handwriting.
Going from 3B to 7B helps modestly; none of the models writes in the labels' compact style unprompted.
After fine-tuning, exact and normalized match are identical: the model has learned the labels' style.

## Fine-tuning

**Method:** LoRA (alpha = 2 × rank) on all attention projections and feed-forward gates
(`q/k/v/o_proj`, `gate/up/down_proj`); one epoch, learning rate 1e-4 with cosine schedule, effective batch 32,
bf16, one A100. Only the answer tokens are trained (a test verifies the masking). The adapter is merged
into the base weights and served with vLLM through the same harness as the baselines. All choices
below were made on `dev_1k`; the test set was used once, for the final model.

**Quality vs training data** (`dev_1k`, rank 16):

| Training samples | SymPy equiv. ↑ | Normalized ↑ | CER ↓ |
|---|---|---|---|
| 0 (untrained) | 30.7% | 18.9% | 0.408 |
| 10k | 59.0% | 52.1% | 0.124 |
| 50k | 68.2% | 62.4% | 0.086 |
| ~230k (full) | 78.7% | 73.6% | 0.056 |

![Quality vs training data](results/data_scaling.png)

- Each ~5× increase in data added about 10 points on both reading metrics, with no sign of saturation
  (paired SymPy gains: 10k→50k +9.2, CI +6.6 to +12.0; 50k→full +10.4, CI +7.6 to +13.2).
- At 10k samples the fine-tuned model is statistically tied with Gemini 3.8 Flash on mathematical
  correctness (paired difference −2.4 points, 95% CI −6.5 to +1.7). With the full set it leads by
  17.3 points (CI +13.7 to +20.8).

**LoRA rank** (`dev_1k`):

| Training samples | Rank | SymPy equiv. ↑ | Normalized ↑ | CER ↓ |
|---|---|---|---|---|
| 50k | 8 | 68.4% | 62.6% | 0.092 |
| 50k | 16 | 68.2% | 62.4% | 0.086 |
| 50k | 64 | 72.6% | 66.7% | 0.074 |
| full | 16 | 78.7% | 73.6% | 0.056 |
| **full** | **64** | **80.5%** | **76.2%** | **0.045** |

- Rank 8 and 16 are indistinguishable (paired SymPy +0.1, CI −1.2 to +1.6); rank 64 is clearly better
  at 50k (+4.3, CI +2.2 to +6.6).
- The rank gain shrinks as data grows: at full data, rank 64 leads rank 16 by +1.8 points SymPy
  (CI +0.1 to +3.7) and +2.6 points normalized match (CI +0.8 to +4.4). A larger adapter matters most
  when data is limited.
- **Final model: full data, rank 64**, better on both metrics. Merged, it has the same size and speed
  as any other rank.
- Training curves: [Weights & Biases project](https://forge.coreweave.com/wandb/mudigal-personal/mathink).
  A full-data run takes about 3 h on one A100.

## Development vs test

| Normalized match | `dev_1k` | `test_1k` | Change |
|---|---|---|---|
| Qwen2.5-VL-3B, untrained | 18.9% | 17.8% | −1.1 |
| Gemini 3.8 Flash | 47.5% | 46.4% | −1.1 |
| mathink (full, rank 64) | 76.2% | 65.9% | **−10.3** |

Models that never saw the training data score almost the same on both sets; only the fine-tuned model
drops. This suggests MathWriting's validation split is closer to its training split than the test split
is (for example through shared formulas or writers), which makes development-set numbers optimistic.
The test-set numbers are the ones reported above.

**Confirmed by measuring overlap:** 55.2% of `dev_1k` formulas also appear (written by someone else) in
the training data, against 7.9% of `test_1k`. On formulas *not* in the training data, the model scores
almost exactly the same on both sets (normalized match 64.3% on dev, 64.7% on test). The gap is
explained by overlap, and the test number reflects generalisation to new formulas.

## Error analysis

**Format vs reading.** On `test_1k`, exact match rose from 0.5% to 65.9%, mostly from learning the labels'
LaTeX style; normalized match rose from 17.8% to 65.9% and SymPy equivalence from 26.6% to 74.6%, which
reflects genuinely better reading. After fine-tuning, exact and normalized match are identical.

**Failure categories** (`dev_1k`, automatic, refined after manual review):

| Category | Untrained 3B | Fine-tuned |
|---|---|---|
| Sub- and superscripts (structure) | 212 | 65 |
| Fractions and roots | 155 | 53 |
| Matrices, large operators | 178 | 32 |
| Much too long or short | 72 | 1 |
| All failures | 811 / 1000 | 238 / 1000 |

Training removed almost all runaway or truncated outputs; structural errors (sub/superscripts, fractions)
remain the largest automatic categories.

**Manual review of 77 failures** of the final model, each judged on the 128 px image the model sees,
with the original pen strokes re-rendered at 512 px where unclear:

| Verdict | Share | Meaning |
|---|---|---|
| Model error | 21% | The image is clear and the label is right |
| Ambiguous | 68% | The image supports the prediction or both readings |
| Label error | 12% | The ink clearly shows something other than the label |

- **Most remaining failures are not clear model mistakes.** Measured accuracy understates the model's
  reading ability; 12% of reviewed failures are errors in the dataset's labels.
- **Upper vs lower case is the largest single theme** (`a`/`A`, `v`/`V`, `ψ`/`Ψ`): about a quarter of
  reviewed failures, and 7 of the 9 label errors. In handwriting, case often depends only on size
  relative to neighbouring characters.
- **31% of reviewed failures became readable at higher resolution**: tilde vs bar, small subscripts,
  a `2` whose top hook disappears at 128 px. The detail is in the pen strokes but lost in rendering.
- **Genuine model errors are mostly structural**: sub/superscript placement, missing or hallucinated
  symbols.
- Look-alike pairs (`ω`/`w`, `γ`/`r`, `1`/`l`) were all judged ambiguous; several cases could only be
  resolved by comparing with other characters by the same writer.
- The review sampled up to 25 failures per category, so shares describe the reviewed set, not exactly
  all failures. Reviews are saved in `results/review.json`.

**Metric limitations found:** notationally different but equivalent answers are penalised (e.g.
`\Sigma_{i}` vs `\sum_{i}`, 1 of 1,000 samples), and the "renders" metric uses matplotlib's mathtext,
which supports only part of LaTeX.

## Reproducing

```bash
uv sync
./scripts/get_data.sh
uv run python scripts/build_manifests.py        # rebuilds identical evaluation sets
uv run python scripts/build_train_manifest.py
uv run pytest

# on a GPU machine:
./scripts/baseline_gpu.sh Qwen/Qwen2.5-VL-3B-Instruct manifests/test_1k.jsonl   # zero-shot baseline
./scripts/sft_run.sh sft-full 1000000 64                                        # train (rank 64), merge, evaluate on dev_1k
```

## Next steps

- Higher-resolution rendering (256 px), motivated by the 31% of reviewed failures that are readable
  at higher resolution; compared against the current model on the same test set.
- Reinforcement learning with a reward verified by SymPy, targeting the structural errors that remain.
- A case-insensitive diagnostic metric, to measure how much accuracy is lost to upper/lower-case confusion.
- An LLM-as-judge calibrated against human labels.
- On-device deployment with MLX: quality vs latency vs memory at different quantization levels.

## Project structure

```
mathink/
  ink.py              # InkML parsing + rasterization
  metrics.py          # scoring + normalization (CER, exact, normalized, SymPy, renders)
  models.py           # model adapters: oracle, fake, OpenAI-compatible
  evaluate.py         # evaluation runner: model × manifest → results
  train_data.py       # SFT dataset + collate (masks prompt, trains on answer only)
manifests/            # frozen sample-ID lists (committed)
data/                 # raw archives + rendered PNGs (git-ignored)
results/              # git-ignored; official runs force-added with all files
scripts/
  get_data.sh         # download MathWriting archives
  setup.sh            # one-time project setup (uv sync + directories)
  build_manifests.py  # render PNGs + freeze train/dev/test splits
  build_train_manifest.py  # build training manifest from human-written samples
  baseline_gpu.sh     # start vLLM, evaluate a model, clean up
  train_sft.py        # LoRA fine-tune Qwen2.5-VL-3B on handwritten math
  merge_lora.py       # merge LoRA adapter back into base model
  sft_run.sh          # train + merge + evaluate in one command
  worst.py            # inspect worst predictions from a run
  rescore.py          # re-score a saved run after metrics/clean_output changes
  compare_runs.py     # paired bootstrap comparison of two runs
  audit_overlap.py    # check label overlap between train and eval sets
  overlap.py          # measure formula overlap between splits
  error_categories.py # automatic failure categorisation
  review_summary.py   # summarise manual review verdicts
  show_ink.py         # render ink at multiple resolutions for review
  plot_scaling.py     # generate data scaling chart
  inspect_inkml.py    # debug tool: view InkML samples
  render_samples.py   # render sample images for inspection
  pod_env.sh          # GPU pod environment setup
tests/                # pytest tests for metrics, models, evaluate, and train_data
checkpoints/          # training outputs (git-ignored)
```

## Licence

- **Code** (source, scripts, config): [MIT](LICENSE-MIT).
- **Data and derived artefacts** (rendered images, model outputs, fine-tuned weights): [CC BY-NC-SA 4.0](LICENSE-CC-BY-NC-SA), following MathWriting.
