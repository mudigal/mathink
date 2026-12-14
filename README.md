# mathink — reading handwritten maths with a small vision-language model

Post-training a 3B-parameter vision-language model (Qwen2.5-VL-3B) to transcribe handwritten
mathematical expressions into LaTeX, with a reusable evaluation harness and an on-device deployment.

**Status:** Week 1 (baselines and evaluation harness) complete. Week 2 (supervised fine-tuning) in progress.

## Results so far

Zero-shot baselines on `test_1k` (1,000 samples from the MathWriting test split, fixed seed 42):

| Model | How it was run | CER ↓ | Normalized match ↑ | SymPy equivalence ↑ (parse rate) | Exact match ↑ | Renders ↑ |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B-Instruct | vLLM, bf16 | 0.368 | 17.8% (16–20%) | 26.6% (24–30%) (80%) | 0.5% | 97.8% |
| Qwen2.5-VL-7B-Instruct | vLLM, bf16 | 0.304 | 24.3% (22–27%) | 34.0% (31–37%) (80%) | 0.8% | 97.9% |
| Gemini 3.8 Flash (ceiling) | API, max_tokens 4096 | 0.150 | 46.4% (43–50%) | 59.5% (56–63%) (80%) | 3.1% | 93.7% |

Runs: [`Qwen2.5-VL-3B`](results/Qwen__Qwen2.5-VL-3B-Instruct/2026-12-11_184616/),
[`Qwen2.5-VL-7B`](results/Qwen__Qwen2.5-VL-7B-Instruct/2026-12-11_185104/),
[`Gemini 3.8 Flash`](results/gemini-3.8-flash/2026-12-11_151419/).

Local reference: Qwen2.5-VL-3B, 4-bit (llama.cpp on an M3 Pro), `dev_300`: CER 0.431, normalized match 19.0%,
SymPy 32.2%, p50 latency 0.81 s per request.

**Takeaways**
- The untrained 3B model almost always writes valid LaTeX (98% renders); its weakness is reading the handwriting.
- Going from 3B to 7B helps modestly (normalized match 17.8% → 24.3%). The frontier ceiling is far higher (46.4%).
- Exact match is near zero for every model: none writes in the labels' compact style unprompted, which is why
  normalized match and SymPy equivalence are the main metrics.

## Data

[MathWriting](https://arxiv.org/abs/2404.10690) (Google, 2024): about 230k human-written and 400k synthetic
handwritten expressions as online ink (InkML), with LaTeX labels. Licence: CC BY-NC-SA 4.0, so anything derived
from it in this repo (rendered images, fine-tuned weights) is under the same licence.

- Ink is rendered to images with one fixed setting (height 128 px, padding 8, stroke width 4), recorded in
  `manifests/manifest_meta.json`.
- Evaluation sets are frozen as manifests with fingerprints in `manifest_meta.json`:
  `test_1k` (comparison set), `test_full` (final headline, run once), `dev_300` and `dev_1k` (model selection;
  `dev_1k` is a superset of `dev_300`). Training uses only the human-written train split; a check rejects any
  test sample.
- The manifests rebuild byte-for-byte on a fresh Linux GPU machine, confirming the sets are reproducible.

## Evaluation harness

`mathink/` contains a model-agnostic harness: any OpenAI-compatible endpoint (vLLM, llama.cpp, Gemini, OpenAI)
plugs in through one adapter.

| Metric | Definition |
|---|---|
| CER | Corpus character error rate on normalized LaTeX (total edits / total label characters) |
| CER (raw) | The same, without normalization |
| Exact match | Prediction identical to the normalized label |
| Normalized match | Identical after removing spacing, sizing commands and single-character braces |
| SymPy equivalence | Same mathematics according to SymPy; reported only where the label parses (parse rate shown) |
| Renders | Prediction typesets with matplotlib (approximate validity check) |

Every run saves raw replies, cleaned predictions and per-sample scores (`predictions.jsonl`), so runs can be
re-scored with `scripts/rescore.py` when scoring rules change, without calling the models again.

**Lessons from building it**
- Output formats differ by model (`$...$`, `\[...\]`, `\(...\)`, trailing notes). A sanity check (7B scoring
  below 3B, renders at 53%) exposed a missing extraction rule; after fixing it, all models were re-scored with
  identical rules.
- Replies cut off at the token limit count as no answer (CER capped at 1), so one runaway reply can't dominate the mean.
- Small samples mislead: 20-sample runs overstated scores by up to 30 points. All reported numbers use 1,000
  samples with bootstrap confidence intervals.
- Reasoning models (Gemini) vary between runs even at temperature 0, so their numbers are reported with intervals.
- Latency was measured with 16 concurrent requests; on-device latency (Week 5) is measured one request at a time.

## Fine-tuning

LoRA fine-tune Qwen2.5-VL-3B on the human-written training set. One script handles training, merging, and evaluation:

```bash
# train on 10k samples, merge adapter, evaluate on dev_1k
./scripts/sft_run.sh sft-10k 10000

# or step by step
uv run python scripts/train_sft.py --n-train 10000 --lora-r 16 --out checkpoints/sft-10k
uv run python scripts/merge_lora.py checkpoints/sft-10k
./scripts/baseline_gpu.sh checkpoints/sft-10k/merged manifests/dev_1k.jsonl
```

Key flags: `--lora-r` (rank, default 16), `--lr` (default 1e-4), `--epochs` (default 1), `--batch` (default 8), `--grad-accum` (default 4, effective batch 32), `--max-steps` (for smoke tests).

## Reproducing

```bash
uv sync
./scripts/get_data.sh
uv run python scripts/build_manifests.py      # rebuilds identical manifests
uv run pytest
# zero-shot baseline on a GPU machine (vLLM):
./scripts/baseline_gpu.sh Qwen/Qwen2.5-VL-3B-Instruct manifests/test_1k.jsonl
```

## Roadmap

| Week | Focus | Status |
|---|---|---|
| 1 | Data pipeline, evaluation harness, zero-shot baselines | Done |
| 2 | Supervised fine-tuning with LoRA: data-size and rank comparisons | In progress |
| 3 | Reinforcement learning with a SymPy-verified reward | Planned |
| 4 | Error taxonomy, slice analysis, LLM-as-judge calibration; harness as a package | Planned |
| 5 | On-device deployment with MLX: quality vs latency vs memory | Planned |
| 6 | Technical write-up, model card, demo | Planned |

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
  build_manifests.py  # render PNGs + freeze train/dev/test splits
  build_train_manifest.py  # build training manifest from human-written samples
  worst.py            # inspect worst predictions from a run
  rescore.py          # re-score a saved run after metrics/clean_output changes
  baseline_gpu.sh     # start vLLM, evaluate a model, clean up
  train_sft.py        # LoRA fine-tune Qwen2.5-VL-3B on handwritten math
  merge_lora.py       # merge LoRA adapter back into base model
  sft_run.sh          # train + merge + evaluate in one command
tests/                # pytest tests for metrics, models, evaluate, and train_data
checkpoints/          # training outputs (git-ignored)
```

## Licence

Code: MIT. Data and derived artefacts (rendered images, fine-tuned weights): CC BY-NC-SA 4.0, following MathWriting.
