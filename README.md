# mathink

Benchmark for vision-language models on handwritten math recognition, built on the [MathWriting](https://arxiv.org/abs/2404.10690) dataset.

**Goal:** one command evaluates any VLM on a fixed test set and produces a results table.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                        # install dependencies from uv.lock
bash scripts/get_data.sh       # download MathWriting dataset (~2.9 GB)
uv run python scripts/build_manifests.py   # render PNGs + freeze splits
```

## Setting baselines

Three stages: sanity checks, a local baseline on your laptop, then full-precision models on a rented GPU.

### Step 1: Sanity checks

Verify the pipeline works end-to-end. No GPU or API key needed.

```bash
uv run python -m mathink.evaluate --model oracle --manifest manifests/dev_300.jsonl
uv run python -m mathink.evaluate --model fake   --manifest manifests/dev_300.jsonl
```

### Step 2: Local baseline (llama.cpp)

Run a quantized model on CPU to get a real baseline before renting a GPU.

```bash
# install llama.cpp (macOS)
brew install llama.cpp

# start the server with a 4-bit Qwen2.5-VL-3B model
llama-server -hf ggml-org/Qwen2.5-VL-3B-Instruct-GGUF --port 8080

# run evaluation against dev_300
uv run python -m mathink.evaluate --model openai-compat \
    --model-id qwen2.5-vl-3b --base-url http://localhost:8080/v1 \
    --manifest manifests/dev_300.jsonl

# inspect the worst predictions
uv run python scripts/worst.py qwen2.5-vl-3b 10
```

### Step 3: GPU baselines

Full-precision models on a rented GPU via vLLM, or frontier API models. Run against `test_1k.jsonl` for the headline numbers.

The `baseline_gpu.sh` script handles everything — starts vLLM, waits for the model to load, runs eval, and cleans up:

```bash
# one command: start vLLM + evaluate Qwen2.5-VL-3B on test_1k
./scripts/baseline_gpu.sh Qwen/Qwen2.5-VL-3B-Instruct

# or specify a different manifest
./scripts/baseline_gpu.sh Qwen/Qwen2.5-VL-3B-Instruct manifests/dev_300.jsonl

# frontier API model (no vLLM needed)
uv run python -m mathink.evaluate --model openai-compat --model-id gpt-4o \
    --manifest manifests/test_1k.jsonl
```

Key flags: `--limit N` for quick tests, `--temperature`, `--max-tokens` (default 1024), `--base-url` for local servers, `--workers N` for parallel API requests.

Results (predictions, summary JSON, markdown table) are saved to `results/<model>/<timestamp>/`.

### Metrics

| Metric | Meaning |
|---|---|
| CER ↓ | Corpus-level character error rate on normalized LaTeX (total edits / total ref chars — weights longer expressions more) |
| CER (raw) ↓ | Per-sample average character error rate on raw LaTeX, before normalization |
| Exact ↑ | Prediction matches reference exactly |
| Normalized ↑ | Match after stripping spacing and style commands |
| SymPy equiv. ↑ | Mathematically equivalent (with parse rate: share of samples where SymPy could parse the reference) |
| Renders ↑ | Valid LaTeX (tested via matplotlib's mathtext — covers a subset of LaTeX) |

The summary JSON also includes `cer_median` (median per-sample CER) for robustness against outliers.

### Baseline results

**dev_300 (local, steps 1–2):**

| Model | n | CER ↓ | CER (raw) ↓ | Exact ↑ | Normalized ↑ | SymPy equiv. ↑ (parse rate) | Renders ↑ | Run |
|-------|--:|------:|------------:|--------:|--------------:|----------------------------:|----------:|-----|
| oracle                           | 300 | 0.000 |       0.000 | 100.0% |              100.0% |                        100.0% (77%) |     87.3% | [results](results/oracle/2026-12-10_1412/) |
| fake                             | 300 | 0.065 |       0.065 |   0.0% |                0.0% |               23.5% (18–29%) (77%) |     36.7% | [results](results/fake/2026-12-10_1414/) |
| Qwen2.5-VL-3B, 4-bit, llama.cpp | 300 | 0.431 |       1.054 |   0.7% |   19.0% (15–24%) |               32.2% (26–38%) (77%) |     93.7% | [results](results/qwen2.5-vl-3b/2026-12-11_145817/) |

*Oracle returns the ground truth; fake drops the last character. The Qwen row is a 4-bit quantized model via llama.cpp on CPU — an on-device reference point.*

**test_1k (GPU, step 3):**

Three baselines with different roles:

- **Gemini 3.8 Flash (API)** — ceiling: best available accuracy, sets the target to close the gap against.
- **Qwen2.5-VL-3B on vLLM** — starting line: the open model we'll improve in later sessions.
- **Qwen2.5-VL-3B, 4-bit, llama.cpp** — on-device reference: already done in step 2 on dev_300.

| Model | n | CER ↓ | CER (raw) ↓ | Exact ↑ | Normalized ↑ | SymPy equiv. ↑ (parse rate) | Renders ↑ | Run |
|-------|--:|------:|------------:|--------:|--------------:|----------------------------:|----------:|-----|
| Gemini 3.8 Flash (API, ceiling)        | 1000 | 0.150 |       0.365 |   3.1% |   46.4% (43–50%) |               59.5% (56–63%) (80%) |     93.7% | [results](results/gemini-3.8-flash/2026-12-11_151419/) |
| Qwen2.5-VL-7B, vLLM                   | 1000 | 0.304 |       0.822 |   0.8% |   24.3% (22–27%) |               34.0% (31–37%) (80%) |     97.9% | [results](results/Qwen__Qwen2.5-VL-7B-Instruct/2026-12-11_185104/) |
| Qwen2.5-VL-3B, vLLM (starting line)   | 1000 | 0.368 |       1.157 |   0.5% |   17.8% (16–20%) |               26.6% (24–30%) (80%) |     97.8% | [results](results/Qwen__Qwen2.5-VL-3B-Instruct/2026-12-11_184616/) |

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

## Dataset

MathWriting ([paper](https://arxiv.org/abs/2404.10690), [data](https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz), [excerpt](https://storage.googleapis.com/mathwriting_data/mathwriting-2024-excerpt.tgz)) contains 230k human-written and ~400k synthetic handwritten math samples as online ink (stroke coordinates in InkML), not images. We rasterize them to PNGs before feeding them to a VLM.

Each sample has a raw LaTeX label and a **normalized label** — the normalized form is used for all scoring.

### Frozen splits

Four evaluation manifests (seed 42, committed in `manifests/`). Image paths in the manifests are relative to the repo root — run `build_manifests.py` to render the PNGs before evaluating.

| Manifest | Source split | Samples | Purpose |
|---|---|---|---|
| `test_1k.jsonl` | test | 1,000 | Primary comparison set across all experiments |
| `dev_300.jsonl` | valid | 300 | Quick prompt/parameter tuning |
| `dev_1k.jsonl` | valid | 1,000 | Larger tuning set (superset of dev_300) |
| `test_full.jsonl` | test | all | Final headline number at project end |

## Tests

```bash
uv run pytest tests/ -v
```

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

## License

Dual-license structure:

- **Code** (source, scripts, config): [MIT](https://opensource.org/licenses/MIT) or [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), at your option.
- **Data and derived artifacts** (datasets, rendered images, model outputs, trained weights): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Anything derived from MathWriting must carry the same license.
