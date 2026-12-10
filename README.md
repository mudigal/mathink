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

## Evaluation

Run any model against a manifest:

```bash
# sanity checks (no GPU, no API key needed)
uv run python -m mathink.evaluate --model oracle --manifest manifests/dev_300.jsonl
uv run python -m mathink.evaluate --model fake   --manifest manifests/dev_300.jsonl

# real model via OpenAI-compatible API (vLLM, OpenAI, etc.)
uv run python -m mathink.evaluate --model openai-compat --model-id gpt-4o \
    --manifest manifests/test_1k.jsonl
```

Results (predictions, summary JSON, markdown table) are saved to `results/<model>/<timestamp>/`.

### Metrics

| Metric | Meaning |
|---|---|
| CER ↓ | Character error rate on normalized LaTeX (primary metric) |
| CER (raw) ↓ | Character error rate on raw LaTeX, before normalization |
| Exact ↑ | Prediction matches reference exactly |
| Normalized ↑ | Match after stripping spacing and style commands |
| SymPy equiv. ↑ | Mathematically equivalent (with parse rate: share of samples where SymPy could parse the reference) |
| Renders ↑ | Valid LaTeX (tested via matplotlib's mathtext — covers a subset of LaTeX) |

### Baseline results (dev_300)

| Model  |   n | CER ↓ | CER (raw) ↓ | Exact ↑ | Normalized ↑ | SymPy equiv. ↑ (parse rate) | Renders ↑ |
|--------|----:|------:|------------:|--------:|--------------:|----------------------------:|----------:|
| oracle | 300 | 0.000 |       0.000 | 100.0%  |        100.0% |                 100.0% (77%) |     87.3% |
| fake   | 300 | 0.065 |       0.065 |   0.0%  |          0.0% |                  23.5% (77%) |     36.7% |

*Oracle returns the ground truth; fake drops the last character. Real-model results coming in session 4.*

## Dataset

MathWriting ([paper](https://arxiv.org/abs/2404.10690), [data](https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz), [excerpt](https://storage.googleapis.com/mathwriting_data/mathwriting-2024-excerpt.tgz)) contains 230k human-written and ~400k synthetic handwritten math samples as online ink (stroke coordinates in InkML), not images. We rasterize them to PNGs before feeding them to a VLM.

Each sample has a raw LaTeX label and a **normalized label** — the normalized form is used for all scoring.

### Frozen splits

Three evaluation manifests (seed 42, committed in `manifests/`). Image paths in the manifests are relative to the repo root — run `build_manifests.py` to render the PNGs before evaluating.

| Manifest | Source split | Samples | Purpose |
|---|---|---|---|
| `test_1k.jsonl` | test | 1,000 | Primary comparison set across all experiments |
| `dev_300.jsonl` | valid | 300 | Prompt/parameter tuning only |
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
manifests/            # frozen sample-ID lists (committed)
data/                 # raw archives + rendered PNGs (git-ignored)
results/              # summaries + tables committed; predictions git-ignored
scripts/              # data download, manifest building, utilities
tests/                # pytest tests for metrics and models
```

## License

Dual-license structure:

- **Code** (source, scripts, config): [MIT](https://opensource.org/licenses/MIT) or [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), at your option.
- **Data and derived artifacts** (datasets, rendered images, model outputs, trained weights): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Anything derived from MathWriting must carry the same license.
