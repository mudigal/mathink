# mathink

Benchmark for vision-language models on handwritten math recognition, built on the [MathWriting](https://arxiv.org/abs/2404.10690) dataset.

**Goal:** one command evaluates any VLM on a fixed test set and produces a results table.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                        # install dependencies from uv.lock
bash scripts/get_data.sh       # download MathWriting dataset (~2.9 GB)
```

## Dataset

MathWriting ([paper](https://arxiv.org/abs/2404.10690), [data](https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz), [excerpt](https://storage.googleapis.com/mathwriting_data/mathwriting-2024-excerpt.tgz)) contains 230k human-written and ~400k synthetic handwritten math samples as online ink (stroke coordinates in InkML), not images. We rasterize them to PNGs before feeding them to a VLM.

Each sample has a raw LaTeX label and a **normalized label** — the normalized form is used for all scoring.

### Frozen splits

We fix three evaluation manifests (seed 42, committed in `manifests/`):

| Manifest | Source split | Samples | Purpose |
|---|---|---|---|
| `test_1k.jsonl` | test | 1,000 | Primary comparison set across all experiments |
| `dev_300.jsonl` | valid | 300 | Prompt/parameter tuning only |
| `test_full.jsonl` | test | all | Final headline number at project end |

Build them (also renders the PNGs):

```bash
uv run python scripts/build_manifests.py
```

## Project structure

```
mathink/
  ink.py              # InkML parsing + rasterization
  metrics.py          # scoring (planned)
  normalize.py        # LaTeX normalization (planned)
  models.py           # VLM adapters (planned)
  evaluate.py         # evaluation runner (planned)
manifests/            # frozen sample-ID lists (committed)
data/                 # raw archives + rendered PNGs (git-ignored)
results/              # per-run JSON + markdown tables (git-ignored)
scripts/              # data download, manifest building, utilities
```

## License

Dual-license structure:

- **Code** (source, scripts, config): [MIT](https://opensource.org/licenses/MIT) or [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), at your option.
- **Data and derived artifacts** (datasets, rendered images, model outputs, trained weights): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Anything derived from MathWriting must carry the same license.
