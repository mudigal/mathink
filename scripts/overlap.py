"""How many evaluation formulas also appear (same normalized label) in the training data,
and how does the model score on seen vs unseen formulas?

Usage:
  uv run python scripts/overlap.py                       # overlap of dev_1k and test_1k with train
  uv run python scripts/overlap.py PRED.jsonl [PRED...]  # plus accuracy split for these runs
"""
import json
import sys
from pathlib import Path

from mathink.metrics import normalize

LABEL_KEYS = ["normalized_label", "normalizedLabel", "label_norm", "label", "ref", "reference"]
REF_KEYS = ["ref", "reference", "label", "normalized_label", "target"]


def pick(row, keys, what, path):
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    sys.exit(f"No {what} field in {path}. Fields found: {sorted(row)}")


def labels(path):
    rows = [json.loads(line) for line in open(path)]
    return {r.get("sample_id", i): normalize(pick(r, LABEL_KEYS, "label", path)) for i, r in enumerate(rows)}


train_path = Path("manifests/train_human.jsonl")
if not train_path.exists():
    sys.exit("manifests/train_human.jsonl missing: run  uv run python scripts/build_train_manifest.py")
train = set(labels(train_path).values())
print(f"Training formulas: {len(train):,} unique normalized labels\n")

for name in ["dev_1k", "test_1k"]:
    lab = labels(f"manifests/{name}.jsonl")
    seen = sum(v in train for v in lab.values())
    print(f"{name:8s}: {seen:4d} / {len(lab)} formulas also in training ({seen / len(lab):.1%})")

for pred_path in sys.argv[1:]:
    rows = [json.loads(line) for line in open(pred_path)]
    groups = {True: [], False: []}
    for r in rows:
        ref = normalize(pick(r, REF_KEYS, "reference", pred_path))
        groups[ref in train].append(r)
    print(f"\n{pred_path}")
    for seen, rs in groups.items():
        if not rs:
            continue
        nm = sum(bool(r.get("norm_match")) for r in rs) / len(rs)
        sp = [r["sympy"] for r in rs if r.get("sympy") is not None]
        sp_txt = f"{sum(map(bool, sp)) / len(sp):.1%}" if sp else "n/a"
        print(f"  {'seen in train' if seen else 'unseen':14s} n={len(rs):4d}  normalized {nm:.1%}  SymPy {sp_txt}")