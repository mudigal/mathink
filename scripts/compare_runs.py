"""Paired comparison of two runs on the same samples.
Usage: uv run python scripts/compare_runs.py <runA>/predictions.jsonl <runB>/predictions.jsonl [metric]
"""
import sys, json, random

a = {r["sample_id"]: r for r in map(json.loads, open(sys.argv[1]))}
b = {r["sample_id"]: r for r in map(json.loads, open(sys.argv[2]))}
metric = sys.argv[3] if len(sys.argv) > 3 else "sympy"

ids = [i for i in a if i in b and a[i][metric] is not None and b[i][metric] is not None]
diffs = [float(a[i][metric]) - float(b[i][metric]) for i in ids]

rng = random.Random(0)
boot = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(2000))
mean = sum(diffs) / len(diffs)
print(f"{metric}: A - B = {mean:+.3f}  (95% CI {boot[50]:+.3f} to {boot[1949]:+.3f}), n = {len(ids)}")
print(f"A right, B wrong: {sum(d > 0 for d in diffs)}   B right, A wrong: {sum(d < 0 for d in diffs)}")