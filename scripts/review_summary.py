"""Summarise a manual review exported from results/error_samples.html.

Usage:  uv run python scripts/review_summary.py results/review.json
"""
import json
import sys
from collections import Counter

data = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/review.json"))
rows = [r for r in data["reviews"] if r.get("verdict")]
n = len(rows)
if not n:
    sys.exit("No reviewed cards with a verdict in this file.")

print(f"Run: {data['run']}   reviewed failures: {n}\n")
verdicts = Counter(r["verdict"] for r in rows)
for v in ["model error", "ambiguous", "label error"]:
    print(f"  {v:12s} {verdicts[v]:4d}  ({verdicts[v] / n:.0%})")
res = sum(r.get("resolution_helps", False) for r in rows)
print(f"\n  resolution helps (detail visible at 512 px, lost at 128 px): {res} ({res / n:.0%})")

recat = [r for r in rows if r["category"] != r.get("auto_category")]
print(f"  re-categorised by hand: {len(recat)} ({len(recat) / n:.0%})")
for r in recat:
    print(f"    {r['sample_id']}: {r.get('auto_category')}  ->  {r['category']}")

print("\nVerdict by (corrected) category:")
cats = Counter(r["category"] for r in rows)
print(f"  {'category':48s} {'n':>3s} {'model':>6s} {'ambig':>6s} {'label':>6s} {'res':>4s}")
for c, k in cats.most_common():
    rs = [r for r in rows if r["category"] == c]
    cnt = Counter(r["verdict"] for r in rs)
    print(f"  {c:48s} {k:3d} {cnt['model error']:6d} {cnt['ambiguous']:6d} {cnt['label error']:6d}"
          f" {sum(r.get('resolution_helps', False) for r in rs):4d}")

notes = [r for r in data["reviews"] if r.get("note")]
if notes:
    print("\nNotes:")
    for r in notes:
        print(f"  {r['sample_id']} [{r.get('verdict') or '-'}]: {r['note']}")