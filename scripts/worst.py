"""Show the worst-scoring answers from the latest run of a model.

Usage:
  uv run python scripts/worst.py qwen2.5-vl-3b          # 5 worst
  uv run python scripts/worst.py qwen2.5-vl-3b 10       # 10 worst
"""
import sys, json, glob

model = sys.argv[1]                                   # folder name under results/
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5      # how many to show

runs = sorted(glob.glob(f"results/{model}/*/predictions.jsonl"))
if not runs:
    sys.exit(f"No results found in results/{model}/")
latest = runs[-1]                                     # newest run (folders are dated)
print(f"Reading {latest}\n")

rows = [json.loads(line) for line in open(latest)]
rows.sort(key=lambda r: -r["cer"])                    # highest CER first

for r in rows[:n]:
    print(f"CER {r['cer']:.2f}   sympy={r['sympy']}   renders={r['renders']}")
    print("  label:", r["ref"])
    print("  raw  :", repr(r["raw"][:200]))
    print("  pred :", repr(r["pred"][:200]))
    print()
