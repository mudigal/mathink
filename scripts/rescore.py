"""Re-score a finished run from its saved raw replies (no model calls).
Usage: uv run python scripts/rescore.py results/gemini-3.8-flash/2026-12-11_143630
"""
import sys, json
from pathlib import Path
sys.path.insert(0, ".")
from mathink.metrics import clean_output, score
from mathink.evaluate import summarize, to_markdown

run = Path(sys.argv[1])
records = [json.loads(line) for line in open(run / "predictions.jsonl")]
for r in records:
    r["pred"] = "" if r.get("finish_reason") == "length" else clean_output(r["raw"])
    r.update(score(r["pred"], r["ref"]))

with open(run / "predictions.jsonl", "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

old = json.loads((run / "summary.json").read_text())
summary = summarize(records)
for key in ("model", "manifest", "temperature"):
    summary[key] = old.get(key)
(run / "summary.json").write_text(json.dumps(summary, indent=2))
(run / "table.md").write_text(to_markdown(summary["model"], summary))
print(to_markdown(summary["model"], summary))