"""Run one model over one manifest, save every prediction, and score them.

Examples:
  uv run python -m mathink.evaluate --model oracle --manifest manifests/dev_300.jsonl
  uv run python -m mathink.evaluate --model openai-compat --model-id gpt-4o \
      --manifest manifests/dev_300.jsonl --limit 20
"""

import argparse                # reads options typed on the command line (--model, --limit, ...)
import json
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from mathink.metrics import clean_output, score
from mathink.models import get_model


def load_manifest(path, limit=None):
    """Read a .jsonl manifest: one sample per line. Optionally keep only the first N."""
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return rows[:limit] if limit else rows


def bootstrap_ci(values, n=10000, seed=0):
    """95% confidence interval for the mean via bootstrap resampling."""
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(n))
    return round(means[int(0.025 * n)], 4), round(means[int(0.975 * n)], 4)


def summarize(records):
    """Turn per-sample scores into averages for the whole run."""
    summary = {"n": len(records)}
    for key in ["cer", "cer_raw", "exact", "norm_match", "renders"]:
        values = [float(r[key]) for r in records]          # True/False become 1.0/0.0
        summary[key] = {"mean": round(statistics.mean(values), 4), "ci95": bootstrap_ci(values)}

    judged = [float(r["sympy"]) for r in records if r["sympy"] is not None]
    summary["sympy"] = {
        "mean": round(statistics.mean(judged), 4) if judged else None,
        "ci95": bootstrap_ci(judged) if judged else None,
        "parse_rate": round(len(judged) / len(records), 4),   # share where SymPy applied
    }

    times = sorted(r["latency_s"] for r in records)
    summary["latency_s"] = {
        "p50": times[len(times) // 2],                        # the middle value
        "p95": times[min(int(len(times) * 0.95), len(times) - 1)],
    }

    total_edits = sum(r["edits"] for r in records)
    total_chars = sum(r["ref_len"] for r in records)
    summary["cer_corpus"] = round(total_edits / max(total_chars, 1), 4)
    summary["cer_median"] = round(statistics.median(r["cer"] for r in records), 4)
    summary["truncated"] = round(sum(r.get("finish_reason") == "length" for r in records) / len(records), 4)
    return summary


def to_markdown(model_name, s):
    """Full markdown table (header + one row) for a single model run."""
    sym = s["sympy"]
    sym_text = f"{sym['mean']:.1%} ({sym['parse_rate']:.0%})" if sym["mean"] is not None else "n/a"
    header = ("| Model | n | CER ↓ | CER (raw) ↓ | Exact ↑ | Normalized ↑ | SymPy equiv. ↑ (parse rate) "
              "| Renders ↑ | p50 latency |\n|---|---|---|---|---|---|---|---|---|\n")
    row = (f"| {model_name} | {s['n']} | {s['cer_corpus']:.3f} | {s['cer_raw']['mean']:.3f} "
           f"| {s['exact']['mean']:.1%} | {s['norm_match']['mean']:.1%} | {sym_text} | {s['renders']['mean']:.1%} "
           f"| {s['latency_s']['p50']:.2f}s |\n")
    return header + row


def to_terminal(model_name, s):
    """Aligned table for terminal output."""
    sym = s["sympy"]
    sym_text = f"{sym['mean']:.1%} ({sym['parse_rate']:.0%})" if sym["mean"] is not None else "n/a"
    cols = ["Model", "n", "CER", "CER(raw)", "Exact", "Norm", "SymPy(parse%)", "Renders", "p50"]
    vals = [model_name, str(s["n"]), f"{s['cer_corpus']:.3f}", f"{s['cer_raw']['mean']:.3f}",
            f"{s['exact']['mean']:.1%}", f"{s['norm_match']['mean']:.1%}", sym_text,
            f"{s['renders']['mean']:.1%}", f"{s['latency_s']['p50']:.2f}s"]
    widths = [max(len(c), len(v)) + 2 for c, v in zip(cols, vals)]
    header = "".join(c.rjust(w) for c, w in zip(cols, widths))
    row = "".join(v.rjust(w) for v, w in zip(vals, widths))
    sep = "".join("-" * w for w in widths)
    return f"{header}\n{sep}\n{row}"

def ask(model, row):
    """Runs in a worker thread: load the image, call the model, time it."""
    image = Image.open(row["image"]).convert("RGB")
    start = time.perf_counter()
    try:
        raw, finish = model.predict_with_meta(image, ref=row["normalized_label"])
    except Exception as e:
        print(f"  error on {row['sample_id']}: {e}")
        raw, finish = "", "error"
    return raw, finish, time.perf_counter() - start

def main():
    # 1. Read the command-line options
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="oracle, fake or openai-compat")
    p.add_argument("--model-id", help="e.g. Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--base-url", help="e.g. http://localhost:8000/v1 for vLLM")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="name of the variable holding the key")
    p.add_argument("--manifest", required=True)
    p.add_argument("--limit", type=int, help="only the first N samples, for quick tests")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=1024, help="max output tokens (default 1024)")
    p.add_argument("--workers", type=int, default=1, help="parallel requests (1 = one at a time)")
    args = p.parse_args()

    # 2. Create the model adapter
    if args.model == "openai-compat":
        model = get_model(args.model, model_id=args.model_id, base_url=args.base_url,
                          api_key_env=args.api_key_env, temperature=args.temperature,
                          max_tokens=args.max_tokens)
    else:
        model = get_model(args.model)

    # 3. Prepare the output folder, e.g. results/Qwen__Qwen2.5-VL-3B-Instruct/2026-12-11_103045/
    rows = load_manifest(args.manifest, args.limit)
    safe_name = model.name.replace("/", "__")              # "/" isn't allowed in folder names
    out_dir = Path("results") / safe_name / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if out_dir.exists():
        out_dir = Path(str(out_dir) + "_1")
    out_dir.mkdir(parents=True)

    # 4. Ask the model in parallel; clean, score and save in the main thread, in manifest order
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, \
         open(out_dir / "predictions.jsonl", "w") as f:
        answers = pool.map(lambda row: ask(model, row), rows)   # starts all requests
        for i, (row, (raw, finish, latency)) in enumerate(zip(rows, answers), start=1):
            ref = row["normalized_label"]
            pred = "" if finish == "length" else clean_output(raw)
            record = {"sample_id": row["sample_id"], "ref": ref, "raw": raw, "pred": pred,
                      "finish_reason": finish, "latency_s": round(latency, 3),
                      **score(pred, ref)}
            records.append(record)
            f.write(json.dumps(record) + "\n")
            f.flush()                                            # saved as we go
            if i % 50 == 0 or len(rows) <= 50:
                print(f"  {i}/{len(rows)} done  ({latency:.1f}s)")

    # 5. Summarise and save
    summary = summarize(records)
    summary.update({"model": model.name, "manifest": args.manifest, "temperature": args.temperature})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "table.md").write_text(to_markdown(model.name, summary))
    print(to_terminal(model.name, summary))
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()