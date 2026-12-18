"""Render one sample's original pen strokes at high resolution, to check what was really written.

Usage:
  PYTHONPATH=. uv run python scripts/show_ink.py SAMPLE_ID [SAMPLE_ID ...] [--height 512]
Saves /tmp/ink_<SAMPLE_ID>.png and opens it (macOS).
"""
import json
import subprocess
import sys
from pathlib import Path

from mathink.ink import read_inkml, rasterize

args = sys.argv[1:]
height = 512
if "--height" in args:
    i = args.index("--height")
    height = int(args[i + 1])
    del args[i:i + 2]
if not args:
    sys.exit(__doc__)

# sample_id -> split, from the evaluation manifests
splits = {}
for m in Path("manifests").glob("*.jsonl"):
    if m.name.startswith("train"):
        continue
    for line in open(m):
        r = json.loads(line)
        splits[r["sample_id"]] = r.get("split")

for sid in args:
    candidates = [Path(f"data/mathwriting-2024/{splits[sid]}/{sid}.inkml")] if sid in splits else []
    candidates += list(Path("data").rglob(f"{sid}.inkml"))
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        print(f"{sid}: ink file not found under data/")
        continue
    strokes = read_inkml(str(path))[-1]          # read_inkml returns (annotations, strokes)
    out = Path(f"/tmp/ink_{sid}.png")
    rasterize(strokes, height=height, pad=8, width_px=3).save(out)
    print(f"{sid}: {path} -> {out}")
    if sys.platform == "darwin":
        subprocess.run(["open", str(out)])