"""Build the frozen evaluation manifests and their images.

  uv run python scripts/build_manifests.py                 # original h128 profile (unchanged)
  uv run python scripts/build_manifests.py --render h256   # same samples, drawn at 256 px
"""
import sys, json, random, hashlib, argparse
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from mathink.ink import read_inkml, rasterize
from mathink import render

p = argparse.ArgumentParser()
p.add_argument("--render", default=render.DEFAULT, choices=sorted(render.PROFILES))
args = p.parse_args()

SRC = Path("data/mathwriting-2024")          # full dataset folder
IMG = render.image_dir(args.render)
MAN = Path("manifests"); MAN.mkdir(exist_ok=True)
RENDER = render.settings(args.render)          # rendering settings, recorded below
SEED = 42

def build(split, n, name):
    files = sorted((SRC / split).glob("*.inkml"))      # sorted, so every machine sees the same order
    if n is not None:
        files = random.Random(SEED).sample(files, n)
        files.sort()
    (IMG / split).mkdir(parents=True, exist_ok=True)
    out = render.manifest(name, args.render)
    with open(out, "w") as fh:
        for f in files:
            ann, strokes = read_inkml(f)
            img_path = IMG / split / f"{f.stem}.png"
            if not img_path.exists():
                img = rasterize(strokes, **RENDER)
                img.save(img_path)
            else:
                img = Image.open(img_path)
            w, h = img.size
            fh.write(json.dumps({
                "sample_id": f.stem, "split": split,
                "normalized_label": ann["normalizedLabel"], "label": ann["label"],
                "image": str(img_path), "width": w, "height": h,
            }) + "\n")
    print(f"{out.name}: {len(files)} samples")
    return out

built = [build("test", 1000, "test_1k"), build("valid", 300, "dev_300")]
if args.render == render.DEFAULT:
    built.append(build("test", None, "test_full"))     # only needed once: it excludes test from training
built.append(build("valid", 1000, "dev_1k"))

# a new profile must contain exactly the same samples, in the same order, as the original
if args.render != render.DEFAULT:
    for out in built:
        orig = MAN / out.name.replace(render.suffix(args.render), "")
        ids = lambda path: [json.loads(l)["sample_id"] for l in open(path)]
        assert ids(out) == ids(orig), f"{out.name} has different samples than {orig.name}"
    print("Same samples as the original manifests: OK")

# record exactly how the images were made, and a fingerprint of each manifest
meta = {"render": RENDER, "seed": SEED, "source": "MathWriting 2024 (CC BY-NC-SA 4.0)"}
if args.render == render.DEFAULT:
    manifests = [m for m in sorted(MAN.glob("*.jsonl")) if not any(
        m.stem.endswith(render.suffix(p)) for p in render.PROFILES if p != render.DEFAULT)]
else:
    manifests = sorted(built)
for m in manifests:
    meta[m.name] = hashlib.sha256(m.read_bytes()).hexdigest()[:16]
render.meta_path(args.render).write_text(json.dumps(meta, indent=2))
print(f"Wrote {render.meta_path(args.render)}")
