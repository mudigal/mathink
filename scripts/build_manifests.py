import sys, json, random, hashlib
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from mathink.ink import read_inkml, rasterize

SRC = Path("data/mathwriting-2024")          # full dataset folder (check the name)
IMG = Path("data/images")
MAN = Path("manifests"); MAN.mkdir(exist_ok=True)
RENDER = {"height": 128, "pad": 8, "width_px": 4}   # rendering settings, recorded below
SEED = 42

def build(split, n, out_name):
    files = sorted((SRC / split).glob("*.inkml"))      # sorted, so every machine sees the same order
    if n is not None:
        files = random.Random(SEED).sample(files, n)
        files.sort()
    (IMG / split).mkdir(parents=True, exist_ok=True)
    with open(MAN / out_name, "w") as fh:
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
    print(f"{out_name}: {len(files)} samples")

build("test", 1000, "test_1k.jsonl")
build("valid", 300, "dev_300.jsonl")
build("test", None, "test_full.jsonl")
build("valid", 1000, "dev_1k.jsonl")

# record exactly how the images were made, and a fingerprint of each manifest
meta = {"render": RENDER, "seed": SEED, "source": "MathWriting 2024 (CC BY-NC-SA 4.0)"}
for m in sorted(MAN.glob("*.jsonl")):
    meta[m.name] = hashlib.sha256(m.read_bytes()).hexdigest()[:16]
(MAN / "manifest_meta.json").write_text(json.dumps(meta, indent=2))