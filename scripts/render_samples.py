import sys, glob, random
sys.path.insert(0, ".")
from pathlib import Path
from mathink.ink import read_inkml, rasterize

random.seed(0)
out = Path("data/preview"); out.mkdir(parents=True, exist_ok=True)

files = []
for split in ["train", "valid", "test", "synthetic"]:
    fs = glob.glob(f"data/mathwriting-2024-excerpt/{split}/*.inkml")
    files += random.sample(fs, 5)

with open(out / "labels.txt", "w") as log:
    for f in files:
        ann, strokes = read_inkml(f)
        img = rasterize(strokes)
        name = f"{Path(f).parent.name}_{Path(f).stem}.png"
        img.save(out / name)
        log.write(f"{name}\t{img.size}\t{ann['normalizedLabel']}\n")

print(f"Saved {len(files)} images to {out}/")