"""List all human-written training samples in a fixed random order."""
import sys, json, random
sys.path.insert(0, ".")
from pathlib import Path
from mathink.ink import read_inkml

SRC = Path("data/mathwriting-2024/train")
files = sorted(SRC.glob("*.inkml"))
random.Random(42).shuffle(files)

test_ids = {json.loads(l)["sample_id"] for l in open("manifests/test_full.jsonl")}

with open("manifests/train_human.jsonl", "w") as fh:
    for f in files:
        assert f.stem not in test_ids, f"test sample in training data: {f.stem}"
        ann, _ = read_inkml(f)
        fh.write(json.dumps({"sample_id": f.stem, "inkml": str(f),
                             "normalized_label": ann["normalizedLabel"]}) + "\n")
print(f"{len(files)} training samples")