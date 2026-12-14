"""List all human-written training samples in a fixed random order (fast version)."""
import json, random, re, os
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm

SRC = Path("data/mathwriting-2024/train")
LABEL = re.compile(r'<annotation type="normalizedLabel">(.*?)</annotation>', re.S)

def read_label(path):
    text = path.read_text(encoding="utf-8")
    m = LABEL.search(text)
    return path, (m.group(1) if m else None)

if __name__ == "__main__":
    files = sorted(SRC.glob("*.inkml"))
    random.Random(42).shuffle(files)                     # same order as before
    test_ids = {json.loads(l)["sample_id"] for l in open("manifests/test_full.jsonl")}

    with Pool(os.cpu_count()) as pool:
        results = list(tqdm(pool.imap(read_label, files, chunksize=256), total=len(files)))

    missing = 0
    with open("manifests/train_human.jsonl", "w") as fh:
        for f, label in results:                         # results keep the shuffled order
            assert f.stem not in test_ids, f"test sample in training data: {f.stem}"
            if label is None:
                missing += 1
                continue
            label = (label.replace("&lt;", "<").replace("&gt;", ">")
                          .replace("&amp;", "&").replace("&quot;", '"'))
            fh.write(json.dumps({"sample_id": f.stem, "inkml": str(f),
                                 "normalized_label": label}) + "\n")
    print(f"{len(results) - missing} training samples written, {missing} without a label")
