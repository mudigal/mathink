import sys, glob, collections
sys.path.insert(0, ".")
from mathink.ink import read_inkml

files = glob.glob("data/mathwriting-2024-excerpt/**/*.inkml", recursive=True)
types = collections.Counter()
for f in files:
    ann, strokes = read_inkml(f)
    types.update(ann.keys())

print(f"{len(files)} files")
for t, n in types.most_common():
    print(f"{t:25s} {n}")

ann, strokes = read_inkml(files[0])
print("\nExample:", files[0])
for k, v in ann.items():
    print(f"  {k}: {v[:80]}")
print(f"  strokes: {len(strokes)}, first points: {strokes[0][:3]}")

import os
by_folder = collections.defaultdict(collections.Counter)
for f in files:
    ann, _ = read_inkml(f)
    folder = os.path.basename(os.path.dirname(f))
    by_folder[folder]["files"] += 1
    by_folder[folder]["has_normalized"] += "normalizedLabel" in ann
for folder, c in sorted(by_folder.items()):
    print(f"{folder:12s} files={c['files']:4d}  with normalizedLabel={c['has_normalized']}")