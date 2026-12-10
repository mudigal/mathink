import glob, random
from pathlib import Path

import numpy as np
import pytest

from mathink.ink import read_inkml, rasterize

EXCERPT = Path("data/mathwriting-2024-excerpt")
SPLITS = ["train", "valid", "test", "synthetic"]      # symbols/ deliberately left out

def sample_files(n=10):
    files = []
    for split in SPLITS:
        files += sorted(glob.glob(str(EXCERPT / split / "*.inkml")))
    return random.Random(0).sample(files, n)

# Skip (rather than fail) if the excerpt hasn't been downloaded on this machine
pytestmark = pytest.mark.skipif(not EXCERPT.exists(), reason="excerpt data not downloaded")

@pytest.mark.parametrize("path", sample_files())
def test_parse_and_render(path):
    ann, strokes = read_inkml(path)

    # labels exist and aren't empty
    assert ann.get("label", "").strip(), f"empty label in {path}"
    assert ann.get("normalizedLabel", "").strip(), f"empty normalizedLabel in {path}"

    # there is actual pen data
    assert len(strokes) > 0, f"no strokes in {path}"
    assert all(len(s) > 0 for s in strokes), f"empty stroke in {path}"

    # the rendered image has the expected shape and isn't blank
    img = rasterize(strokes)
    assert img.size[1] == 128, f"unexpected height {img.size} for {path}"
    pixels = np.array(img.convert("L"))
    ink_ratio = (pixels < 128).mean()          # share of dark pixels
    assert 0.001 < ink_ratio < 0.5, f"image looks blank or filled ({ink_ratio:.4f}) for {path}"


def test_rasterize_simple_line():
    """Works without any dataset: one diagonal stroke must produce some ink."""
    img = rasterize([[(0, 0), (10, 10), (20, 20)]])
    pixels = np.array(img.convert("L"))
    assert (pixels < 128).any()