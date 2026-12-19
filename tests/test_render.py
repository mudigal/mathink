import json
from pathlib import Path

import pytest

from mathink import render
from mathink.ink import read_inkml, rasterize


def test_original_profile_matches_recorded_settings():
    # all published results were made with these settings; they must never change silently
    recorded = json.load(open("manifests/manifest_meta.json"))["render"]
    assert render.settings("h128") == recorded


def test_original_profile_keeps_its_file_names():
    assert render.manifest("dev_1k", "h128") == Path("manifests/dev_1k.jsonl")
    assert render.image_dir("h128") == Path("data/images")
    assert render.manifest("dev_1k", "h256") == Path("manifests/dev_1k_h256.jsonl")


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError):
        render.settings("h999")


@pytest.mark.parametrize("profile", sorted(render.PROFILES))
def test_rendered_height(profile):
    files = sorted(Path("data").rglob("*.inkml"))[:1]
    if not files:
        pytest.skip("no InkML files under data/")
    _, strokes = read_inkml(files[0])
    assert rasterize(strokes, **render.settings(profile)).size[1] == render.settings(profile)["height"]


@pytest.mark.parametrize("name", ["dev_300", "dev_1k", "test_1k"])
def test_new_profiles_use_the_same_samples(name):
    orig = render.manifest(name, "h128")
    for profile in render.PROFILES:
        other = render.manifest(name, profile)
        if profile == "h128" or not other.exists():
            continue
        ids = lambda p: [json.loads(l)["sample_id"] for l in open(p)]
        assert ids(other) == ids(orig), f"{other} differs from {orig}"
