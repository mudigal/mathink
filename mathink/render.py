"""Rendering profiles: how pen strokes are drawn into images.

All rendering settings live here. Every profile has its own image folder and its own
evaluation manifests, so changing profile never touches the results of another.

  h128 - the original setting: all results up to the error analysis use it
  h256 - "higher-detail rendering": twice the height, the same thin pen as the
         512 px inspections in the manual review (scripts/show_ink.py)
"""
import os
from pathlib import Path

PROFILES = {
    "h128": {"height": 128, "pad": 8, "width_px": 4},
    "h256": {"height": 256, "pad": 16, "width_px": 3},
}
DEFAULT = "h128"


def current():
    """The profile chosen with the MATHINK_RENDER environment variable (default h128)."""
    return os.environ.get("MATHINK_RENDER", DEFAULT)


def settings(profile=None):
    profile = profile or current()
    if profile not in PROFILES:
        raise ValueError(f"unknown render profile {profile!r}; choose from {sorted(PROFILES)}")
    return dict(PROFILES[profile])


def suffix(profile=None):
    """'' for the original profile, so its file names stay unchanged; '_h256' otherwise."""
    profile = profile or current()
    return "" if profile == DEFAULT else f"_{profile}"


def manifest(name, profile=None):
    """manifest('dev_1k', 'h256') -> manifests/dev_1k_h256.jsonl"""
    return Path("manifests") / f"{name}{suffix(profile)}.jsonl"


def image_dir(profile=None):
    return Path("data") / f"images{suffix(profile)}"


def meta_path(profile=None):
    return Path("manifests") / f"manifest_meta{suffix(profile)}.json"
