"""Training examples for supervised fine-tuning."""
import json
import torch
from PIL import Image
from torch.utils.data import Dataset

from mathink import render
from mathink.ink import read_inkml, rasterize
from mathink.models import PROMPT


def render_settings(profile=None):
    """Rendering settings for training; must match how that profile's evaluation images were made."""
    settings = render.settings(profile)
    recorded = json.load(open(render.meta_path(profile)))["render"]
    assert settings == recorded, (f"render profile {profile or render.current()} is {settings}, "
                                  f"but its evaluation images were made with {recorded}")
    return settings


class InkDataset(Dataset):
    """Reads a manifest; draws the image from InkML, or loads a ready PNG."""

    def __init__(self, manifest, limit=None, profile=None):
        with open(manifest) as f:
            self.rows = [json.loads(line) for line in f]
        if limit:
            self.rows = self.rows[:limit]
        self.render = render_settings(profile)
        # rows with a ready-made image ignore the render profile, so check they were drawn with it
        if self.rows and "image" in self.rows[0] and self.rows[0].get("height") != self.render["height"]:
            raise ValueError(f"{manifest} has {self.rows[0].get('height')} px images, "
                             f"but render profile needs {self.render['height']} px")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if "image" in r:
            image = Image.open(r["image"]).convert("RGB")
        else:
            _, strokes = read_inkml(r["inkml"])
            image = rasterize(strokes, **self.render)
        return {"image": image, "label": r["normalized_label"]}


def make_collate(processor):
    """Build a function that turns a list of examples into one training batch."""
    marker = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    m = len(marker)

    def answer_start(ids):
        ids = ids.tolist()
        for j in range(len(ids) - m, -1, -1):          # search from the end
            if ids[j:j + m] == marker:
                return j + m
        raise ValueError("assistant marker not found")

    def collate(batch):
        texts, images = [], []
        for ex in batch:
            user = {"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": PROMPT}]}
            answer = {"role": "assistant", "content": [{"type": "text", "text": ex["label"]}]}
            texts.append(processor.apply_chat_template([user, answer], tokenize=False))
            images.append([ex["image"]])

        enc = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100             # padding: don't train
        for i in range(labels.shape[0]):
            labels[i, :answer_start(enc["input_ids"][i])] = -100   # image + prompt: don't train
        enc["labels"] = labels
        return enc

    return collate