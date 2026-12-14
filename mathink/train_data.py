"""Training examples for supervised fine-tuning."""
import json
import torch
from PIL import Image
from torch.utils.data import Dataset

from mathink.ink import read_inkml, rasterize
from mathink.models import PROMPT

# Use exactly the rendering settings the test images were made with
RENDER = json.load(open("manifests/manifest_meta.json"))["render"]


class InkDataset(Dataset):
    """Reads a manifest; draws the image from InkML, or loads a ready PNG."""

    def __init__(self, manifest, limit=None):
        with open(manifest) as f:
            self.rows = [json.loads(line) for line in f]
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if "image" in r:
            image = Image.open(r["image"]).convert("RGB")
        else:
            _, strokes = read_inkml(r["inkml"])
            image = rasterize(strokes, **RENDER)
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