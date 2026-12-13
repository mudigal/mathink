from transformers import AutoProcessor
from mathink.train_data import InkDataset, make_collate


def test_only_the_answer_is_trained():
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
    proc.tokenizer.padding_side = "right"
    ds = InkDataset("manifests/dev_300.jsonl", limit=4)
    batch = make_collate(proc)([ds[i] for i in range(4)])
    for i in range(4):
        kept = batch["labels"][i][batch["labels"][i] != -100]
        text = proc.tokenizer.decode(kept)
        assert text.startswith(ds[i]["label"]), text            # trained part starts with the answer
        assert text.strip().endswith("<|im_end|>"), text       # ... and teaches the model to stop