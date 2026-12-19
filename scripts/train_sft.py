"""Fine-tune Qwen2.5-VL-3B with LoRA on handwritten math.

Example: uv run python scripts/train_sft.py --n-train 10000 --lora-r 16 --out checkpoints/sft-10k
"""
import sys, argparse
sys.path.insert(0, ".")
import torch
from transformers import (AutoProcessor, Qwen2_5_VLForConditionalGeneration,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model
from mathink.train_data import InkDataset, make_collate

p = argparse.ArgumentParser()
p.add_argument("--n-train", type=int, required=True)
p.add_argument("--lora-r", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--epochs", type=float, default=1)
p.add_argument("--max-steps", type=int, default=-1, help="stop early (smoke tests)")
p.add_argument("--batch", type=int, default=8)
p.add_argument("--grad-accum", type=int, default=4)      # effective batch = 8 x 4 = 32
p.add_argument("--out", required=True)
p.add_argument("--grad-ckpt", action="store_true", help="save memory, ~30% slower")
p.add_argument("--render", default=None, help="render profile, e.g. h256 (default: $MATHINK_RENDER or h128)")
args = p.parse_args()
from mathink import render
args.render = args.render or render.current()
print(f"Render profile: {args.render} {render.settings(args.render)}")

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
processor = AutoProcessor.from_pretrained(MODEL)
processor.tokenizer.padding_side = "right"                 # required by the masking
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa")

lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
                  task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.print_trainable_parameters()

# one training manifest for all render profiles: its rows hold InkML only, drawn on the fly
train = InkDataset("manifests/train_human.jsonl", limit=args.n_train, profile=args.render)
dev = InkDataset(render.manifest("dev_300", args.render), profile=args.render)   # for eval loss only

import math
import os
steps_per_epoch = math.ceil(len(train) / (args.batch * args.grad_accum))
total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
warmup = max(1, int(0.03 * total_steps))                  # first 3% of steps: gentle warm-up

targs = TrainingArguments(
    output_dir=args.out,
    per_device_train_batch_size=args.batch,
    per_device_eval_batch_size=args.batch,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=warmup,
    num_train_epochs=args.epochs, max_steps=args.max_steps,
    bf16=True,
    activation_checkpointing=args.grad_ckpt,
    activation_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=10, eval_strategy="steps", eval_steps=200,
    save_strategy="steps", save_steps=500, save_total_limit=2,
    dataloader_num_workers=min(16, os.cpu_count()),                               # images are drawn in parallel
    remove_unused_columns=False,                            # our collator needs the raw examples
    report_to="wandb", run_name=args.out.split("/")[-1],
)
Trainer(model=model, args=targs, train_dataset=train, eval_dataset=dev,
        data_collator=make_collate(processor)).train()

model.save_pretrained(f"{args.out}/adapter")
print(f"Saved adapter to {args.out}/adapter")