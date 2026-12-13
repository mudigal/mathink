"""Usage: uv run python scripts/merge_lora.py checkpoints/sft-10k"""
import sys, torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

run = sys.argv[1]
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
base = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
merged = PeftModel.from_pretrained(base, f"{run}/adapter").merge_and_unload()
merged.save_pretrained(f"{run}/merged")
AutoProcessor.from_pretrained(MODEL).save_pretrained(f"{run}/merged")
print(f"Merged model saved to {run}/merged")