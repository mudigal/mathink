"""Plot quality vs training-set size (dev_1k, LoRA rank 16) -> results/data_scaling.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# dev_1k results (rank 16); x = training samples (0 plotted at 1k on the log axis)
LABELS = ["0", "10k", "50k", "~230k"]
X = [1_000, 10_000, 50_000, 230_000]
SYMPY = [30.7, 59.0, 68.2, 78.7]
NORM = [18.9, 52.1, 62.4, 73.6]
CER = [0.408, 0.124, 0.086, 0.056]
GEMINI_SYMPY, GEMINI_NORM = 61.4, 47.5   # Gemini 3.8 Flash on dev_1k, zero-shot

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.plot(X, SYMPY, "o-", label="SymPy equivalence")
ax1.plot(X, NORM, "s-", label="Normalized match")
ax1.axhline(GEMINI_SYMPY, ls="--", lw=1, color="C0", alpha=0.6)
ax1.axhline(GEMINI_NORM, ls="--", lw=1, color="C1", alpha=0.6)
ax1.text(X[0], GEMINI_SYMPY + 1, "Gemini 3.8 Flash (SymPy)", fontsize=8, color="C0")
ax1.text(X[0], GEMINI_NORM + 1, "Gemini 3.8 Flash (normalized)", fontsize=8, color="C1")
ax1.set_ylabel("% correct ↑")
ax1.set_ylim(0, 100)
ax1.set_title("Accuracy vs training data")
ax1.legend(loc="lower right")

ax2.plot(X, CER, "o-", color="C2")
ax2.set_ylabel("CER ↓")
ax2.set_ylim(0, 0.45)
ax2.set_title("Character error rate vs training data")

for ax in (ax1, ax2):
    ax.set_xscale("log")
    ax.set_xticks(X)
    ax.set_xticklabels(LABELS)
    ax.minorticks_off()
    ax.set_xlabel("Human-written training samples")
    ax.grid(alpha=0.3)

fig.suptitle("Qwen2.5-VL-3B + LoRA (rank 16) on MathWriting, dev_1k", fontsize=11)
fig.tight_layout()
out = Path("results/data_scaling.png")
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150)
print(f"Saved {out}")