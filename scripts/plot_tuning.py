"""Draw the overfitting study chart from reports/tuning/validation_curves.csv.

Top row: training vs validation ROC-AUC (the gap between them = overfitting).
Bottom row: validation calibration error (ECE) - lower means the risk % is more trustworthy.

Run after scripts/tune_model.py:
    python scripts/plot_tuning.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
curves = pd.read_csv(ROOT / "reports" / "tuning" / "validation_curves.csv")
TRAIN, VAL, INK, MUTED = "#0b7fa3", "#c2780a", "#1f2937", "#5a6b80"
PANELS = [("min_samples_leaf", "min_samples_leaf (patients per leaf)", 1),
          ("max_depth", "max_depth (None = unlimited)", 10)]

fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), dpi=150, sharex="col",
                         gridspec_kw={"height_ratios": [3, 2]})
for col, (name, label, current) in enumerate(PANELS):
    d = curves[curves.varied == name].copy()
    d["x"] = d[name].fillna(999)  # None (unlimited) goes last
    d = d.sort_values("x")
    ticks = [str(int(v)) if v < 999 else "None" for v in d.x]
    xs = range(len(d))
    cur = ticks.index(str(current))

    top, bottom = axes[0, col], axes[1, col]
    top.plot(xs, d.train_auc, color=TRAIN, lw=2, marker="o", ms=5, label="Training")
    top.plot(xs, d.val_auc, color=VAL, lw=2, marker="o", ms=5, label="Validation (CV)")
    top.text(len(d) - 0.9, d.train_auc.iloc[-1], "Training", color=INK, fontsize=8, va="center")
    top.text(len(d) - 0.9, d.val_auc.iloc[-1], "Validation", color=INK, fontsize=8, va="center")
    top.set(ylim=(0.85, 1.01), ylabel="ROC-AUC" if col == 0 else None,
            title=f"Effect of {name}")
    bottom.plot(xs, d.val_ece, color=VAL, lw=2, marker="o", ms=5)
    bottom.set(ylim=(0, 0.14), ylabel="Validation ECE\n(lower = better)" if col == 0 else None,
               xlabel=label, xticks=list(xs), xticklabels=ticks)
    for ax in (top, bottom):
        ax.axvline(cur, color=MUTED, ls=":", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb", lw=0.6)
        ax.tick_params(colors=MUTED, labelsize=8)
    top.annotate(" v1.1.0", (cur, 0.86), color=MUTED, fontsize=8, ha="left")

fig.suptitle("Regularising the Random Forest: smaller overfitting gap, worse calibration",
             fontsize=11, color=INK)
fig.text(0.99, 0.005, "10x stratified 5-fold CV on the 242 training patients; other settings as v1.1.0",
         ha="right", fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 1))
out = ROOT / "reports" / "figures" / "overfitting_study.png"
fig.savefig(out)
print(f"Saved {out.relative_to(ROOT)}")
