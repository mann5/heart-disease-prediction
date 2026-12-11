"""Draw the reliability (calibration) diagram from models/model_metadata.json.

Run after scripts/evaluate_model.py:
    python scripts/plot_calibration.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
cal = json.loads((ROOT / "models" / "model_metadata.json").read_text())["calibration"]

fig, ax = plt.subplots(figsize=(5.5, 5), dpi=150)
ax.plot([0, 1], [0, 1], ls="--", color="#8a97a8", lw=1, label="Perfect calibration")
for key, name, color, dy in [("reliability_train_cv", "5-fold CV, 242 training patients", "#0e7490", -12),
                             ("reliability_test", "Hold-out test, 61 patients", "#c2780a", 7)]:
    rows = cal[key]
    ax.plot([r["mean_predicted"] for r in rows], [r["observed_rate"] for r in rows],
            marker="o", color=color, lw=2, label=name)
    for r in rows:
        ax.annotate(str(r["patients"]), (r["mean_predicted"], r["observed_rate"]),
                    textcoords="offset points", xytext=(-14, dy), fontsize=7, color=color)
ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Predicted probability of heart disease",
       ylabel="Observed rate of heart disease",
       title=f"Calibration (CV ECE {cal['methods_compared']['none']['ece']:.3f})")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=8)
fig.text(0.99, 0.01, "Numbers = patients per bin", ha="right", fontsize=7, color="#5a6b80")
fig.tight_layout()
out = ROOT / "reports" / "figures" / "calibration_curve.png"
fig.savefig(out)
print(f"Saved {out.relative_to(ROOT)}")
