"""Generate results.png from results.csv to match Ultralytics standard format."""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter1d

# Load data
csv_path = Path(__file__).parent / "results.csv"
df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

# Define the 2x5 subplot layout matching Ultralytics
plots = [
    # Row 1
    ["train/box_loss", "train/cls_loss", "train/dfl_loss", "metrics/precision(B)", "metrics/recall(B)"],
    # Row 2
    ["val/box_loss", "val/cls_loss", "val/dfl_loss", "metrics/mAP50(B)", "metrics/mAP50-95(B)"],
]

fig, axes = plt.subplots(2, 5, figsize=(12, 6), tight_layout=True)

x = df["epoch"].values

for row_idx, row in enumerate(plots):
    for col_idx, col_name in enumerate(row):
        ax = axes[row_idx, col_idx]
        y = df[col_name].values

        # Smoothed version (same as Ultralytics uses)
        y_smooth = uniform_filter1d(y.astype(float), size=max(1, len(y) // 10))

        ax.plot(x, y, marker=".", markersize=2, linewidth=1, color="#3575d5", label="Results")
        ax.plot(x, y_smooth, linewidth=1, linestyle="--", color="orange", label="Smooth")
        ax.set_title(col_name, fontsize=9)
        ax.set_xlim(x[0], x[-1])

        if row_idx == 0 and col_idx == 0:
            ax.legend(fontsize=6)

plt.savefig(Path(__file__).parent / "results.png", dpi=200)
print("Saved results.png")
