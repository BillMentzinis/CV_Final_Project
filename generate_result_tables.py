"""
Generate PNG table images from evaluation report text files.

Scans evaluation_results/ subfolders for evaluation_report.txt files
and renders each as a clean table PNG.

Usage:
    python generate_result_tables.py
"""

import re
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


EVAL_DIR = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\evaluation_results")


def parse_report(report_path):
    """Parse an evaluation_report.txt into structured data."""
    text = report_path.read_text()

    info = {}

    # Extract header info
    m = re.search(r"Model:\s*(.+)", text)
    if m:
        info["model"] = m.group(1).strip()

    m = re.search(r"Modality:\s*(.+)", text)
    if m:
        info["modality"] = m.group(1).strip()

    m = re.search(r"Fusion Type:\s*(.+)", text)
    if m:
        info["fusion_type"] = m.group(1).strip()

    # Extract overall metrics
    overall = {}
    for key, pattern in [
        ("mAP@0.5", r"mAP@0\.5:\s+([\d.]+)"),
        ("mAP@0.5:0.95", r"mAP@0\.5:0\.95:\s+([\d.]+)"),
        ("Precision", r"Precision:\s+([\d.]+)"),
        ("Recall", r"Recall:\s+([\d.]+)"),
    ]:
        m = re.search(pattern, text)
        if m:
            overall[key] = float(m.group(1))
    info["overall"] = overall

    # Extract latency
    latency = {}
    for key, pattern in [
        ("Mean (ms)", r"Mean:\s+([\d.]+)\s*ms"),
        ("FPS", r"FPS:\s+([\d.]+)"),
    ]:
        m = re.search(pattern, text)
        if m:
            latency[key] = float(m.group(1))
    info["latency"] = latency

    # Extract per-class metrics
    per_class = []
    class_pattern = re.compile(
        r"^(\w[\w\s]*?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$",
        re.MULTILINE
    )
    for m in class_pattern.finditer(text):
        name = m.group(1).strip()
        if name in ("Class", "----"):
            continue
        per_class.append({
            "class": name,
            "AP50": float(m.group(2)),
            "AP50-95": float(m.group(3)),
            "Precision": float(m.group(4)),
            "Recall": float(m.group(5)),
            "GT": int(m.group(6)),
        })
    info["per_class"] = per_class

    return info


def make_friendly_title(info, folder_name):
    """Create a human-readable title from report info."""
    modality = info.get("modality", "")
    model_path = info.get("model", "")

    # Determine model name
    if "mid_fusion" in model_path.lower() or "mid-level" in modality.lower():
        model_name = "Mid-Fusion (MLP)"
    elif "fusion_ultralytics" in model_path.lower() or "4-channel" in modality:
        model_name = "Early Fusion (4ch)"
    elif "ir_scratch" in model_path.lower():
        model_name = "IR Baseline"
    elif "rgb_scratch" in model_path.lower():
        model_name = "RGB Baseline"
    else:
        model_name = model_path.split("\\")[-3] if "\\" in model_path else folder_name

    # Determine dataset
    mod_upper = modality.upper()
    if "VAL_DAY_IR" in mod_upper:
        dataset = "Day (IR images)"
    elif "VAL_NIGHT_IR" in mod_upper:
        dataset = "Night (IR images)"
    elif "VAL_DAY" in mod_upper:
        dataset = "Day (RGB images)"
    elif "VAL_NIGHT" in mod_upper:
        dataset = "Night (RGB images)"
    elif "RGB" == mod_upper:
        dataset = "Full Val (RGB)"
    elif "IR" == mod_upper:
        dataset = "Full Val (IR)"
    elif "fusion" in modality.lower() and "mid" in modality.lower():
        # Check folder name for day/night
        if "201500" in folder_name:
            dataset = "Day (RGB+IR)"
        elif "201535" in folder_name:
            dataset = "Night (RGB+IR)"
        elif "112049" in folder_name:
            dataset = "Full Val (RGB+IR)"
        else:
            dataset = "Full Val (RGB+IR)"
    elif "fusion" in modality.lower():
        if "201315" in folder_name:
            dataset = "Day (RGB+IR)"
        elif "201418" in folder_name:
            dataset = "Night (RGB+IR)"
        else:
            dataset = "Full Val (RGB+IR)"
    else:
        dataset = modality

    return f"{model_name} -- {dataset}"


def render_table_png(info, title, output_path):
    """Render evaluation results as a clean PNG table."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 7),
                              gridspec_kw={'height_ratios': [1.2, 0.8, 2.5]})
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)

    for ax in axes:
        ax.axis('off')

    # --- Overall metrics table ---
    overall = info["overall"]
    col_labels = list(overall.keys())
    cell_values = [[f"{v:.4f}" for v in overall.values()]]

    table1 = axes[0].table(
        cellText=cell_values,
        colLabels=col_labels,
        loc='center',
        cellLoc='center',
    )
    table1.auto_set_font_size(False)
    table1.set_fontsize(11)
    table1.scale(1.0, 1.6)

    # Style header
    for j in range(len(col_labels)):
        table1[0, j].set_facecolor('#4472C4')
        table1[0, j].set_text_props(color='white', fontweight='bold')
        table1[1, j].set_facecolor('#D6E4F0')

    axes[0].set_title('Overall Metrics', fontsize=11, fontweight='bold', pad=8)

    # --- Latency table ---
    latency = info["latency"]
    if latency:
        lat_labels = list(latency.keys())
        lat_values = [[f"{v:.2f}" if k != "FPS" else f"{v:.1f}"
                       for k, v in latency.items()]]
        table2 = axes[1].table(
            cellText=lat_values,
            colLabels=lat_labels,
            loc='center',
            cellLoc='center',
        )
        table2.auto_set_font_size(False)
        table2.set_fontsize(11)
        table2.scale(0.5, 1.6)
        for j in range(len(lat_labels)):
            table2[0, j].set_facecolor('#4472C4')
            table2[0, j].set_text_props(color='white', fontweight='bold')
            table2[1, j].set_facecolor('#D6E4F0')
        axes[1].set_title('Inference Latency', fontsize=11, fontweight='bold', pad=8)

    # --- Per-class metrics table ---
    per_class = info["per_class"]
    if per_class:
        pc_col_labels = ['Class', 'AP@0.5', 'AP@0.5:0.95', 'Precision', 'Recall', 'GT']
        pc_rows = []
        for c in per_class:
            pc_rows.append([
                c["class"],
                f"{c['AP50']:.4f}",
                f"{c['AP50-95']:.4f}",
                f"{c['Precision']:.4f}",
                f"{c['Recall']:.4f}",
                str(c["GT"]),
            ])

        table3 = axes[2].table(
            cellText=pc_rows,
            colLabels=pc_col_labels,
            loc='center',
            cellLoc='center',
        )
        table3.auto_set_font_size(False)
        table3.set_fontsize(10)
        table3.scale(1.0, 1.5)

        # Style header
        for j in range(len(pc_col_labels)):
            table3[0, j].set_facecolor('#4472C4')
            table3[0, j].set_text_props(color='white', fontweight='bold')

        # Alternate row colors
        for i in range(len(pc_rows)):
            color = '#D6E4F0' if i % 2 == 0 else '#FFFFFF'
            for j in range(len(pc_col_labels)):
                table3[i + 1, j].set_facecolor(color)

        axes[2].set_title('Per-Class Metrics', fontsize=11, fontweight='bold', pad=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    if not EVAL_DIR.exists():
        print(f"Evaluation directory not found: {EVAL_DIR}")
        return

    folders = sorted([d for d in EVAL_DIR.iterdir() if d.is_dir()])
    print(f"Found {len(folders)} evaluation folders")

    for folder in folders:
        report = folder / "evaluation_report.txt"
        if not report.exists():
            print(f"  SKIP (no report): {folder.name}")
            continue

        info = parse_report(report)
        title = make_friendly_title(info, folder.name)
        output_path = folder / "results_table.png"

        render_table_png(info, title, output_path)
        print(f"  Saved: {output_path.name}  ({title})")

    print(f"\nDone. Generated table PNGs in {len(folders)} folders.")


if __name__ == "__main__":
    main()
