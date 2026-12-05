"""
Main result table, statistics and figure from results/patients_<subset>.csv.

    python make_figure.py --subset test

Outputs (in results/):
  summary_<subset>.csv     median and IQR of 3D Dice per condition, for MedSAM,
                           the filled box and the ellipse control, plus paired
                           Wilcoxon signed-rank tests of MedSAM vs. each control,
                           raw and Holm-corrected for the 14 tests (7 conditions x 2 controls);
                           the number of patients where MedSAM beats the ellipse; and, if
                           slices_<subset>.csv exists, MedSAM's predicted / true tumour volume
  prompt_robustness_<subset>.png
                           left: box enlarged, right: box shifted; median 3D Dice
                           across patients, error bars = interquartile range
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import pipeline as P

METHODS = [("dice3d_model", "MedSAM", "o-"),
           ("dice3d_ellipse", "Ellipse in box (control)", "^--"),
           ("dice3d_box", "Filled box (control)", "s:")]
ORDER = ["oracle", "enlarge_10", "enlarge_20", "enlarge_30", "shift_10", "shift_20", "shift_30"]


def paired_wilcoxon(a: pd.Series, b: pd.Series):
    """Two-sided paired test on per-patient values; NaN if too few non-zero differences."""
    d = (a - b).dropna()
    if (d != 0).sum() < 2:
        return np.nan
    return float(wilcoxon(d, zero_method="wilcox").pvalue)


def volume_ratio(slices: pd.DataFrame) -> pd.DataFrame:
    """
    Per patient and condition: MedSAM's predicted tumour volume divided by the
    ground-truth volume (pixels summed over all slices). < 1 means under-segmentation.
    """
    g = slices.groupby(["condition", "patient"])[["pred_pixels", "gt_pixels"]].sum().reset_index()
    g["volume_ratio"] = g["pred_pixels"] / g["gt_pixels"]
    return g[["condition", "patient", "volume_ratio"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="test")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    df = pd.read_csv(args.out_dir / f"patients_{args.subset}.csv")
    n = df["patient"].nunique()
    slices_file = args.out_dir / f"slices_{args.subset}.csv"
    vr = volume_ratio(pd.read_csv(slices_file)) if slices_file.exists() else None

    rows = []
    for cond in ORDER:
        # one row per patient, so every comparison below is paired by patient
        g = df[df["condition"] == cond].set_index("patient")
        row = {"condition": cond, "n_patients": len(g)}
        for col, label, _ in METHODS:
            q1, med, q3 = g[col].quantile([0.25, 0.5, 0.75])
            row[f"{col}_median"], row[f"{col}_q1"], row[f"{col}_q3"] = round(med, 3), round(q1, 3), round(q3, 3)
        gap = g["dice3d_model"] - g["dice3d_ellipse"]
        row["gap_vs_ellipse_median"] = round(gap.median(), 3)
        row["n_model_beats_ellipse"] = int((gap > 0).sum())
        if vr is not None:
            q1, med, q3 = vr.loc[vr["condition"] == cond, "volume_ratio"].quantile([0.25, 0.5, 0.75])
            row["volume_ratio_median"], row["volume_ratio_q1"], row["volume_ratio_q3"] = (
                round(med, 3), round(q1, 3), round(q3, 3))
        row["p_vs_ellipse"] = paired_wilcoxon(g["dice3d_model"], g["dice3d_ellipse"])
        row["p_vs_box"] = paired_wilcoxon(g["dice3d_model"], g["dice3d_box"])
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("condition")

    # Correct for multiple testing: 7 conditions x 2 controls = 14 tests, corrected together.
    p_cols = ["p_vs_ellipse", "p_vs_box"]
    adjusted = P.holm(summary[p_cols].to_numpy().ravel()).reshape(-1, len(p_cols))
    for j, col in enumerate(p_cols):
        summary[f"{col}_holm"] = adjusted[:, j]
    summary.to_csv(args.out_dir / f"summary_{args.subset}.csv")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(f"{n} patients")
    shown = ["dice3d_model_median", "dice3d_ellipse_median", "dice3d_box_median",
             "gap_vs_ellipse_median", "n_model_beats_ellipse", "p_vs_ellipse_holm", "p_vs_box_holm"]
    if vr is not None:
        shown.insert(5, "volume_ratio_median")
    print(summary[shown])
    if n < 6:
        print("Note: with fewer than 6 patients the Wilcoxon p-values are not meaningful.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    x = [0, 10, 20, 30]
    for ax, kind, title in zip(axes, ["enlarge", "shift"], ["Box enlarged", "Box shifted"]):
        conds = ["oracle"] + [f"{kind}_{p}" for p in (10, 20, 30)]
        for offset, (col, label, style) in zip((-0.8, 0.0, 0.8), METHODS):
            med = summary.loc[conds, f"{col}_median"].to_numpy()
            lo = med - summary.loc[conds, f"{col}_q1"].to_numpy()
            hi = summary.loc[conds, f"{col}_q3"].to_numpy() - med
            ax.errorbar(np.array(x) + offset, med, yerr=[lo, hi], fmt=style, capsize=3, label=label)
        ax.set_xticks(x)
        ax.set_xlabel(f"{title.split()[1].capitalize()} by (% of box size)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"3D Dice per patient\n(median, IQR; n = {n})")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    out = args.out_dir / f"prompt_robustness_{args.subset}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
