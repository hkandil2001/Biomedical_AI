"""
Draw MedSAM's predictions on the CT, so you can check the numbers with your own eyes.

    python visualize.py --ct-root data/images --label-root data/task002 --patient segrap_0001

Saves results/figures/<patient>.png:
  rows    = 3 slices (top of the tumor, the largest slice, bottom of the tumor)
  columns = 3 box conditions (perfect box, 30% larger box, 30% shifted box)
  colors  = red: true tumor | blue: box prompt | green dashed: ellipse control | yellow: MedSAM

It also prints, per panel, the tumor size versus MedSAM's size in pixels,
so you can see whether MedSAM segments too small or too large.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import pipeline as P
from run_experiment import find_patients, load_model, load_patient, predict_all_boxes

SHOW = ["oracle", "enlarge_30", "shift_30"]
TITLES = {"oracle": "Perfect box", "enlarge_30": "Box 30% larger", "shift_30": "Box 30% shifted"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ct-root", type=Path, required=True)
    ap.add_argument("--label-root", type=Path, required=True)
    ap.add_argument("--patient", default="segrap_0001")
    ap.add_argument("--ct-name", default="image_contrast.nii.gz")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = ap.parse_args()

    patients = find_patients(args.ct_root, args.label_root, args.ct_name)
    if args.patient not in patients:
        raise SystemExit(f"{args.patient} not found. Available: {sorted(patients)}")
    ct, lab = load_patient(*patients[args.patient])
    gtvp = P.gtvp_mask(lab)

    # three slices: near the top, the largest, near the bottom of the tumor.
    # Only slices that get a box (not just fragments < MIN_COMPONENT_PIXELS) can be shown.
    z_all = np.array([z for z in np.nonzero(gtvp.any(axis=(0, 1)))[0]
                      if P.box_from_mask(P.remove_small_components(gtvp[:, :, z].T)) is not None])
    if z_all.size == 0:
        raise SystemExit(f"{args.patient} has no slice with a usable box.")
    areas = gtvp.sum(axis=(0, 1))
    # a small tumour can give the same slice twice: show each slice only once
    z_pick = sorted({int(z_all[len(z_all) // 6]), int(z_all[areas[z_all].argmax()]),
                     int(z_all[-1 - len(z_all) // 6])})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(device)

    fig, axes = plt.subplots(len(z_pick), 3, figsize=(12, 4 * len(z_pick)), squeeze=False)
    print(f"{'slice':>5} {'condition':<12} {'tumor px':>9} {'MedSAM px':>10} {'Dice MedSAM':>12}"
          f" {'Dice box':>9} {'Dice ell':>9}")

    for r, z in enumerate(z_pick):
        gt2d = gtvp[:, :, z].T
        box = P.box_from_mask(P.remove_small_components(gt2d))
        # same perturbations as run_experiment.py (one shift direction per patient)
        angle = P.patient_shift_angle(args.patient, args.seed)
        boxes = {name: P.perturb_box(box, kind, frac, gt2d.shape, angle) for name, kind, frac in P.CONDITIONS}
        rgb = P.window_to_rgb(ct[:, :, z].T)
        preds = predict_all_boxes(model, processor, rgb, [boxes[n] for n in SHOW], device)

        # zoom in around the tumor and all boxes
        allb = np.array([boxes[n] for n in SHOW])
        pad = 40
        x0, y0 = int(max(allb[:, 0].min() - pad, 0)), int(max(allb[:, 1].min() - pad, 0))
        x1, y1 = int(allb[:, 2].max() + pad), int(allb[:, 3].max() + pad)

        for c, (name, pred) in enumerate(zip(SHOW, preds)):
            ax = axes[r, c]
            bx0, by0, bx1, by1 = boxes[name]
            d_model = P.dice(pred, gt2d)
            d_box = P.dice(P.box_to_mask(boxes[name], gt2d.shape), gt2d)
            ell = P.ellipse_in_box(boxes[name], gt2d.shape)
            d_ell = P.dice(ell, gt2d)
            ax.imshow(rgb[y0:y1, x0:x1, 0], cmap="gray")
            ax.contour(ell[y0:y1, x0:x1], levels=[0.5], colors="lime", linewidths=1, linestyles="dashed")
            ax.contour(gt2d[y0:y1, x0:x1], levels=[0.5], colors="red", linewidths=2)
            if pred.any():
                ax.contour(pred[y0:y1, x0:x1], levels=[0.5], colors="yellow", linewidths=2)
            # box corners are inclusive pixel indices: draw along the outer pixel edges
            ax.add_patch(plt.Rectangle((bx0 - x0 - 0.5, by0 - y0 - 0.5), bx1 - bx0 + 1, by1 - by0 + 1,
                                       fill=False, edgecolor="deepskyblue", lw=1.5))
            ax.set_title(f"{TITLES[name]}, slice {z}\nDice MedSAM {d_model:.2f} | box {d_box:.2f}"
                         f" | ellipse {d_ell:.2f}", fontsize=10)
            ax.axis("off")
            print(f"{z:>5} {name:<12} {int(gt2d.sum()):>9} {int(pred.sum()):>10} {d_model:>12.3f}"
                  f" {d_box:>9.3f} {d_ell:>9.3f}")

    fig.suptitle(f"{args.patient} - red: true tumor, blue: box prompt, "
                 f"green dashed: ellipse control, yellow: MedSAM", fontsize=13)
    fig.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.patient}.png"
    fig.savefig(out, dpi=120)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
