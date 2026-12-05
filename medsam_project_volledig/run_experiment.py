"""
Run MedSAM on every GTVp slice of every patient, under 7 box-prompt conditions.

Expected data layout (SegRap2023):
    CT_ROOT/segrap_0001/image_contrast.nii.gz        (from SegRap2023_Training_Set_120cases)
    LABEL_ROOT/segrap_0001.nii.gz  (or .nii)         (from OneHot_Labels/task002)

Quick test on one patient, a few slices:
    python run_experiment.py --ct-root data/images --label-root data/task002 \
        --subset dev --max-patients 1 --max-slices 3

Full run on the held-out test patients:
    python run_experiment.py --ct-root data/images --label-root data/task002 --subset test

Outputs (in --out-dir, default results/):
    split.json           patient-level dev/test split (in the repository; only created
                         when missing AND all 120 patients are present)
    slices_<subset>.csv  one row per patient x slice x condition (has_box = 0: no box, no prediction)
    patients_<subset>.csv  3D Dice per patient x condition (model and box-only)
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from transformers import SamModel, SamProcessor

import pipeline as P

MODEL_ID = "flaviagiammarino/medsam-vit-base"
# Pin the exact model version for reproducibility: copy the commit hash from
# https://huggingface.co/flaviagiammarino/medsam-vit-base/commits/main
# None = latest version (not reproducible if the model page is ever updated).
MODEL_REVISION = "a3cb4c518fc3ae8beaf1af0cd3a43867cfa28335"


def load_model(device):
    model = SamModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(device).eval()
    processor = SamProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    return model, processor


def find_patients(ct_root: Path, label_root: Path, ct_name: str) -> dict:
    """Map patient id -> (ct path, label path) for patients that have both files."""
    found = {}
    for d in sorted(ct_root.iterdir()):
        ct = d / ct_name
        if not ct.exists():
            continue
        for ext in (".nii.gz", ".nii"):
            lab = label_root / f"{d.name}{ext}"
            if lab.exists():
                found[d.name] = (ct, lab)
                break
    return found


def load_patient(ct_path: Path, label_path: Path):
    ct_img, lab_img = nib.load(str(ct_path)), nib.load(str(label_path))
    if ct_img.shape != lab_img.shape:
        raise ValueError(f"Shape mismatch {ct_img.shape} vs {lab_img.shape}")
    if not np.allclose(ct_img.affine, lab_img.affine, atol=1e-3):
        raise ValueError("CT and label have different orientation/affine")
    lab = P.to_gtvp_label(np.asarray(lab_img.dataobj))
    ct = ct_img.get_fdata(dtype=np.float32)  # float32 halves memory vs. float64
    return ct, lab


@torch.no_grad()
def predict_all_boxes(model, processor, rgb, boxes, device):
    """One image-encoder pass, all boxes through the light mask decoder at once."""
    inputs = processor(rgb, input_boxes=[[list(b) for b in boxes]], return_tensors="pt").to(device)
    out = model(**inputs, multimask_output=False)
    probs = processor.image_processor.post_process_masks(
        out.pred_masks.sigmoid().cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
        binarize=False,
    )[0]  # (n_boxes, 1, H, W)
    return probs[:, 0].numpy() > 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ct-root", type=Path, required=True)
    ap.add_argument("--label-root", type=Path, required=True)
    ap.add_argument("--ct-name", default="image_contrast.nii.gz")
    ap.add_argument("--subset", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-patients", type=int, default=None, help="for quick tests")
    ap.add_argument("--max-slices", type=int, default=None, help="per patient, for quick tests")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    patients = find_patients(args.ct_root, args.label_root, args.ct_name)
    if not patients:
        raise SystemExit(
            f"No patients found. Check that {args.ct_root}/<patient>/{args.ct_name} "
            f"and {args.label_root}/<patient>.nii(.gz) exist."
        )
    try:
        split = P.load_or_create_split(args.out_dir / "split.json", patients.keys(), seed=args.seed)
    except ValueError as e:
        raise SystemExit(str(e))
    ids = sorted(patients) if args.subset == "all" else [p for p in split[args.subset] if p in patients]
    if args.max_patients:
        ids = ids[: args.max_patients]
    print(f"{len(patients)} patients found, running {len(ids)} ({args.subset})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(device)
    print(f"MedSAM loaded on {device} (revision: {MODEL_REVISION or 'latest'})")

    names = [c[0] for c in P.CONDITIONS]
    slice_csv = args.out_dir / f"slices_{args.subset}.csv"
    patient_rows = []

    with open(slice_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "z", "condition", "gt_pixels", "pred_pixels",
                    "dice_model", "dice_box", "dice_ellipse", "has_box"])

        for pid in ids:
            t0 = time.time()
            ct, lab = load_patient(*patients[pid])
            gtvp = P.gtvp_mask(lab)                        # label 1 only; GTVnd (2) excluded
            z_slices = np.nonzero(gtvp.any(axis=(0, 1)))[0]
            if args.max_slices:
                z_slices = z_slices[: args.max_slices]

            # running totals per condition for the 3D Dice: [inter, pred, gt]
            tot_model = {n: np.zeros(3, np.int64) for n in names}
            tot_box = {n: np.zeros(3, np.int64) for n in names}
            tot_ell = {n: np.zeros(3, np.int64) for n in names}
            n_used = n_skipped = 0
            angle = P.patient_shift_angle(pid, args.seed)   # same shift direction on every slice

            for z in z_slices:
                gt2d = gtvp[:, :, z].T                     # (rows = y, cols = x)
                box = P.box_from_mask(P.remove_small_components(gt2d))
                if box is None:
                    # Only fragments < MIN_COMPONENT_PIXELS on this slice: no box, so no
                    # prediction. The tumour pixels still count as missed for every method,
                    # so all scores stay against the full, uncleaned ground truth.
                    g = int(gt2d.sum())
                    for name in names:
                        for tot in (tot_model, tot_box, tot_ell):
                            tot[name] += (0, 0, g)
                        # also write the slice, so the volume ratio in make_figure.py
                        # counts these tumour pixels too (prediction = 0 pixels, Dice = 0)
                        w.writerow([pid, int(z), name, g, 0, 0.0, 0.0, 0.0, 0])
                    n_skipped += 1
                    continue
                boxes = [P.perturb_box(box, kind, frac, gt2d.shape, angle)
                         for _, kind, frac in P.CONDITIONS]

                rgb = P.window_to_rgb(ct[:, :, z].T)
                preds = predict_all_boxes(model, processor, rgb, boxes, device)

                for name, b, pred in zip(names, boxes, preds):
                    bmask = P.box_to_mask(b, gt2d.shape)
                    emask = P.ellipse_in_box(b, gt2d.shape)
                    # score against the full (uncleaned) ground truth
                    tot_model[name] += P.overlap_counts(pred, gt2d)
                    tot_box[name] += P.overlap_counts(bmask, gt2d)
                    tot_ell[name] += P.overlap_counts(emask, gt2d)
                    w.writerow([pid, int(z), name, int(gt2d.sum()), int(pred.sum()),
                                round(P.dice(pred, gt2d), 4), round(P.dice(bmask, gt2d), 4),
                                round(P.dice(emask, gt2d), 4), 1])
                n_used += 1

            def dice3d(t):
                return round(P.dice_from_counts(t), 4)

            for name in names:
                patient_rows.append({
                    "patient": pid, "condition": name, "n_slices": n_used,
                    "n_slices_no_box": n_skipped,
                    "dice3d_model": dice3d(tot_model[name]),
                    "dice3d_box": dice3d(tot_box[name]),
                    "dice3d_ellipse": dice3d(tot_ell[name]),
                })
            oracle = next(r for r in patient_rows[-len(names):] if r["condition"] == "oracle")
            print(f"{pid}: {n_used} slices (+{n_skipped} without box), {time.time() - t0:.1f} s, oracle Dice "
                  f"model {oracle['dice3d_model']} / box {oracle['dice3d_box']} "
                  f"/ ellipse {oracle['dice3d_ellipse']}")

    if not patient_rows:
        raise SystemExit("No results: none of the selected patients had GTVp slices.")
    patient_csv = args.out_dir / f"patients_{args.subset}.csv"
    with open(patient_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(patient_rows[0]))
        w.writeheader()
        w.writerows(patient_rows)
    print(f"Saved {slice_csv} and {patient_csv}")


if __name__ == "__main__":
    main()
