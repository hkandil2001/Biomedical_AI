"""
Check that the Hugging Face port used in run_experiment.py gives the same masks as the
official MedSAM code (bowang-lab/MedSAM, MedSAM_Inference.py), on the same slices and boxes.

Setup (e.g. on Colab):
    pip install git+https://github.com/facebookresearch/segment-anything.git scikit-image
    # download medsam_vit_b.pth via the link in https://github.com/bowang-lab/MedSAM (README)

Run:
    python compare_official_medsam.py --ct-root data/images --label-root data/task002 \
        --checkpoint medsam_vit_b.pth

Outputs (in results/):
    official_check.csv   one row per patient x slice x condition: pixel counts, Dice of each
                         implementation against the ground truth, and Dice between the two
    official_check.png   oracle-box masks of both implementations on each checked slice

Interpretation: if the two implementations agree (Dice between them close to 1), the port is
faithful and the under-segmentation seen with tight boxes is MedSAM's own behaviour.
If they differ, the pipeline must be fixed and the experiment rerun.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from skimage import transform

import pipeline as P
import run_experiment as R

CHECK_CONDITIONS = ["oracle", "enlarge_20", "shift_20"]


def load_official(checkpoint: Path, device):
    from segment_anything import sam_model_registry

    model = sam_model_registry["vit_b"]()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def official_predict(model, rgb: np.ndarray, boxes, device):
    """Same steps as MedSAM_Inference.py: resize to 1024, min-max to [0, 1], box scaled to 1024."""
    H, W, _ = rgb.shape
    img = transform.resize(rgb, (1024, 1024), order=3, preserve_range=True,
                           anti_aliasing=True).astype(np.uint8)
    img = (img - img.min()) / np.clip(img.max() - img.min(), 1e-8, None)
    x = torch.tensor(img).float().permute(2, 0, 1)[None].to(device)
    emb = model.image_encoder(x)
    box = torch.as_tensor(np.array(boxes, float) / np.array([W, H, W, H]) * 1024,
                          dtype=torch.float, device=device)[:, None, :]
    masks = []
    for i in range(len(boxes)):
        sparse, dense = model.prompt_encoder(points=None, boxes=box[i : i + 1], masks=None)
        logits, _ = model.mask_decoder(
            image_embeddings=emb, image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=False)
        prob = F.interpolate(torch.sigmoid(logits), size=(H, W), mode="bilinear", align_corners=False)
        masks.append(prob[0, 0].cpu().numpy() > 0.5)
    return np.stack(masks), x


def pick_slices(gtvp: np.ndarray) -> list[int]:
    """The slice with the largest GTVp area and the middle GTVp slice."""
    area = gtvp.sum(axis=(0, 1))
    z = np.nonzero(area)[0]
    return sorted({int(np.argmax(area)), int(z[len(z) // 2])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ct-root", type=Path, required=True)
    ap.add_argument("--label-root", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True, help="official medsam_vit_b.pth")
    ap.add_argument("--ct-name", default="image_contrast.nii.gz")
    ap.add_argument("--n-patients", type=int, default=3, help="taken from the dev set")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    patients = R.find_patients(args.ct_root, args.label_root, args.ct_name)
    split = P.load_or_create_split(args.out_dir / "split.json", patients.keys(), seed=args.seed)
    ids = [p for p in split["dev"] if p in patients][: args.n_patients]
    if not ids:
        raise SystemExit("No dev patients found in the data folders.")

    hf_model, processor = R.load_model(device)
    official = load_official(args.checkpoint, device)

    ip = processor.image_processor
    print("Hugging Face preprocessing:",
          {k: getattr(ip, k, None) for k in ("do_rescale", "rescale_factor", "do_normalize",
                                              "image_mean", "image_std", "do_pad")})

    cond = {c[0]: c for c in P.CONDITIONS}
    rows, panels = [], []
    for pid in ids:
        ct, lab = R.load_patient(*patients[pid])
        gtvp = P.gtvp_mask(lab)
        angle = P.patient_shift_angle(pid, args.seed)
        for z in pick_slices(gtvp):
            gt2d = gtvp[:, :, z].T
            box = P.box_from_mask(P.remove_small_components(gt2d))
            if box is None:
                continue
            boxes = [P.perturb_box(box, cond[n][1], cond[n][2], gt2d.shape, angle) for n in CHECK_CONDITIONS]
            rgb = P.window_to_rgb(ct[:, :, z].T)

            hf = R.predict_all_boxes(hf_model, processor, rgb, boxes, device)
            off, off_input = official_predict(official, rgb, boxes, device)

            # compare what each implementation feeds into the image encoder
            hf_input = processor(rgb, return_tensors="pt")["pixel_values"]
            print(f"{pid} z={z}: encoder input range  HF [{hf_input.min():.2f}, {hf_input.max():.2f}]"
                  f"  official [{off_input.min():.2f}, {off_input.max():.2f}]")

            for name, b, m_hf, m_off in zip(CHECK_CONDITIONS, boxes, hf, off):
                rows.append({
                    "patient": pid, "z": z, "condition": name, "gt_pixels": int(gt2d.sum()),
                    "hf_pixels": int(m_hf.sum()), "official_pixels": int(m_off.sum()),
                    "dice_hf_gt": round(P.dice(m_hf, gt2d), 4),
                    "dice_official_gt": round(P.dice(m_off, gt2d), 4),
                    "dice_hf_vs_official": round(P.dice(m_hf, m_off), 4),
                })
            panels.append((pid, z, rgb, gt2d, boxes[0], hf[0], off[0]))

    if not rows:
        raise SystemExit("None of the checked slices had a usable box (only fragments < "
                         f"{P.MIN_COMPONENT_PIXELS} pixels). Try more patients with --n-patients.")

    out_csv = args.out_dir / "official_check.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    agree = np.array([r["dice_hf_vs_official"] for r in rows])
    ratio_hf = np.median([r["hf_pixels"] / r["gt_pixels"] for r in rows if r["condition"] == "oracle"])
    ratio_off = np.median([r["official_pixels"] / r["gt_pixels"] for r in rows if r["condition"] == "oracle"])
    print(f"\n{len(rows)} comparisons. Dice HF vs official: median {np.median(agree):.3f}, "
          f"min {agree.min():.3f}")
    print(f"Oracle box, predicted / true pixels: HF {ratio_hf:.2f}, official {ratio_off:.2f}")
    if agree.min() >= 0.95:
        print("VERDICT: the port matches the official MedSAM. The results can be trusted on this point.")
    else:
        print("VERDICT: the implementations differ. Find the cause before using the results.")

    fig, axes = plt.subplots(len(panels), 2, figsize=(8, 4 * len(panels)), squeeze=False)
    for row, (pid, z, rgb, gt2d, b, m_hf, m_off) in zip(axes, panels):
        x0, y0, x1, y1 = b
        for ax, m, title in zip(row, (m_hf, m_off), ("Hugging Face port", "Official MedSAM")):
            ax.imshow(rgb)
            ax.contour(gt2d, levels=[0.5], colors="red", linewidths=1)
            ax.contour(m, levels=[0.5], colors="yellow", linewidths=1)
            ax.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1,
                                       fill=False, color="blue"))
            pad = 40
            ax.set_xlim(x0 - pad, x1 + pad)
            ax.set_ylim(y1 + pad, y0 - pad)
            ax.set_title(f"{title}\n{pid}, z={z}, Dice vs GT {P.dice(m, gt2d):.2f}", fontsize=9)
            ax.axis("off")
    fig.suptitle("Oracle box. Red: ground truth, yellow: prediction, blue: box", fontsize=10)
    fig.tight_layout()
    out_png = args.out_dir / "official_check.png"
    fig.savefig(out_png, dpi=150)
    print(f"Saved {out_csv} and {out_png}")


if __name__ == "__main__":
    main()
