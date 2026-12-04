"""
Core functions for the MedSAM prompt-robustness experiment (SegRap2023, GTVp).

Pure NumPy, no deep-learning dependencies, so everything here can be unit-tested
quickly. The model code lives in run_experiment.py.

Conventions
-----------
* 2D slices are indexed [row, col] = [y, x].
* A box is (x0, y0, x1, y1) in pixel coordinates, inclusive, as SAM/MedSAM expect.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

GTVP_LABEL = 1
ALLOWED_LABEL_VALUES = {0, 1, 2}  # task002: background, GTVp, GTVnd
HU_WINDOW = (-160, 240)            # soft-tissue window (W 400, L 40), as used by MedSAM for CT
MIN_COMPONENT_PIXELS = 20          # ignore stray annotation fragments smaller than this
N_PATIENTS_TOTAL = 120             # SegRap2023 training set; the split is only made from all of them

# Box conditions: (name, kind, fraction). "oracle" = exact ground-truth box.
CONDITIONS = [
    ("oracle", "none", 0.0),
    ("enlarge_10", "enlarge", 0.10),
    ("enlarge_20", "enlarge", 0.20),
    ("enlarge_30", "enlarge", 0.30),
    ("shift_10", "shift", 0.10),
    ("shift_20", "shift", 0.20),
    ("shift_30", "shift", 0.30),
]


# --------------------------------------------------------------------------- checks
def to_gtvp_label(label: np.ndarray) -> np.ndarray:
    """
    Return a label map where 1 = GTVp, accepting the two SegRap2023 formats:
      * task002 one-hot file: values {0, 1, 2} (1 = GTVp, 2 = GTVnd) -> unchanged
      * separate per-structure file GTVp.nii.gz: values {0, 255}     -> 255 becomes 1
    Anything else (e.g. a task001 organ-at-risk file) is refused.
    """
    values = set(np.unique(label).tolist())
    if values <= {0, 255}:
        return (label > 0).astype(np.uint8)
    check_label_values(label)
    return label.astype(np.uint8)


def gtvp_mask(label: np.ndarray) -> np.ndarray:
    """Boolean GTVp mask. Only label 1 counts: GTVnd (label 2, lymph nodes) is excluded."""
    return label == GTVP_LABEL


def check_label_values(label: np.ndarray) -> None:
    """Fail loudly if this is not a task002 GTV label file (e.g. a task001 OAR file)."""
    values = set(np.unique(label).tolist())
    if not values <= ALLOWED_LABEL_VALUES:
        raise ValueError(
            f"Label values {sorted(values)[:10]}... are not a subset of {{0, 1, 2}}. "
            "This is probably a task001 (organs-at-risk) file, not task002 (GTV)."
        )


# --------------------------------------------------------------------------- images
def window_to_rgb(ct_slice: np.ndarray, window=HU_WINDOW) -> np.ndarray:
    """CT slice in HU -> uint8 RGB image (H, W, 3) using a fixed intensity window."""
    lo, hi = window
    w = np.clip(ct_slice, lo, hi)
    w = ((w - lo) / (hi - lo) * 255.0).round().astype(np.uint8)
    return np.stack([w, w, w], axis=-1)


def remove_small_components(mask: np.ndarray, min_pixels: int = MIN_COMPONENT_PIXELS) -> np.ndarray:
    """Drop connected components (8-connectivity) smaller than min_pixels."""
    from scipy import ndimage

    lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    if n == 0:
        return mask.astype(bool)
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    keep = np.isin(lab, np.nonzero(sizes >= min_pixels)[0] + 1)
    return keep


# --------------------------------------------------------------------------- boxes
def box_from_mask(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """Tight box (x0, y0, x1, y1) around all True pixels, or None if empty."""
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    return float(cols.min()), float(rows.min()), float(cols.max()), float(rows.max())


def clip_box(box, shape) -> tuple[float, float, float, float]:
    h, w = shape
    x0, y0, x1, y1 = box
    x0, x1 = np.clip([x0, x1], 0, w - 1)
    y0, y1 = np.clip([y0, y1], 0, h - 1)
    return float(x0), float(y0), float(x1), float(y1)


def patient_shift_angle(patient_id: str, seed: int = 42) -> float:
    """
    One random shift direction (radians) per patient, reused on all its slices.
    A clinician who draws the box off tends to do so consistently; a new direction
    on every slice would also let errors partly average out in the 3D Dice.
    """
    pnum = int(patient_id.split("_")[-1])
    return float(np.random.default_rng([seed, pnum]).uniform(0, 2 * np.pi))


def perturb_box(box, kind: str, fraction: float, shape, angle: float = 0.0):
    """
    enlarge: width and height grow by `fraction` (e.g. 0.2 = 20% larger), centered.
    shift:   box keeps its size; its center moves by `fraction` of the box size
             in direction `angle` (radians; use patient_shift_angle).
    none:    box unchanged.
    The result is clipped to the image.
    """
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if kind == "none" or fraction == 0:
        out = box
    elif kind == "enlarge":
        dx, dy = fraction * bw / 2, fraction * bh / 2
        out = (x0 - dx, y0 - dy, x1 + dx, y1 + dy)
    elif kind == "shift":
        dx, dy = fraction * bw * np.cos(angle), fraction * bh * np.sin(angle)
        out = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
    else:
        raise ValueError(f"Unknown perturbation kind: {kind}")
    return clip_box(out, shape)


def box_to_mask(box, shape) -> np.ndarray:
    """Filled box as a boolean mask (the prompt-only control)."""
    m = np.zeros(shape, bool)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    m[y0 : y1 + 1, x0 : x1 + 1] = True
    return m


def ellipse_in_box(box, shape) -> np.ndarray:
    """
    Largest axis-aligned ellipse that fits inside the box (the harder prompt-only
    control: a tumor is roughly round, so a filled rectangle wrongly fills the corners).
    """
    m = np.zeros(shape, bool)
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = (x1 - x0 + 1) / 2, (y1 - y0 + 1) / 2
    ys = np.arange(int(np.floor(y0)), int(np.ceil(y1)) + 1)
    xs = np.arange(int(np.floor(x0)), int(np.ceil(x1)) + 1)
    ys, xs = ys[(ys >= 0) & (ys < shape[0])], xs[(xs >= 0) & (xs < shape[1])]
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    inside = ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 <= 1.0
    m[yy[inside], xx[inside]] = True
    return m


# --------------------------------------------------------------------------- metrics
def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice coefficient. Both empty -> 1.0."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    denom = pred.sum() + gt.sum()
    return 1.0 if denom == 0 else float(2.0 * np.logical_and(pred, gt).sum() / denom)


def overlap_counts(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int]:
    """(intersection, |pred|, |gt|) — summed over slices these give the 3D Dice."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    return int(np.logical_and(pred, gt).sum()), int(pred.sum()), int(gt.sum())


def dice_from_counts(counts) -> float:
    """3D Dice from summed (intersection, |pred|, |gt|); NaN if both are empty."""
    i, p, g = counts
    return float(2 * i / (p + g)) if p + g else float("nan")


# --------------------------------------------------------------------------- statistics
def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values for multiple testing. NaN values are ignored and kept."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return out
    vals = p[ok]
    order = np.argsort(vals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * vals[i])
        adj[i] = min(running, 1.0)
    out[ok] = adj
    return out


# --------------------------------------------------------------------------- splits
def make_patient_split(patient_ids, n_dev: int = 20, seed: int = 42) -> dict:
    """Patient-level split: a small dev set for checking the pipeline, the rest is test."""
    ids = sorted(patient_ids)
    random.Random(seed).shuffle(ids)
    return {"seed": seed, "dev": sorted(ids[:n_dev]), "test": sorted(ids[n_dev:])}


def load_or_create_split(path: Path, patient_ids, n_dev: int = 20, seed: int = 42,
                         n_expected: int | None = N_PATIENTS_TOTAL) -> dict:
    """
    Load the saved split, or create it once from ALL patients.

    The split is committed to the repository (results/split.json), so everyone uses the
    same patients. It is never created from a partial download: that would give a
    different split depending on which files happen to be on someone's computer.
    """
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    ids = sorted(patient_ids)
    if n_expected is not None and len(ids) != n_expected:
        raise ValueError(
            f"No split file at {path}, and only {len(ids)} of {n_expected} patients were found. "
            "Use the split.json from the repository, or download all patients first."
        )
    split = make_patient_split(ids, n_dev=n_dev, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2))
    return split
