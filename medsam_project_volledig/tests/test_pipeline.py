"""Unit tests for pipeline.py. Run with:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline as P  # noqa: E402


def square_mask(shape=(100, 100), y=(20, 40), x=(30, 60)):
    m = np.zeros(shape, bool)
    m[y[0] : y[1], x[0] : x[1]] = True
    return m


# ---------------------------------------------------------------- label check
def test_label_check_accepts_task002():
    P.check_label_values(np.array([0, 1, 2, 0], np.uint8))


def test_label_check_rejects_task001():
    with pytest.raises(ValueError, match="task001"):
        P.check_label_values(np.arange(55, dtype=np.uint8))


def test_binary_255_mask_becomes_gtvp_label():
    lab = P.to_gtvp_label(np.array([0, 255, 255, 0], np.uint8))
    assert lab.tolist() == [0, 1, 1, 0]


def test_task002_label_is_unchanged():
    lab = np.array([0, 1, 2, 0], np.uint8)
    assert P.to_gtvp_label(lab).tolist() == [0, 1, 2, 0]


def test_to_gtvp_label_still_rejects_task001():
    with pytest.raises(ValueError, match="task001"):
        P.to_gtvp_label(np.arange(55, dtype=np.uint8))


def test_gtvnd_is_not_counted_as_tumour():
    # task002: 1 = GTVp (primary tumour), 2 = GTVnd (lymph nodes) -> only 1 is the target
    lab = np.array([0, 1, 2, 2, 1], np.uint8)
    assert P.gtvp_mask(lab).tolist() == [False, True, False, False, True]


def test_gtvp_mask_of_binary_255_file():
    lab = P.to_gtvp_label(np.array([0, 255, 0], np.uint8))
    assert P.gtvp_mask(lab).tolist() == [False, True, False]


# ---------------------------------------------------------------- Dice
def test_dice_hand_computed():
    a = np.zeros((4, 4), bool); a[0, :] = True        # 4 pixels
    b = np.zeros((4, 4), bool); b[0, :2] = True       # 2 pixels, both overlap
    assert P.dice(a, b) == pytest.approx(2 * 2 / (4 + 2))


def test_dice_edge_cases():
    m = square_mask()
    assert P.dice(m, m) == 1.0
    assert P.dice(m, np.zeros_like(m)) == 0.0
    assert P.dice(np.zeros_like(m), np.zeros_like(m)) == 1.0


def test_overlap_counts_sum_to_3d_dice():
    a, b = square_mask(), square_mask(x=(40, 70))
    i, p, g = P.overlap_counts(a, b)
    assert 2 * i / (p + g) == pytest.approx(P.dice(a, b))


def test_summed_slice_counts_equal_stacked_3d_dice():
    # two slices, summed counts must give the same Dice as the stacked 3D masks
    pred = np.stack([square_mask(), square_mask(x=(35, 65))])
    gt = np.stack([square_mask(x=(40, 70)), square_mask()])
    total = np.sum([P.overlap_counts(pred[k], gt[k]) for k in range(2)], axis=0)
    assert P.dice_from_counts(total) == pytest.approx(P.dice(pred, gt))


def test_slice_without_box_still_counts_its_tumour_pixels():
    # a slice with only a small fragment gets no box and no prediction: its tumour
    # pixels are added as missed (0, 0, g), which must lower the 3D Dice
    perfect = P.overlap_counts(square_mask(), square_mask())          # Dice 1 on slice 1
    fragment = np.zeros((100, 100), bool); fragment[5:8, 5:8] = True  # 9 pixels on slice 2
    assert P.box_from_mask(P.remove_small_components(fragment)) is None
    total = np.add(perfect, (0, 0, int(fragment.sum())))
    i, p, g = perfect
    assert P.dice_from_counts(total) == pytest.approx(2 * i / (p + g + 9))
    assert P.dice_from_counts(total) < 1.0


def test_dice_from_counts_empty_is_nan():
    assert np.isnan(P.dice_from_counts((0, 0, 0)))


# ---------------------------------------------------------------- boxes
def test_box_from_mask_is_tight_and_inclusive():
    assert P.box_from_mask(square_mask()) == (30, 20, 59, 39)
    assert P.box_from_mask(np.zeros((5, 5), bool)) is None


def test_box_only_control_of_a_rectangle_is_perfect():
    m = square_mask()
    assert P.dice(P.box_to_mask(P.box_from_mask(m), m.shape), m) == 1.0


def test_enlarge_grows_box_by_fraction_and_keeps_center():
    box = (30.0, 20.0, 59.0, 39.0)                    # 30 x 20 pixels
    out = P.perturb_box(box, "enlarge", 0.2, (100, 100))
    w, h = out[2] - out[0] + 1, out[3] - out[1] + 1
    assert w == pytest.approx(30 * 1.2) and h == pytest.approx(20 * 1.2)
    assert (out[0] + out[2]) / 2 == pytest.approx((box[0] + box[2]) / 2)


def test_shift_keeps_size_and_moves_center_by_fraction():
    box = (30.0, 20.0, 59.0, 39.0)
    out = P.perturb_box(box, "shift", 0.1, (100, 100), angle=0.7)
    assert out[2] - out[0] == pytest.approx(box[2] - box[0])
    dx = ((out[0] + out[2]) - (box[0] + box[2])) / 2 / 30
    dy = ((out[1] + out[3]) - (box[1] + box[3])) / 2 / 20
    assert np.hypot(dx, dy) == pytest.approx(0.1)
    assert np.arctan2(dy, dx) == pytest.approx(0.7)


def test_shift_direction_is_one_per_patient():
    a = P.patient_shift_angle("segrap_0001", seed=42)
    assert a == P.patient_shift_angle("segrap_0001", seed=42)          # reproducible
    assert a != P.patient_shift_angle("segrap_0002", seed=42)          # differs between patients
    assert 0 <= a < 2 * np.pi
    # same angle on two slices with different boxes -> same shift direction
    b1 = P.perturb_box((30.0, 20.0, 59.0, 39.0), "shift", 0.2, (200, 200), a)
    b2 = P.perturb_box((80.0, 90.0, 99.0, 129.0), "shift", 0.2, (200, 200), a)
    d1 = np.arctan2((b1[1] - 20) / 20, (b1[0] - 30) / 30)
    d2 = np.arctan2((b2[1] - 90) / 40, (b2[0] - 80) / 20)
    assert d1 == pytest.approx(d2)


def test_perturbed_box_stays_inside_image():
    box = (0.0, 0.0, 9.0, 9.0)
    out = P.perturb_box(box, "enlarge", 0.3, (10, 10))
    assert out == (0.0, 0.0, 9.0, 9.0)


def test_oracle_condition_leaves_box_unchanged():
    box = (30.0, 20.0, 59.0, 39.0)
    assert P.perturb_box(box, "none", 0.0, (100, 100)) == box


# ---------------------------------------------------------------- ellipse control
def test_ellipse_area_matches_formula_and_stays_in_box():
    box = (100.0, 50.0, 199.0, 109.0)                 # 100 x 60 pixels
    e = P.ellipse_in_box(box, (300, 300))
    assert e.sum() == pytest.approx(np.pi * 50 * 30, rel=0.02)
    assert not (e & ~P.box_to_mask(box, (300, 300))).any()


def test_ellipse_beats_box_on_round_tumor():
    yy, xx = np.mgrid[:100, :100]
    disk = (xx - 50) ** 2 + (yy - 50) ** 2 <= 20 ** 2
    box = P.box_from_mask(disk)
    d_ell = P.dice(P.ellipse_in_box(box, disk.shape), disk)
    d_box = P.dice(P.box_to_mask(box, disk.shape), disk)
    # filled box: hand-computed from pixel counts (box is 41 x 41 pixels around a radius-20 disk)
    assert d_box == pytest.approx(2 * disk.sum() / (41 * 41 + disk.sum()))
    assert d_ell > 0.97 and d_ell > d_box + 0.1


def test_ellipse_clipped_at_image_edge():
    e = P.ellipse_in_box((0.0, 0.0, 9.0, 9.0), (10, 10))
    assert e.shape == (10, 10) and e[5, 5] and not e[0, 0]


# ---------------------------------------------------------------- cleaning
def test_small_fragments_are_removed_before_box():
    m = square_mask()
    m[90, 90] = True                                   # stray 1-pixel fragment
    assert P.box_from_mask(m) != (30, 20, 59, 39)
    assert P.box_from_mask(P.remove_small_components(m)) == (30, 20, 59, 39)


# ---------------------------------------------------------------- windowing
def test_window_to_rgb():
    rgb = P.window_to_rgb(np.array([[-1000.0, -160.0, 40.0, 240.0, 3000.0]]))
    assert rgb.shape == (1, 5, 3) and rgb.dtype == np.uint8
    assert rgb[0, :, 0].tolist() == [0, 0, 128, 255, 255]


# ---------------------------------------------------------------- split
def test_split_is_patient_level_disjoint_and_reproducible(tmp_path):
    ids = [f"segrap_{i:04d}" for i in range(120)]
    s1 = P.load_or_create_split(tmp_path / "split.json", ids, n_dev=20, seed=42)
    s2 = P.load_or_create_split(tmp_path / "split.json", ids)     # reloaded from file
    assert s1 == s2
    assert len(s1["dev"]) == 20 and len(s1["test"]) == 100
    assert not set(s1["dev"]) & set(s1["test"])
    assert set(s1["dev"]) | set(s1["test"]) == set(ids)
    assert P.make_patient_split(ids, seed=42) == s1


def test_split_is_not_created_from_a_partial_download(tmp_path):
    ids = [f"segrap_{i:04d}" for i in range(50)]                     # only 50 of 120 present
    with pytest.raises(ValueError, match="only 50 of 120"):
        P.load_or_create_split(tmp_path / "split.json", ids)
    assert not (tmp_path / "split.json").exists()


def test_saved_split_is_used_even_with_fewer_patients(tmp_path):
    all_ids = [f"segrap_{i:04d}" for i in range(120)]
    saved = P.load_or_create_split(tmp_path / "split.json", all_ids)
    # someone with only 10 patients downloaded gets exactly the same split from the file
    assert P.load_or_create_split(tmp_path / "split.json", all_ids[:10]) == saved


# ---------------------------------------------------------------- statistics
def test_holm_hand_computed():
    # sorted p: 0.01, 0.03, 0.04 (m = 3) -> 3*0.01 = 0.03, 2*0.03 = 0.06, max(0.06, 1*0.04) = 0.06
    adj = P.holm([0.01, 0.04, 0.03, np.nan])
    assert adj[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_holm_never_exceeds_one_and_never_lowers_p():
    p = np.array([0.5, 0.2, 0.9, 0.001])
    adj = P.holm(p)
    assert (adj <= 1.0).all() and (adj >= p).all()


# ---------------------------------------------------------------- volume ratio (make_figure.py)
def test_volume_ratio_sums_over_slices_per_patient():
    import pandas as pd
    import make_figure as F
    slices = pd.DataFrame({
        "patient":   ["p1", "p1", "p2"],
        "condition": ["oracle", "oracle", "oracle"],
        "gt_pixels": [100, 100, 50],
        "pred_pixels": [60, 80, 50],
    })
    vr = F.volume_ratio(slices).set_index("patient")["volume_ratio"]
    assert vr["p1"] == pytest.approx(140 / 200)   # summed over both slices, not averaged
    assert vr["p2"] == pytest.approx(1.0)
