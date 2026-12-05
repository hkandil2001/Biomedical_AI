# Does MedSAM do more than follow the box?

Prompt-robustness study of MedSAM for primary nasopharyngeal tumour (GTVp)
segmentation on contrast-enhanced CT (SegRap2023).

Group 4: Mokhtar Ba Wahal, Hiba Kandil, Noah Luyckx, Federico Pattano, Naufal Tempelers.
Course: Biomedical AI, University of Antwerp. Report: [add link or file name].

**Question.** Does MedSAM segment the tumour beyond what the box prompt already provides,
and how quickly does that added value disappear when the box is less precise?

MedSAM is a 2D model: each 3D CT is segmented slice by slice, with one box prompt
per slice, and results are aggregated per patient (3D Dice).

## Conditions
| Condition | Box prompt |
|---|---|
| `oracle` | exact box around the ground-truth GTVp on that slice |
| `enlarge_10/20/30` | box 10/20/30% wider and taller, same centre |
| `shift_10/20/30` | same size, centre moved 10/20/30% of box size in one random direction **per patient** (same direction on all its slices, seeded) |

For every condition we also score two **prompt-only controls**, which use nothing but the box:
- the **filled box** (rectangle);
- the **ellipse** that fits inside the box. This is the harder control: tumours are often
  roughly round, so the rectangle wrongly fills the corners and gets worse automatically as the box grows.

The key quantity is the gap between MedSAM and the ellipse control, reported as median and
interquartile range across patients, with a paired Wilcoxon signed-rank test per condition
(MedSAM vs. each control). The 14 p-values (7 conditions x 2 controls) are Holm-corrected.

## Data
SegRap2023 training set: <https://segrap2023.grand-challenge.org/dataset/>
(zip password on that page). Not included in this repository.
```
data/images/segrap_0001/image_contrast.nii.gz   # from SegRap2023_Training_Set_120cases
data/task002/segrap_0001.nii.gz                 # from SegRap2023_Training_Set_120cases_OneHot_Labels/task002
```
Label values in task002: 0 = background, 1 = GTVp, 2 = GTVnd. Only GTVp (label 1) is used;
GTVnd (lymph nodes) is excluded. The per-patient `GTVp.nii.gz` files (values 0 and 255) are
equivalent and also accepted, so the simplest setup is to copy them:
```bash
for d in data/images/segrap_*/; do p=$(basename "$d"); cp "$d/GTVp.nii.gz" "data/task002/$p.nii.gz"; done
```
The code refuses any label file with other values (e.g. task001 organ-at-risk files, where 1 = brain).

**Model:** MedSAM ViT-B, Hugging Face port `flaviagiammarino/medsam-vit-base`
(original: <https://github.com/bowang-lab/MedSAM>, Apache 2.0). Downloaded automatically.
The version is fixed with `MODEL_REVISION` in `run_experiment.py`. The port uses the same input
scaling as MedSAM (pixel values divided by 255, no ImageNet normalisation). We checked its output
against the official MedSAM demo on [patient / slice]: [result].

## Run
Python 3.12 or newer (required by the pinned numpy and scipy versions). A GPU (e.g. Google Colab T4) is recommended for the full run
(about [X] hours on a T4; about 1–2 min per patient on a laptop CPU).
```bash
pip install -r requirements.txt
python -m pytest -q                                   # unit tests, no data needed

# quick check: 1 patient, 3 slices
python run_experiment.py --ct-root data/images --label-root data/task002 \
    --subset dev --max-patients 1 --max-slices 3

# main result on the 100 held-out test patients, then the figure
python run_experiment.py --ct-root data/images --label-root data/task002 --subset test
python make_figure.py --subset test
```
Or everything at once: `bash run_all.sh`.

## Outputs (`results/`)
- `split.json`: patient-level split (20 dev, 100 test, seed 42). **Part of the repository**, so
  everyone uses the same patients. If it is missing, the code only creates it when all 120
  patients are present, never from a partial download.
- `slices_<subset>.csv`: per patient, slice and condition: pixel counts and Dice for MedSAM, filled box and ellipse.
  Slices without a box are included with `has_box = 0` (0 predicted pixels), so the volume ratio counts their tumour pixels.
- `patients_<subset>.csv`: 3D Dice per patient and condition (MedSAM, filled box, ellipse),
  plus the number of slices with and without a box.
- `summary_<subset>.csv`: median and IQR per condition, median gap vs. ellipse,
  Wilcoxon p-values (raw and Holm-corrected).
- `prompt_robustness_<subset>.png`: main figure.
- `figures/<patient>.png`: visual check from `visualize.py`.

## Visual check
```bash
python visualize.py --ct-root data/images --label-root data/task002 --patient segrap_0001
```
Red: true tumour, blue: box, green dashed: ellipse control, yellow: MedSAM.

## Design choices
- **Slices:** MedSAM is run only on axial slices that contain GTVp in the ground truth.
  Predictions on all other slices are empty (see Limitations).
- **Box:** one box per slice around all GTVp pixels, after removing fragments < 20 pixels
  (8-connectivity). If a slice has several separate tumour parts, one box covers all of them.
- **Slices without a box:** if a slice has only fragments < 20 pixels, it gets no box and no
  prediction, but its tumour pixels still count as missed for MedSAM and both controls.
  So all scores are computed against the full, uncleaned ground truth.
- **Perturbations:** `enlarge` adds `fraction` x width and `fraction` x height, split equally
  over both sides (centre unchanged). `shift` moves the box by `fraction` x width in x and
  `fraction` x height in y, along one angle per patient. Boxes are clipped to the image borders.
- **Shift direction** is drawn once per patient (seed 42), so every run gives the same boxes.
- **Window:** soft-tissue window -160 to 240 HU (W 400, L 40, the CT soft-tissue window used
  by MedSAM), converted to 8-bit RGB. The processor resizes to 1024 x 1024 and rescales the boxes.
- **Threshold:** 0.5 on MedSAM's output probability.
- **Metric:** 3D Dice per patient, computed from intersection and mask sizes summed over all
  slices, which equals the Dice of the stacked 3D prediction.
- **Statistics:** two-sided paired Wilcoxon signed-rank test per condition (paired by patient),
  Holm correction over all 14 tests.

## Limitations
- **Single centre:** no claim about other hospitals, scanners or contouring styles.
- **Simulated boxes:** imperfect boxes are simulated, not drawn by clinicians.
- **Oracle slice selection:** slices are chosen using the ground truth, so MedSAM cannot make
  errors on slices without tumour. This favours MedSAM and both controls equally.
- **Possible training-data overlap:** [state whether SegRap2023 is in MedSAM's training data
  (MedSAM paper, Supplementary Tables 1–4); if it is, results may be optimistic.]
- **Contrast-enhanced CT** only: results may differ on non-contrast CT.

## Results
[Add the main figure and a short table with the median Dice per condition after the full run.]
