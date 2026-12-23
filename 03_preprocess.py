"""
Step 3: preprocessing of the crops.

For every case and every crop type (breast, tumour, window200):

1. Subtraction    - first post-contrast minus pre-contrast (_0001 - _0000).
                    The tumour takes up contrast, so it gets bright; fat and most of the
                    background stay dark.
2. Normalisation  - intensities between the LOW_PCT and HIGH_PCT percentiles of the crop
                    are mapped to [0, 1]; anything outside is clipped.
3. Gaussian       - Gaussian filter with sigma in millimetres (SIGMA_MM), turned into voxels
                    for each axis using the pixel size, because the slices are thicker
                    than the pixels.

Output (in miniProject/DATA/preprocessed):
    <crop>/<CASE>/<CASE>_prep.nii.gz    the result (float32, same grid and affine as the crop)
    <crop>/<CASE>/<CASE>_mask.nii.gz    copy of the expert mask crop, so each folder is complete
    preprocess_summary.csv              one row per case and crop: sizes, percentiles, CNR
and a check figure per case in FINAL/results/preprocess_checks/<CASE>.png

Usage:
    python 03_preprocess.py          the 25 cases
    python 03_preprocess.py test     the test cases (see case_set.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from case_set import CASES_CSV, RESULTS, SUFFIX

LOW_PCT, HIGH_PCT = 1.0, 99.9          # normalisation percentiles
SIGMA_MM = 1.0                         # Gaussian sigma in mm
CROP_TYPES = ["breast", "tumour", "window200"]

HERE = Path(__file__).parent
DATA = HERE.parent / "DATA"
CROPS = DATA / "crops"
OUT = DATA / "preprocessed"
CHECKS = RESULTS / "preprocess_checks"


def subtraction(pre, post):
    """post - pre, in float so int16 cannot overflow."""
    return post.astype(np.float32) - pre.astype(np.float32)


def normalise(img, low=LOW_PCT, high=HIGH_PCT):
    """Map [low, high] percentiles to [0, 1] and clip."""
    lo, hi = np.percentile(img, [low, high])
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32), lo, hi


def smooth(img, spacing, sigma_mm=SIGMA_MM):
    """Gaussian filter with the same sigma in mm along every axis."""
    sigma_vox = [sigma_mm / s for s in spacing]
    return gaussian_filter(img, sigma=sigma_vox).astype(np.float32), sigma_vox


def cnr(img, mask):
    """Contrast-to-noise ratio: (mean inside tumour - mean outside) / std outside.
    It does not change with offset or scale, so raw and preprocessed images can be compared."""
    inside, outside = img[mask], img[~mask]
    return float((inside.mean() - outside.mean()) / outside.std())


def check_figure(case, pre, post, sub, norm, prep, mask):
    """Window crop, slice with the largest tumour area: every stage side by side."""
    k = int(mask.sum(axis=(0, 1)).argmax())
    panels = [(pre, "Pre-contrast (_0000)"), (post, "1st post-contrast (_0001)"),
              (sub, "Subtraction (post1 - pre)"), (norm, f"Normalised (p{LOW_PCT:g}-p{HIGH_PCT:g})"),
              (prep, f"Gaussian, sigma = {SIGMA_MM:g} mm")]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5))
    for ax, (img, title) in zip(axes, panels):
        s = img[:, :, k]
        vmin, vmax = (0, 1) if img is norm or img is prep else np.percentile(s, [0.5, 99.5])
        ax.imshow(s.T, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
        ax.contour(mask[:, :, k].T, levels=[0.5], colors="lime", origin="lower", linewidths=1)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{case}, 200x200 window, slice {k} (green = expert mask)")
    CHECKS.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHECKS / f"{case}.png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def main():
    cases = pd.read_csv(CASES_CSV)["patient_id"].tolist()
    rows = []
    for case in cases:
        for crop in CROP_TYPES:
            folder = CROPS / crop / case
            pre_img = nib.load(folder / f"{case}_0000.nii.gz")
            post_img = nib.load(folder / f"{case}_0001.nii.gz")
            mask_img = nib.load(folder / f"{case}_mask.nii.gz")
            pre, post = np.asanyarray(pre_img.dataobj), np.asanyarray(post_img.dataobj)
            mask = np.asanyarray(mask_img.dataobj) > 0
            spacing = post_img.header.get_zooms()[:3]

            sub = subtraction(pre, post)
            norm, lo, hi = normalise(sub)
            prep, sigma_vox = smooth(norm, spacing)

            out = OUT / crop / case
            out.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(prep, post_img.affine), out / f"{case}_prep.nii.gz")
            nib.save(mask_img, out / f"{case}_mask.nii.gz")

            if crop == "window200":
                check_figure(case, pre, post, sub, norm, prep, mask)

            cnr_post = cnr(post.astype(np.float32), mask)
            cnr_sub = cnr(sub, mask)
            cnr_prep = cnr(prep, mask)
            rows.append({
                "case": case, "crop": crop,
                "shape": "x".join(map(str, prep.shape)),
                "spacing_mm": " ".join(f"{s:.2f}" for s in spacing),
                "sigma_vox": " ".join(f"{s:.2f}" for s in sigma_vox),
                "sub_p_low": round(float(lo), 1), "sub_p_high": round(float(hi), 1),
                "cnr_post1": round(cnr_post, 2), "cnr_subtraction": round(cnr_sub, 2),
                "cnr_preprocessed": round(cnr_prep, 2),
            })
        r = [x for x in rows if x["case"] == case]
        print(f"{case}: CNR post1 -> preprocessed  "
              + "  ".join(f"{x['crop']} {x['cnr_post1']} -> {x['cnr_preprocessed']}" for x in r))

    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"preprocess_summary{SUFFIX}.csv", index=False)
    print("\nMedian CNR: post1 -> subtraction -> preprocessed (cases where preprocessing beats post1)")
    for crop, g in table.groupby("crop", sort=False):
        better = (g["cnr_preprocessed"] > g["cnr_post1"]).sum()
        print(f"  {crop:10s} {g['cnr_post1'].median():.2f} -> {g['cnr_subtraction'].median():.2f}"
              f" -> {g['cnr_preprocessed'].median():.2f}   ({better}/{len(g)})")


if __name__ == "__main__":
    main()
