"""
Step 2: crop the images.

For every case and every DCE phase it makes three crops:

1. Breast crop  - the breast bounding box that MAMA-MIA gives in the patient info file
                  (does NOT use the expert mask).
2. Tumour crop  - the bounding box of the expert mask plus a margin (MARGIN_MM) on every side.
                  This simulates the box a radiologist would draw around the tumour.
3. Window crop  - a fixed WINDOW_PX x WINDOW_PX window (in-plane) centred on the tumour,
                  all slices. Same size in every case.

All crops are taken from the original image grid, for all phases and for the expert mask,
and are saved as NIfTI with a correct affine (so they keep their position in space).

Output (in miniProject/DATA/crops):
    breast/<CASE>/<CASE>_0000.nii.gz ... <CASE>_mask.nii.gz
    tumour/<CASE>/<CASE>_0000.nii.gz ... <CASE>_mask.nii.gz
    window200/<CASE>/<CASE>_0000.nii.gz ... <CASE>_mask.nii.gz
    crop_boxes.csv            one row per case: boxes, sizes, checks
and a check figure per case in FINAL/results/crop_checks/<CASE>.png

Usage:
    python 02_crop_images.py          the 25 cases
    python 02_crop_images.py test     the test cases (see case_set.py)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from case_set import CASES_CSV, RESULTS, SUFFIX

MARGIN_MM = 10.0                       # margin around the tumour box
WINDOW_PX = 200                        # size of the fixed window around the tumour (in-plane)

HERE = Path(__file__).parent
DATA = HERE.parent / "DATA"
CROPS = DATA / "crops"
CHECKS = RESULTS / "crop_checks"


def breast_box(info, shape):
    """Breast box from the patient info file, as a tuple of slices.
    The JSON calls the axes z, y, x; in the nibabel array they are axes 0, 1, 2
    (checked: the expert mask lies inside this box in every case)."""
    b = info["primary_lesion"]["breast_coordinates"]
    lo = [b["z_min"], b["y_min"], b["x_min"]]
    hi = [b["z_max"], b["y_max"], b["x_max"]]
    return tuple(slice(max(l, 0), min(h + 1, n)) for l, h, n in zip(lo, hi, shape))


def tumour_box(mask, spacing, margin_mm=MARGIN_MM):
    """Bounding box of the expert mask plus margin_mm on every side, clipped to the image."""
    idx = np.argwhere(mask)
    margin = np.ceil(margin_mm / np.asarray(spacing)).astype(int)
    lo = np.maximum(idx.min(axis=0) - margin, 0)
    hi = np.minimum(idx.max(axis=0) + margin + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def window_box(mask, size=WINDOW_PX):
    """Fixed size x size window (in-plane) centred on the tumour, all slices.
    If the window would go past the image border it is shifted back inside,
    so it always holds real image data (every image here is at least 256 x 256)."""
    idx = np.argwhere(mask)
    centre = (idx.min(axis=0) + idx.max(axis=0)) // 2
    box = []
    for ax in (0, 1):
        start = int(np.clip(centre[ax] - size // 2, 0, mask.shape[ax] - size))
        box.append(slice(start, start + size))
    box.append(slice(0, mask.shape[2]))
    return tuple(box)


def as_text(box):
    return " ".join(f"{s.start}:{s.stop}" for s in box)


def save_crop(img, box, path):
    """Crop with nibabel's slicer: keeps the data type and updates the affine."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img.slicer[box], path)


def check_figure(case, post, mask, bbox, tbox, wbox):
    """Slice with the largest tumour area: full image with all boxes, then each crop."""
    k = int(mask.sum(axis=(0, 1)).argmax())
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    def show(ax, img, m, title):
        ax.imshow(img.T, cmap="gray", origin="lower", vmax=np.percentile(img, 99.5))
        ax.contour(m.T, levels=[0.5], colors="lime", origin="lower", linewidths=1)
        ax.set_title(title)
        ax.axis("off")

    show(axes[0], post[:, :, k], mask[:, :, k], f"{case}, slice {k}")
    for box, color in [(bbox, "deepskyblue"), (tbox, "orange"), (wbox, "magenta")]:
        axes[0].add_patch(Rectangle((box[0].start, box[1].start), box[0].stop - box[0].start,
                                    box[1].stop - box[1].start, fill=False, ec=color, lw=1.5))
    show(axes[1], post[bbox][:, :, k - bbox[2].start], mask[bbox][:, :, k - bbox[2].start], "Breast crop")
    show(axes[2], post[tbox][:, :, k - tbox[2].start], mask[tbox][:, :, k - tbox[2].start], "Tumour crop")
    show(axes[3], post[wbox][:, :, k], mask[wbox][:, :, k], f"{WINDOW_PX}x{WINDOW_PX} window")
    fig.text(0.5, 0.02, f"blue = breast box, orange = tumour box, magenta = {WINDOW_PX}x{WINDOW_PX} window, "
             "green = expert mask", ha="center")
    CHECKS.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHECKS / f"{case}.png", dpi=90, bbox_inches="tight")
    plt.close(fig)


def main():
    cases = pd.read_csv(CASES_CSV)["patient_id"].tolist()
    rows = []
    for case in cases:
        phase_files = sorted((DATA / "images" / case).glob(f"{case}_*.nii.gz"))
        mask_img = nib.load(DATA / "segmentations" / "expert" / f"{case}.nii.gz")
        mask = mask_img.get_fdata() > 0.5
        spacing = mask_img.header.get_zooms()[:3]
        info = json.loads((DATA / "patient_info_files" / f"{case}.json").read_text())

        phases = [nib.load(f) for f in phase_files]
        same_grid = all(p.shape == mask.shape and np.allclose(p.affine, mask_img.affine, atol=1e-3)
                        for p in phases)
        if not same_grid:
            print(f"{case}: SKIPPED, the phases and the mask are not on the same grid")
            continue

        bbox = breast_box(info, mask.shape)
        tbox = tumour_box(mask, spacing)
        wbox = window_box(mask)

        for name, box in [("breast", bbox), ("tumour", tbox), (f"window{WINDOW_PX}", wbox)]:
            for f, img in zip(phase_files, phases):
                save_crop(img, box, CROPS / name / case / f.name)
            save_crop(mask_img, box, CROPS / name / case / f"{case}_mask.nii.gz")

        check_figure(case, phases[1].get_fdata(), mask, bbox, tbox, wbox)

        rows.append({
            "case": case,
            "dataset": info["imaging_data"]["dataset"],
            "n_phases": len(phases),
            "image_shape": "x".join(map(str, mask.shape)),
            "spacing_mm": " ".join(f"{s:.2f}" for s in spacing),
            "breast_box": as_text(bbox),
            "breast_shape": "x".join(str(s.stop - s.start) for s in bbox),
            "tumour_box": as_text(tbox),
            "tumour_shape": "x".join(str(s.stop - s.start) for s in tbox),
            "window_box": as_text(wbox),
            "window_shape": "x".join(str(s.stop - s.start) for s in wbox),
            "window_mm": "x".join(f"{(s.stop - s.start) * sp:.0f}" for s, sp in zip(wbox[:2], spacing[:2])),
            "tumour_voxels": int(mask.sum()),
            "mask_inside_breast_crop": bool(mask[bbox].sum() == mask.sum()),
            "mask_inside_tumour_crop": bool(mask[tbox].sum() == mask.sum()),
            "mask_inside_window_crop": bool(mask[wbox].sum() == mask.sum()),
        })
        print(f"{case}: {len(phases)} phases | breast {rows[-1]['breast_shape']} | tumour {rows[-1]['tumour_shape']}"
              f" | window {rows[-1]['window_shape']} ({rows[-1]['window_mm']} mm)")

    table = pd.DataFrame(rows)
    table.to_csv(CROPS / f"crop_boxes{SUFFIX}.csv", index=False)
    print(f"\n{len(table)} cases cropped. Mask fully inside the breast crop: "
          f"{table['mask_inside_breast_crop'].sum()}/{len(table)}, tumour crop: "
          f"{table['mask_inside_tumour_crop'].sum()}/{len(table)}, window: "
          f"{table['mask_inside_window_crop'].sum()}/{len(table)}")


if __name__ == "__main__":
    main()
