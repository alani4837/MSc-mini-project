"""
Step 4: segmentation with three classical methods, morphology, metrics and overlays.

Input: the preprocessed crops from step 3 (DATA/preprocessed/<crop>/<CASE>/).

Methods (all in 3D, on the whole crop):
1. Otsu        - one global Otsu threshold on the preprocessed crop.
2. k-means     - k-means with K_CLUSTERS clusters on the voxel intensities; the brightest
                 cluster is the tumour. (With 2 clusters on intensity alone, k-means gives
                 almost the same answer as Otsu, so 3 clusters are used: background,
                 normal enhancing tissue, tumour.)
3. Region      - 3D region growing from one seed point. The seed simulates one click on the
   growing       tumour: the brightest voxel within SEED_RADIUS_MM of the centre of the expert
                 mask's bounding box. The region is every voxel connected to the seed whose
                 value is at least RG_FRACTION x the mean of the 3x3x3 neighbourhood of the
                 seed (only a lower limit, because the tumour is bright).
                 RG_FRACTION = 0.6 was picked from 0.4/0.5/0.6/0.7 on these same 25 cases,
                 so the region growing numbers are a little optimistic. An adaptive version
                 (mean +/- k*std, updated every iteration) was tried first: it either stopped
                 too early or leaked into the whole crop.

Morphology (same for every method): opening, closing, hole filling slice by slice.
Then one connected component is kept: the one at the seed (the same click as region
growing), or the nearest one if the seed is not inside any. So every method gets the
same prompt: the box (crop) plus one click. For comparison, the Dice of the simpler rule
"keep the largest component" (no click) is also saved.

Metrics against the expert mask: Dice, IoU, Precision, Recall.

Output:
    results/metrics.csv            one row per case, crop and method
    results/metrics_summary.csv    median and mean per crop and method
    results/dice_boxplot.png       Dice per method and crop
    results/overlays/<CASE>.png    one figure per case (rows = crops, columns = methods)

Usage:
    python 04_segment.py          the 25 cases
    python 04_segment.py test     the test cases (see case_set.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.filters import threshold_otsu
from sklearn.cluster import KMeans

from case_set import CASES_CSV, RESULTS

K_CLUSTERS = 3                  # k-means clusters; the brightest one is the tumour
KMEANS_SAMPLE = 200_000         # voxels used to fit k-means (fitting on millions is slow)
SEED_RADIUS_MM = 5.0            # the seed is the brightest voxel this close to the click
RG_FRACTION = 0.6               # region growing: keep voxels >= RG_FRACTION x seed value
CROP_TYPES = ["breast", "tumour", "window200"]
METHODS = ["Otsu", "k-means", "Region growing"]
COLOURS = {"Otsu": "#257de0", "k-means": "#f47230", "Region growing": "#00b894"}

HERE = Path(__file__).parent
DATA = HERE.parent / "DATA"
PREP = DATA / "preprocessed"
OVERLAYS = RESULTS / "overlays"
BALL = ndimage.generate_binary_structure(3, 1)     # 6-connected neighbourhood


# ---------- methods ----------

def otsu(img):
    return img > threshold_otsu(img)


def kmeans(img, k=K_CLUSTERS):
    """Fit k-means on a random sample of voxels, then give every voxel its nearest centre.
    In 1D 'nearest centre is the brightest' is the same as 'above the midpoint of the two
    brightest centres', which avoids building a huge distance array."""
    rng = np.random.default_rng(42)
    sample = rng.choice(img.ravel(), size=min(KMEANS_SAMPLE, img.size), replace=False)
    centres = np.sort(KMeans(n_clusters=k, n_init=10, random_state=42)
                      .fit(sample.reshape(-1, 1)).cluster_centers_.ravel())
    return img > (centres[-1] + centres[-2]) / 2


def find_seed(img, mask, spacing, radius_mm=SEED_RADIUS_MM):
    """Simulated click: centre of the expert mask's bounding box. The seed is the brightest
    voxel in a small box (radius_mm) around the click."""
    idx = np.argwhere(mask)
    click = (idx.min(axis=0) + idx.max(axis=0)) // 2
    r = np.ceil(radius_mm / np.asarray(spacing)).astype(int)
    lo, hi = np.maximum(click - r, 0), np.minimum(click + r + 1, img.shape)
    box = img[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    return tuple(int(v) for v in lo + np.unravel_index(box.argmax(), box.shape))


def region_growing(img, seed, fraction=RG_FRACTION):
    """3D region growing from one seed: all voxels connected to the seed (6-connected)
    that are at least `fraction` x the seed value (mean of its 3x3x3 neighbourhood)."""
    lo = np.maximum(np.array(seed) - 1, 0)
    seed_value = img[lo[0]:seed[0] + 2, lo[1]:seed[1] + 2, lo[2]:seed[2] + 2].mean()
    labels, _ = ndimage.label(img >= fraction * seed_value, structure=BALL)
    return labels == labels[seed]


# ---------- morphology and metrics ----------

def morphology(seg):
    """Opening (removes thin bits and noise), closing (closes small gaps),
    hole filling slice by slice."""
    seg = ndimage.binary_opening(seg, structure=BALL)
    seg = ndimage.binary_closing(seg, structure=BALL)
    for z in range(seg.shape[2]):
        seg[:, :, z] = ndimage.binary_fill_holes(seg[:, :, z])
    return seg


def component_at_seed(seg, seed):
    """Keep the connected component that contains the seed, or the nearest one."""
    labels, n = ndimage.label(seg, structure=BALL)
    if n == 0:
        return seg
    lab = labels[seed]
    if lab == 0:
        pts = np.argwhere(labels)
        nearest = pts[((pts - np.array(seed)) ** 2).sum(axis=1).argmin()]
        lab = labels[tuple(nearest)]
    return labels == lab


def largest_component(seg):
    labels, n = ndimage.label(seg, structure=BALL)
    if n == 0:
        return seg
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def metrics(seg, gt):
    tp = np.count_nonzero(seg & gt)
    fp = np.count_nonzero(seg & ~gt)
    fn = np.count_nonzero(~seg & gt)
    return {
        "dice": 2 * tp / (2 * tp + fp + fn),
        "iou": tp / (tp + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
    }


# ---------- figures ----------

def overlay_figure(case, images, masks, segs, seeds):
    """Rows = crops, columns = preprocessed image + one column per method.
    Slice = largest expert tumour area. Green = expert, red = method."""
    fig, axes = plt.subplots(len(CROP_TYPES), 1 + len(METHODS), figsize=(16, 4 * len(CROP_TYPES)))
    for i, crop in enumerate(CROP_TYPES):
        img, gt = images[crop], masks[crop]
        k = int(gt.sum(axis=(0, 1)).argmax())
        for j, title in enumerate(["Preprocessed"] + METHODS):
            ax = axes[i, j]
            ax.imshow(img[:, :, k].T, cmap="gray", origin="lower", vmin=0, vmax=1)
            ax.contour(gt[:, :, k].T, levels=[0.5], colors="lime", origin="lower", linewidths=1)
            if j == 0:
                ax.set_ylabel(crop, fontsize=12)
                ax.set_title(f"{crop}, slice {k}")
            else:
                seg = segs[(crop, title)]
                if seg[:, :, k].any():
                    ax.contour(seg[:, :, k].T, levels=[0.5], colors="red", origin="lower", linewidths=1)
                d = metrics(seg, gt)["dice"]
                ax.set_title(f"{title}: Dice {d:.2f}")
                if title == "Region growing":
                    s = seeds[crop]
                    ax.plot(s[0], s[1], "y+", ms=10, mew=2)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{case}   (green = expert mask, red = method, yellow + = seed; "
                 "seed may be on another slice)", fontsize=12)
    fig.tight_layout()
    OVERLAYS.mkdir(parents=True, exist_ok=True)
    fig.savefig(OVERLAYS / f"{case}.png", dpi=70)
    plt.close(fig)


def dice_boxplot(table):
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.25
    for m, method in enumerate(METHODS):
        data = [table[(table.crop == c) & (table.method == method)]["dice"].values for c in CROP_TYPES]
        pos = np.arange(len(CROP_TYPES)) + (m - 1) * width
        bp = ax.boxplot(data, positions=pos, widths=width * 0.85, patch_artist=True,
                        medianprops={"color": "#1a1a1a", "lw": 2}, showfliers=False)
        for box in bp["boxes"]:
            box.set(facecolor=COLOURS[method], alpha=0.8, edgecolor="white", lw=2)
        for whisker in bp["whiskers"] + bp["caps"]:
            whisker.set(color="#666666", lw=1)
        jitter = np.random.default_rng(m).uniform(-width * 0.25, width * 0.25, len(data[0]))
        for p, d in zip(pos, data):
            ax.scatter(p + jitter[:len(d)], d, s=12, color="#1a1a1a", alpha=0.6, zorder=3, lw=0)
        ax.plot([], [], "s", color=COLOURS[method], ms=10, label=method)
    ax.set_xticks(range(len(CROP_TYPES)))
    ax.set_xticklabels(["Breast box", "Tumour box (+10 mm)", "200x200 window"])
    ax.set_ylabel("Dice")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.1))
    ax.set_title(f"Dice per case (n = {table.case.nunique()})", loc="left", pad=28)
    fig.tight_layout()
    fig.savefig(RESULTS / "dice_boxplot.png", dpi=120)
    plt.close(fig)


# ---------- main ----------

def main():
    cases = pd.read_csv(CASES_CSV)["patient_id"].tolist()
    rows = []
    for case in cases:
        images, masks, segs, seeds = {}, {}, {}, {}
        for crop in CROP_TYPES:
            folder = PREP / crop / case
            img_nii = nib.load(folder / f"{case}_prep.nii.gz")
            img = np.asanyarray(img_nii.dataobj).astype(np.float32)
            gt = np.asanyarray(nib.load(folder / f"{case}_mask.nii.gz").dataobj) > 0
            spacing = img_nii.header.get_zooms()[:3]
            seed = find_seed(img, gt, spacing)
            raw = {"Otsu": otsu(img), "k-means": kmeans(img), "Region growing": region_growing(img, seed)}
            for method in METHODS:
                cleaned = morphology(raw[method])
                final = component_at_seed(cleaned, seed)
                after = metrics(final, gt)
                rows.append({"case": case, "dataset": case.split("_")[0], "crop": crop, "method": method,
                             **{k: round(v, 4) for k, v in after.items()},
                             "dice_raw": round(metrics(raw[method], gt)["dice"], 4),
                             "dice_largest_component": round(metrics(largest_component(cleaned), gt)["dice"], 4),
                             "seg_voxels": int(final.sum()), "gt_voxels": int(gt.sum())})
                segs[(crop, method)] = final
            images[crop], masks[crop], seeds[crop] = img, gt, seed
        overlay_figure(case, images, masks, segs, seeds)
        print(f"{case}: " + " | ".join(
            f"{crop} " + " ".join(f"{r['dice']:.2f}" for r in rows if r["case"] == case and r["crop"] == crop)
            for crop in CROP_TYPES) + "   (Dice: Otsu k-means RG)")

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "metrics.csv", index=False)
    summary = (table.groupby(["crop", "method"], sort=False)
               [["dice", "iou", "precision", "recall", "dice_raw", "dice_largest_component"]]
               .agg(["median", "mean"]).round(3))
    summary.to_csv(RESULTS / "metrics_summary.csv")
    dice_boxplot(table)
    print(f"\nMedian over {len(cases)} cases (final = morphology + component at the click):")
    print(table.groupby(["crop", "method"], sort=False)[["dice", "iou", "precision", "recall",
                                                         "dice_raw", "dice_largest_component"]].median().round(2))


if __name__ == "__main__":
    main()
