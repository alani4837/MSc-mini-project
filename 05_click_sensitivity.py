"""
Step 5: click sensitivity. How much does the result change if the click moves?

Same images, methods, morphology and metrics as step 4 (04_segment.py). Only the click changes.

Two tests, for every case and every crop:
1. Distance  - the click moves DISTANCES_MM away from the centre of the expert mask's bounding
               box, in DRAWS random 3D directions (the same directions for every distance,
               crop and method, so the comparisons are paired).
2. Anywhere  - the click is a random voxel inside the expert mask (DRAWS clicks). This is closer
               to a real user, who sees the tumour and clicks somewhere on it.

Two ways to use the click:
- snap       - the seed is the brightest voxel within 5 mm of the click (as in step 4).
- exact      - the seed is the clicked voxel itself. Without the snap the click has its full effect.

A click cannot fall outside the crop: it is moved to the nearest voxel of the crop
(column `clipped`, it happens mostly in the tumour box).

Without `test`, the numbers come from the 25 cases that were used to choose the settings of step 4.

Output:
    results/click_sensitivity.csv           one row per case, crop, method, test and click
    results/click_sensitivity_summary.csv   medians over the cases
    results/click_sensitivity.png           Dice against the distance of the click

Usage:
    python 05_click_sensitivity.py              the 25 cases
    python 05_click_sensitivity.py test         the test cases (see case_set.py)
    python 05_click_sensitivity.py DUKE_428     only these cases (prints, saves nothing)
"""
import importlib.util
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage

from case_set import CASES_CSV

DISTANCES_MM = [0, 2, 5, 10, 15, 20]
DRAWS = 20                      # random clicks per case and distance
JOBS = 14                       # cases x crops that run at the same time
PAD = 4                         # voxels kept around the region for the morphology


def load_step4():
    """04_segment.py starts with a digit, so it cannot be imported in the normal way."""
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("segment", Path(__file__).parent / "04_segment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------- clicks ----------

def directions(case_number):
    """DRAWS random unit vectors, the same for every crop of the case."""
    v = np.random.default_rng([42, case_number]).normal(size=(DRAWS, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_clicks(gt, spacing, case_number):
    """List of (test, distance, draw, click, clipped)."""
    idx = np.argwhere(gt)
    centre = (idx.min(axis=0) + idx.max(axis=0)) // 2
    last = np.array(gt.shape) - 1
    clicks = []
    for d in DISTANCES_MM:
        for j, v in enumerate(directions(case_number)):
            if d == 0 and j > 0:
                break                                   # all the draws are the same point
            p = np.round(centre + d * v / spacing).astype(int)
            q = np.clip(p, 0, last)
            clicks.append(("distance", d, j, q, bool((p != q).any())))
    # argwhere lists the tumour voxels in the same order in every crop, so the same
    # draw is the same point of the tumour in all three crops
    chosen = np.random.default_rng([43, case_number]).integers(len(idx), size=DRAWS)
    clicks += [("anywhere", np.nan, j, idx[i], False) for j, i in enumerate(chosen)]
    return clicks


def snap(img, click, spacing, radius_mm):
    """Brightest voxel in a small box around the click (same rule as find_seed in step 4)."""
    # float32 as in step 4: with float64, 5 mm / 0.8333 mm can round up to 7 voxels instead of 6
    r = np.ceil(radius_mm / np.asarray(spacing, dtype=np.float32)).astype(int)
    lo, hi = np.maximum(click - r, 0), np.minimum(click + r + 1, img.shape)
    box = img[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    return tuple(int(v) for v in lo + np.unravel_index(box.argmax(), box.shape))


# ---------- one crop of one case ----------

def scores(tp, size, n_gt):
    return {"dice": 2 * tp / (size + n_gt),
            "precision": tp / size if size else 0.0,
            "recall": tp / n_gt}


def grow(s4, img, gt, seed, n_gt):
    """Region growing + morphology + component at the seed. The morphology runs only around
    the region (with PAD voxels of space), which gives the same answer and is much faster."""
    region = s4.region_growing(img, seed)
    where = ndimage.find_objects(region.astype(np.uint8))[0]
    box = tuple(slice(max(s.start - PAD, 0), min(s.stop + PAD, n)) for s, n in zip(where, img.shape))
    local = tuple(p - b.start for p, b in zip(seed, box))
    final = s4.component_at_seed(s4.morphology(region[box]), local)
    return scores(np.count_nonzero(final & gt[box]), np.count_nonzero(final), n_gt)


class Components:
    """Otsu and k-means do not depend on the click: only the component that is kept does.
    So they run once, and every click just picks a component."""

    def __init__(self, s4, seg, gt):
        self.labels, n = ndimage.label(seg, structure=s4.BALL)
        self.size = np.bincount(self.labels.ravel(), minlength=n + 1)
        self.tp = np.bincount(self.labels[gt], minlength=n + 1)
        self.points = np.argwhere(self.labels)
        self.n_gt = np.count_nonzero(gt)

    def at(self, seed):
        lab = self.labels[seed]
        if lab == 0 and len(self.points):
            nearest = self.points[((self.points - np.array(seed)) ** 2).sum(axis=1).argmin()]
            lab = self.labels[tuple(nearest)]
        if lab == 0:
            return scores(0, 0, self.n_gt)
        return scores(self.tp[lab], self.size[lab], self.n_gt)


def run_crop(case, case_number, crop):
    s4 = load_step4()
    folder = s4.PREP / crop / case
    nii = nib.load(folder / f"{case}_prep.nii.gz")
    img = np.asanyarray(nii.dataobj).astype(np.float32)
    gt = np.asanyarray(nib.load(folder / f"{case}_mask.nii.gz").dataobj) > 0
    spacing = np.array(nii.header.get_zooms()[:3], dtype=float)
    n_gt = np.count_nonzero(gt)
    fixed = {"Otsu": Components(s4, s4.morphology(s4.otsu(img)), gt),
             "k-means": Components(s4, s4.morphology(s4.kmeans(img)), gt)}
    done, rows = {}, []
    for test, d, j, click, clipped in make_clicks(gt, spacing, case_number):
        for use in ["snap", "exact"]:
            seed = snap(img, click, spacing, s4.SEED_RADIUS_MM) if use == "snap" else tuple(int(v) for v in click)
            if seed not in done:
                done[seed] = {**{m: c.at(seed) for m, c in fixed.items()},
                              "Region growing": grow(s4, img, gt, seed, n_gt)}
            for method, values in done[seed].items():
                rows.append({"case": case, "crop": crop, "method": method, "test": test, "distance_mm": d,
                             "draw": j, "use": use, **{k: round(float(v), 4) for k, v in values.items()},
                             "seed_in_tumour": bool(gt[seed]), "clipped": clipped})
    return rows


# ---------- summary and figure ----------

def summarise(table):
    """First the mean over the clicks of each case, then the median over the cases."""
    t = table.copy()
    t["distance_mm"] = t["distance_mm"].fillna(-1)      # -1 = anywhere in the tumour
    keys = ["test", "use", "crop", "method", "distance_mm"]
    per_case = t.groupby(keys + ["case"], sort=False).agg(
        dice=("dice", "mean"), worst=("dice", "min"), best=("dice", "max"),
        seed_in_tumour=("seed_in_tumour", "mean"), clipped=("clipped", "mean")).reset_index()
    per_case["range"] = per_case["best"] - per_case["worst"]
    out = per_case.groupby(keys, sort=False).agg(
        median_dice=("dice", "median"), median_worst_click=("worst", "median"),
        median_range=("range", "median"), seeds_in_tumour=("seed_in_tumour", "mean"),
        clicks_clipped=("clipped", "mean"))
    return out.round(3).reset_index(), per_case


def figure(s4, summary, path):
    titles = {"breast": "Breast box", "window200": "200x200 window", "tumour": "Tumour box (+10 mm)"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    t = summary[summary.test == "distance"]
    for ax, (crop, title) in zip(axes, titles.items()):
        for method in s4.METHODS:
            for use, style in [("snap", "-"), ("exact", "--")]:
                s = t[(t.crop == crop) & (t.method == method) & (t.use == use)]
                ax.plot(s.distance_mm, s.median_dice, style, color=s4.COLOURS[method], lw=2,
                        marker="o", ms=6, mfc=s4.COLOURS[method] if use == "snap" else "white")
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Click moved from the centre (mm)")
        ax.set_xticks(DISTANCES_MM)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Median Dice")
    handles = [plt.Line2D([], [], color=s4.COLOURS[m], lw=2, marker="o", label=m) for m in s4.METHODS]
    handles += [plt.Line2D([], [], color="#555555", lw=2, ls="-", marker="o", label="snap to the brightest voxel within 5 mm"),
                plt.Line2D([], [], color="#555555", lw=2, ls="--", marker="o", mfc="white", label="exact click")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, handlelength=3.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------- main ----------

def main():
    s4 = load_step4()
    cases = pd.read_csv(CASES_CSV)["patient_id"].tolist()
    only = [a for a in sys.argv[1:] if a != "test"]     # case names, for a quick look
    chosen = only or cases
    # the biggest crops first, so that the slow jobs do not end up last
    jobs = [(c, cases.index(c), crop) for crop in ["breast", "window200", "tumour"] for c in chosen]
    parts = Parallel(n_jobs=min(JOBS, len(jobs)), verbose=5)(delayed(run_crop)(*j) for j in jobs)
    table = pd.DataFrame([row for part in parts for row in part])

    # the unmoved click must give the numbers of step 4. Otsu and region growing match exactly;
    # k-means can differ a little, because its result depends on the number of CPU threads
    start = table[(table.test == "distance") & (table.distance_mm == 0) & (table.use == "snap")]
    step4 = pd.read_csv(s4.RESULTS / "metrics.csv")
    both = start.merge(step4, on=["case", "crop", "method"], suffixes=("", "_step4"))
    print(f"\nCheck: {len(both)} results with the unmoved click, "
          f"largest difference from step 4 = {(both.dice - both.dice_step4).abs().max():.4f}")

    summary, _ = summarise(table)
    print("Median Dice (distance -1 = a click anywhere in the tumour)")
    print(summary.pivot_table(index=["use", "crop", "method"], columns="distance_mm",
                              values="median_dice", sort=False).round(2).to_string())
    if only:
        return
    table.to_csv(s4.RESULTS / "click_sensitivity.csv", index=False)
    summary.to_csv(s4.RESULTS / "click_sensitivity_summary.csv", index=False)
    figure(s4, summary, s4.RESULTS / "click_sensitivity.png")


if __name__ == "__main__":
    main()
