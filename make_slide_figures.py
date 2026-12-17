"""
Figures for the progress presentation (22/23 December 2026).

Makes single panels (no titles; the slides carry the labels) in results/slides/:
    crops_full.png, crops_breast.png, crops_tumour.png, crops_window.png   (DUKE_428)
    prep_pre.png, prep_post.png, prep_sub.png, prep_final.png             (ISPY1_1202)
    ov_<crop>_<method>.png                                                (DUKE_428, 3 x 3)
    lc_kmeans_largest.png, lc_kmeans_click.png                            (DUKE_428, breast box)
    dice_boxplot_slide.png

Needs steps 2-4 to have run. Usage: python make_slide_figures.py
"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("seg", HERE / "04_segment.py")
seg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seg)

DATA = HERE.parent / "DATA"
OUT = HERE / "results" / "slides"
OUT.mkdir(parents=True, exist_ok=True)
EXPERT, METHOD = "#39ff14", "#ff3df5"
BOX = {"breast": "#4ea1ff", "tumour": "#ff9a3d", "window200": "#ffd400"}


def panel(img, name, contours=(), boxes=(), vmin=None, vmax=None, seed=None):
    """One image, no axes, saved at its own aspect ratio (long side 900 px)."""
    h, w = img.T.shape
    scale = 900 / max(h, w)
    fig = plt.figure(figsize=(w * scale / 100, h * scale / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    if vmin is None:
        vmin, vmax = np.percentile(img, [0.5, 99.5])
    ax.imshow(img.T, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, interpolation="nearest")
    for m, colour in contours:
        if m.any():
            ax.contour(m.T, levels=[0.5], colors=colour, origin="lower", linewidths=2.5)
    for (x0, x1, y0, y1), colour in boxes:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=colour, lw=3))
    if seed is not None:
        ax.plot(seed[0], seed[1], "+", color="#ffd400", ms=22, mew=4)
    ax.set_xlim(-0.5, w - 0.5); ax.set_ylim(-0.5, h - 0.5)
    ax.axis("off")
    fig.savefig(OUT / name, dpi=100, facecolor="black")
    plt.close(fig)


def load(crop, case, name):
    return np.asanyarray(nib.load(DATA / crop / case / f"{case}_{name}.nii.gz").dataobj)


def crops_figures(case="DUKE_428"):
    boxes = pd.read_csv(DATA / "crops" / "crop_boxes.csv").set_index("case").loc[case]
    post = np.asanyarray(nib.load(DATA / "images" / case / f"{case}_0001.nii.gz").dataobj).astype(np.float32)
    mask = np.asanyarray(nib.load(DATA / "segmentations" / "expert" / f"{case}.nii.gz").dataobj) > 0
    k = int(mask.sum(axis=(0, 1)).argmax())
    parse = lambda s: [tuple(int(v) for v in p.split(":")) for p in s.split()]
    rects = []
    for crop, col in [("breast", "breast_box"), ("window200", "window_box"), ("tumour", "tumour_box")]:
        (x0, x1), (y0, y1), _ = parse(boxes[col])
        rects.append(((x0, x1, y0, y1), BOX[crop]))
    vmin, vmax = np.percentile(post[:, :, k], [0.5, 99.5])
    panel(post[:, :, k], "crops_full.png", contours=[(mask[:, :, k], EXPERT)], boxes=rects, vmin=vmin, vmax=vmax)
    for crop, col, name in [("breast", "breast_box", "crops_breast.png"), ("tumour", "tumour_box", "crops_tumour.png"),
                            ("window200", "window_box", "crops_window.png")]:
        (x0, x1), (y0, y1), (z0, _) = parse(boxes[col])
        panel(post[x0:x1, y0:y1, k], name, contours=[(mask[x0:x1, y0:y1, k], EXPERT)], vmin=vmin, vmax=vmax)


def prep_figures(case="ISPY1_1202"):
    pre = load("crops/window200", case, "0000").astype(np.float32)
    post = load("crops/window200", case, "0001").astype(np.float32)
    prep = load("preprocessed/window200", case, "prep")
    mask = load("preprocessed/window200", case, "mask") > 0
    k = int(mask.sum(axis=(0, 1)).argmax())
    vmin, vmax = np.percentile(post[:, :, k], [0.5, 99.5])
    panel(pre[:, :, k], "prep_pre.png", vmin=vmin, vmax=vmax)
    panel(post[:, :, k], "prep_post.png", vmin=vmin, vmax=vmax)
    panel((post - pre)[:, :, k], "prep_sub.png")
    panel(prep[:, :, k], "prep_final.png", contours=[(mask[:, :, k], EXPERT)], vmin=0, vmax=1)


def overlay_figures(case="DUKE_428"):
    for crop in seg.CROP_TYPES:
        nii = nib.load(seg.PREP / crop / case / f"{case}_prep.nii.gz")
        img = np.asanyarray(nii.dataobj).astype(np.float32)
        gt = np.asanyarray(nib.load(seg.PREP / crop / case / f"{case}_mask.nii.gz").dataobj) > 0
        seed = seg.find_seed(img, gt, nii.header.get_zooms()[:3])
        raw = {"Otsu": seg.otsu(img), "k-means": seg.kmeans(img), "Region growing": seg.region_growing(img, seed)}
        k = int(gt.sum(axis=(0, 1)).argmax())
        for method in seg.METHODS:
            cleaned = seg.morphology(raw[method])
            final = seg.component_at_seed(cleaned, seed)
            tag = method.lower().replace(" ", "").replace("-", "")
            panel(img[:, :, k], f"ov_{crop}_{tag}.png", contours=[(gt[:, :, k], EXPERT), (final[:, :, k], METHOD)],
                  vmin=0, vmax=1)
            if crop == "breast" and method == "k-means":
                panel(img[:, :, k], "lc_kmeans_largest.png",
                      contours=[(gt[:, :, k], EXPERT), (seg.largest_component(cleaned)[:, :, k], METHOD)], vmin=0, vmax=1)
                panel(img[:, :, k], "lc_kmeans_click.png",
                      contours=[(gt[:, :, k], EXPERT), (final[:, :, k], METHOD)], vmin=0, vmax=1,
                      seed=seed if seed[2] == k else None)


def boxplot_figure():
    table = pd.read_csv(HERE / "results" / "metrics.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20})
    fig, ax = plt.subplots(figsize=(14, 7.6), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    width = 0.26
    for m, method in enumerate(seg.METHODS):
        data = [table[(table.crop == c) & (table.method == method)]["dice"].values for c in seg.CROP_TYPES]
        pos = np.arange(3) + (m - 1) * width
        bp = ax.boxplot(data, positions=pos, widths=width * 0.86, patch_artist=True, showfliers=False,
                        medianprops={"color": "#14213D", "lw": 3})
        for box in bp["boxes"]:
            box.set(facecolor=seg.COLOURS[method], edgecolor="#FFFFFF", lw=2)
        for line in bp["whiskers"] + bp["caps"]:
            line.set(color="#6b7280", lw=1.5)
        rng = np.random.default_rng(m)
        for p, d in zip(pos, data):
            ax.scatter(p + rng.uniform(-width * 0.22, width * 0.22, len(d)), d, s=22, color="#14213D",
                       alpha=0.55, zorder=3, lw=0)
        ax.plot([], [], "s", color=seg.COLOURS[method], ms=16, label=method)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Breast box", "Tumour box (+10 mm)", "200×200 window"], color="#14213D")
    ax.set_ylabel("Dice", color="#14213D")
    ax.set_ylim(0, 1)
    ax.tick_params(colors="#4A5568", length=0)
    ax.grid(axis="y", color="#e3e6ea")
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#9aa1ab")
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor="#14213D")
    fig.tight_layout()
    fig.savefig(OUT / "dice_boxplot_slide.png", dpi=110, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    crops_figures()
    prep_figures()
    overlay_figures()
    boxplot_figure()
    print("\n".join(sorted(p.name for p in OUT.glob("*.png"))))
