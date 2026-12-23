"""CPU-only sensitivity checks on the archived 8-bit frames.

Usage: python -B src/scale.py --out results
Filtering and differentiation act on the entire frame before cropping.  The
four scales are remeasurements of the same pictures, not independent samples.
"""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


ROOT = Path(__file__).resolve().parents[1]
SIGMAS = (0.5, 1, 2, 3)
# [left, right) x [top, bottom). Keep identical regions to metrics.py.
DETAIL = {"city": (80, 300, 490, 428), "alt": (72, 48, 154, 380)}
NEAR = {"city": (38, 32, 350, 93), "alt": (180, 32, 580, 160)}
# These regions stay >100 pixels away from even the feathered intervention.
FAR = {"city": (500, 18, 620, 88), "alt": (5, 14, 40, 168)}


def read(out, name):
    with Image.open(out / (name + ".png")) as im:
        if im.size != (640, 480):
            raise ValueError(f"Unexpected image size for {name}: {im.size}")
        return np.asarray(im.convert("RGB"), dtype=np.float64)


def crop(array, box):
    x, y, r, b = box
    return array[y:b, x:r]


def gradients(rgb, box, sigma):
    y = rgb @ [.299, .587, .114]
    return np.stack([crop(d, box) for d in np.gradient(gaussian_filter(y, sigma))])


def measure_scale(out, baseline):
    values = {}
    with (out / "scale.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "sigma_px", "detail_cos"])
        for photo, roi in DETAIL.items():
            original = read(out, photo)
            refs = {s: gradients(original, roi, s) for s in SIGMAS}
            for style in ("monet", "ukiyoe"):
                methods = ["gan", "nst", "edge"]
                if style == "ukiyoe":
                    methods.extend(["select", "global"])
                for method in methods:
                    name = f"{photo}_{style}_{method}"
                    image = read(out, name)
                    values[name] = []
                    for s, ref in refs.items():
                        grad = gradients(image, roi, s)
                        norm = np.linalg.norm(ref) * np.linalg.norm(grad)
                        score = float((ref * grad).sum() / (norm + 1e-10))
                        if s == 1 and abs(score - float(baseline[name]["detail_cos"])) > 1e-7:
                            raise ValueError(f"Baseline detail mismatch for {name}")
                        values[name].append(score)
                        writer.writerow([name, s, f"{score:.7f}"])
    return values


def measure_sky(out, baseline):
    # The 0% and 100% endpoints are the local blur and unchanged GAN output.
    restored = {"blur": 0, "r25": 25, "r50": 50, "r75": 75, "gan": 100}
    thresholds = (12, 20, 30)
    with (out / "sky_regions.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "region", "residual_pct", "left", "top", "right", "bottom",
                         "pixels", *[f"sky_dark_{k}_pct" for k in thresholds],
                         "sky_highpass_rms", "rgb_mae_vs_base", "rgb_max_abs_vs_base"])
        for photo in DETAIL:
            original = read(out, photo)
            direct = read(out, photo + "_ukiyoe_gan")
            for key in ("original", "input_blur", "input_flat", *restored,
                        "flat", "select", "global", "fused"):
                is_input = key in ("original", "input_blur", "input_flat")
                if is_input:
                    name = photo if key == "original" else f"{photo}_{key}"
                else:
                    name = f"{photo}_ukiyoe_{key}"
                image = read(out, name)
                error = np.abs(image - (original if is_input else direct))
                y = image @ [.299, .587, .114]
                residual = gaussian_filter(y, 4) - y
                for loc, box in (("near", NEAR[photo]), ("far", FAR[photo])):
                    high = crop(residual, box)
                    delta = crop(error, box)
                    pct = [float(100 * (high > k).mean()) for k in thresholds]
                    if loc == "far" and is_input and delta.max() != 0:
                        raise ValueError(f"Intervention reaches far sky for {name}")
                    if loc == "near":
                        for k, value in zip(thresholds, pct):
                            if abs(value - float(baseline[name][f"sky_dark_{k}_pct"])) > 1e-7:
                                raise ValueError(f"Baseline dark fraction mismatch for {name}")
                    rms = np.sqrt(np.mean(high ** 2))
                    writer.writerow([name, loc, restored.get(key, ""), *box, high.size,
                                     *[f"{v:.7f}" for v in pct], f"{rms:.7f}",
                                     f"{delta.mean():.7f}", int(delta.max())])


def figure(out, values):
    mpl.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#adbdc1", "text.color": "#203842",
        "axes.labelcolor": "#203842", "xtick.color": "#344b52", "ytick.color": "#344b52"
    })
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.35), sharey=True)
    fig.subplots_adjust(left=.084, right=.983, top=.78, bottom=.18, wspace=.095)
    labels = [("gan", "CycleGAN", "#047671", "o", "-"),
              ("nst", "NST", "#bb4d27", "s", "--"),
              ("edge", "NST 加边缘约束", "#42519b", "^", "-.")]
    for ax, stem, title in zip(axes, ["city_ukiyoe", "alt_monet"],
                               ["游船船身（浮世绘）", "东方明珠塔身（莫奈）"]):
        ax.set_title(title, size=13, pad=7)
        ax.set_axisbelow(True)
        ax.set_xlim(.35, 3.14)
        ax.set_ylim(.555, 1.026)
        ax.set_yticks([.6, .7, .8, .9, 1.0])
        ax.set_xticks(SIGMAS, ["0.5", "1", "2", "3"])
        ax.grid(axis="y", color="#dae4e6", lw=.75)
        for method, label, color, marker, line in labels:
            ax.plot(SIGMAS, values[f"{stem}_{method}"], label=label, color=color,
                    marker=marker, ls=line, lw=2.1, ms=6.5, markeredgewidth=.85,
                    markeredgecolor="white")
    axes[0].set_ylabel("局部相似度 E")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.53, 1.023), frameon=False, handlelength=2.8, columnspacing=2)
    fig.text(.53, .006, "评估时的高斯平滑尺度 σ（像素）", ha="center")
    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / "scale.png", dpi=205, bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "repeat")
    directory = parser.parse_args().out
    with (directory / "metrics.csv").open(encoding="utf-8-sig") as f:
        baseline = {row["name"]: row for row in csv.DictReader(f)}
    series = measure_scale(directory, baseline)
    measure_sky(directory, baseline)
    figure(directory, series)
