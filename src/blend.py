"""Local editing benchmark using the existing two ukiyo-e outputs per scene.

Run after transfer.py: python -B src/blend.py --out results
All image operations run on CPU. The sky boxes are hand-picked editing
windows reused from evaluation, not a test of automatic sky segmentation.
"""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_cdt, gaussian_filter

from scale import DETAIL, FAR, NEAR, ROOT, crop
from transfer import SCENES


def rect(shape, box, margin=0):
    x, y, r, b = box
    mask = np.zeros(shape, dtype=bool)
    mask[max(y-margin, 0):b+margin, max(x-margin, 0):r+margin] = True
    return mask


def alpha_maps(allowed):
    # Chessboard distance to the nearest forbidden pixel is 1 on the first
    # editable row. Sampling at cell centers gives half a pixel there.
    d = distance_transform_cdt(allowed, metric="chessboard") - .5
    yield "gan", np.zeros_like(d)
    yield "select", np.ones_like(d)
    yield "hard", allowed.astype(float)
    for width in (4, 8, 16):
        yield f"soft{width}", .5 - .5 * np.cos(np.pi * np.clip(d / width, 0., 1.))


def peak_mix_term(alpha, shift):
    # For adjacent pixels p,q: diff(alpha*shift) =
    # avg(alpha)*diff(shift) + avg(shift)*diff(alpha). Only the latter
    # term is introduced by the mask transition itself. This pre-rounding
    # diagnostic does not measure the perceptual visibility of a seam.
    peak = 0.
    for axis in (0, 1):
        z = np.moveaxis(shift, axis, 0)
        jumps = .5 * (z[1:] + z[:-1]) * np.diff(np.moveaxis(alpha, axis, 0), axis=0)
        peak = max(peak, np.abs(jumps).max())
    return peak


def compare(out, name, sky, other, subject, writer):
    path = out / "transfer" if name in SCENES else out
    base, alt = [np.array(Image.open(path / f"{name}_ukiyoe_{key}.png").convert("RGB"),
                          dtype=np.float64) for key in ("gan", "select")]
    rgb = [.299, .587, .114]
    shape = base.shape[:2]
    sky_mask = rect(shape, sky)
    allowed = sky_mask & ~rect(shape, subject, 5) & ~rect(shape, other, 5)
    delta = alt - base
    shift = delta @ rgb
    frames = {}
    for key, alpha in alpha_maps(allowed):
        result = np.rint(base + alpha[..., None] * delta).astype(np.uint8)
        frames[key] = result
        if key not in ("gan", "select"):
            Image.fromarray(result).save(out / "blend" / f"{name}_{key}.png")
            if np.any(result[~allowed] != base[~allowed]):
                raise ArithmeticError("Protected pixels changed")
        error = np.abs(result - base)
        y = result @ rgb
        dark = 100. * (crop(gaussian_filter(y, 4) - y, sky) > 20.).mean()
        fields = [dark, error[~sky_mask].mean(), error[~sky_mask].max(),
                  crop(error, subject).mean(), crop(error, other).mean(),
                  peak_mix_term(alpha, shift)]
        writer.writerow([name, key, int(sky_mask.sum()), int(allowed.sum()),
                         int((error.max(axis=2) > 0).sum()), *[f"{x:.7f}" for x in fields]])
    return frames


def plot(folder, frames):
    mpl.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"],
                         "text.color": "#173741", "xtick.color": "#173741"})
    fig = plt.figure(figsize=(10, 4.10))
    base = frames["gan"].astype(float)
    for k, (key, label) in enumerate([("select", "整张采用选择性平滑输出"),
                                      ("soft8", "仅在天空框内羽化回贴")]):
        ax = fig.add_axes([.505*k, .585, .494, .327])
        err = np.abs(frames[key] - base).mean(axis=-1)
        im = ax.imshow(err[:174], vmin=0, vmax=35, cmap="inferno", interpolation="nearest")
        x, y, r, b = NEAR["city"]
        ax.add_patch(Rectangle((x-.5, y-.5), r-x, b-y, fill=False,
                               linewidth=.9, edgecolor="#4ce4cc"))
        ax.set_title(label, fontsize=14, pad=6)
        ax.axis("off")
    cb = fig.colorbar(im, cax=fig.add_axes([.615, .524, .36, .028]),
                      orientation="horizontal", extend="max")
    cb.set_ticks([0, 5, 10, 15, 20, 25, 30, 35])
    cb.ax.tick_params(labelsize=11, length=2, pad=1)
    fig.text(.014, .51, "相对直接生成图的逐像素 RGB 平均绝对差（灰度级）", fontsize=13)
    for k, (key, label) in enumerate([("gan", "原始输出"), ("hard", "硬贴"),
                                     ("soft8", "向内羽化 8 像素")]):
        ax = fig.add_axes([.337*k, .005, .325, .348])
        ax.imshow(frames[key][8:114, 0:242], interpolation="nearest")
        ax.set_title(label, fontsize=14, pad=5)
        ax.axis("off")
    fig.savefig(folder / "blend.png", dpi=180, bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def main(out):
    folder = out / "blend"
    folder.mkdir(exist_ok=True)
    boxes = {name: (sky, FAR[name], DETAIL[name]) for name, sky in NEAR.items()}
    boxes.update({name: values[1:] for name, values in SCENES.items()})
    with (folder / "blend.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", "method", "sky_pixels", "allowed_pixels", "changed_pixels",
                         "sky_dark_20_pct", "outside_rgb_mae", "outside_rgb_max",
                         "subject_rgb_mae", "far_or_cloud_rgb_mae", "peak_mix_luma"])
        for name, bounds in boxes.items():
            frames = compare(out, name, *bounds, writer)
            if name == "city":
                plot(folder, frames)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "repeat")
    p.add_argument("--weights", type=Path, help=argparse.SUPPRESS)  # runner compatibility
    main(p.parse_args().out)
