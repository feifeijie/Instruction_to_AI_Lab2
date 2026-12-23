"""CPU-only check of how changing the reference painting affects D.

The extra paintings are used solely at scoring time. They were not NST
targets. Whether the published CycleGAN weights saw them is unknown.
"""
import argparse
import csv
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18

import metrics
from run import ROOT

# Crops are half-open XYXY, in input JPEG pixels. None retains the full painting.
REFS = {
    "monet": ("monet", "grenouillere", "lilies"),
    "ukiyoe": ("ukiyoe", "ejiri", "tago"),
}
CROP = {
    "monet": None, "ukiyoe": (16, 12, 583, 390),
    "grenouillere": None, "lilies": None,
    "ejiri": (11, 10, 588, 393), "tago": (6, 4, 592, 384),
}
LABELS = {"grenouillere": "莫奈《蛙塘》", "lilies": "莫奈《睡莲池》",
          "ejiri": "北斋《骏州江尻》", "tago": "北斋《田子浦》"}


def load_painting(name):
    with Image.open(ROOT/"inputs"/(name+".jpg")) as image:
        image = image.convert("RGB")
    crop = CROP[name] or (0, 0, *image.size)
    cropped = image.crop(crop)
    size = (512, round(512*cropped.height/cropped.width))
    resized = cropped.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(resized), (*image.size, *crop, *size)


def strip(images, dest):
    # Equal printed heights, variable widths, no stretching or further cropping.
    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    ratios = [images[name].shape[1]/images[name].shape[0] for name in LABELS]
    h = 1.0
    gap = .045
    width = sum(ratios) + 3*gap
    fig = plt.figure(figsize=(2*width, 2.36))
    left = 0.0
    for (name, label), w in zip(LABELS.items(), ratios):
        ax = fig.add_axes([left/width, .36/2.36, w/width, 2*h/2.36])
        ax.imshow(images[name])
        ax.axis("off")
        ax.text(.5, -.08, label, transform=ax.transAxes, ha="center", va="center",
                fontsize=14, color="#1f343d")
        left += w+gap
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=185)
    plt.close(fig)


@torch.inference_mode()
def evaluate(out, weights):
    metrics.device = "cpu"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    net = resnet18()
    net.load_state_dict(torch.load(weights/"resnet18-f37072fd.pth", weights_only=True, map_location="cpu"))
    net.eval().requires_grad_(False)

    def grams(arr):
        return metrics.representation(net, arr)[1]

    def distance(a, b):
        return float(np.mean([1-metrics.sim(u,v) for u,v in zip(a,b)]))

    with (out/"metrics.csv").open(encoding="utf-8", newline="") as f:
        baseline = {r["name"]:r for r in csv.DictReader(f)}
    images, prep, refs = {}, {}, {}
    for name in CROP:
        images[name], prep[name] = load_painting(name)
        if name in REFS and not np.array_equal(images[name], metrics.read(out,name)):
            raise ValueError(f"Primary reference {name} differs from saved PNG")
        refs[name] = grams(images[name])

    rows, errors = [], []
    for photo in ("city","alt"):
        original = grams(metrics.read(out,photo))
        for style, names in REFS.items():
            keys = [photo]+[f"{photo}_{style}_{m}" for m in ("gan","nst","edge")]
            inputs = [original]+[grams(metrics.read(out,k)) for k in keys[1:]]
            for ref in names:
                d = [distance(a, refs[ref]) for a in inputs]
                if ref == style:
                    errors.extend(abs(v-float(baseline[k]["dist_"+style])) for k,v in zip(keys,d))
                role = "nst_target" if ref==style else "evaluation_only"
                measures = [*d, d[1]-d[2], d[1]-d[3]]
                rows.append([photo,style,ref,role,*[f"{v:.7f}" for v in measures],*prep[ref],"LANCZOS"])
                print(photo, ref, *[f"{v:.4f}" for v in d])
    print(f"Checked {len(errors)} original distances. Maximum |D_cpu - D_csv| = {max(errors):.2g}")
    if max(errors)>1e-5:
        raise RuntimeError("Unexpected change in primary-reference distances")
    with (out/"reference.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["photo","style","reference","role","d_photo","d_gan","d_nst","d_edge",
                         "gan_minus_nst","gan_minus_edge","source_w","source_h","left","top",
                         "right","bottom","width","height","resampling"])
        writer.writerows(rows)
    strip(images, out/"figures"/"references.png")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT/"repeat")
    parser.add_argument("--weights", type=Path, default=ROOT.parent/"weights")
    args = parser.parse_args()
    evaluate(args.out, args.weights)
