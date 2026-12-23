"""Measure the pixel gradients of baseline NST on the unquantized trajectory.

Call after run.py, with its --out and --weights.  Reuse optimize() unmodified.
No recorded gradient is fed back into Adam.  Zero-vector cosines are undefined
and left blank in the CSV.  The guard term has coefficient zero in this run.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from models import Features, optimize, relative_error
from run import COND, PHOTOS, ROOT, STYLES, device, load


def norm(g):
    return torch.linalg.vector_norm(g).item()


def cosine(g, h):
    denominator = norm(g) * norm(h)
    return torch.dot(g, h).item() / denominator if denominator else None


def decompose(net, x, content_target, style_targets, weight):
    # Rebuild a graph from one floating point snapshot, never from a PNG.
    x = x.detach().requires_grad_(True)
    content, grams = net(x)
    lc = relative_error(content, content_target)
    ls = torch.stack([relative_error(a, b) for a, b in zip(grams, style_targets)]).mean()
    tv = x.diff(dim=-1).abs().mean() + x.diff(dim=-2).abs().mean()
    total = lc + weight*ls + .2*tv

    # Form gradients in the model's float32 arithmetic, accumulate summary
    # statistics in float64. The total is differentiated independently.
    gc, gs, gt, g = [
        torch.autograd.grad(term, x, retain_graph=(i < 3))[0].flatten().double()
        for i, term in enumerate((lc, weight*ls, .2*tv, total))
    ]
    return dict(content=lc.item(), style_weighted=(weight*ls).item(),
                tv_weighted=(.2*tv).item(), total=total.item(),
                norm_content=norm(gc), norm_style_weighted=norm(gs),
                norm_tv_weighted=norm(gt), norm_total=norm(g),
                cos_content_style=cosine(gc, gs), cos_content_tv=cosine(gc, gt),
                cos_style_tv=cosine(gs, gt), cos_content_total=cosine(gc, g),
                cos_style_total=cosine(gs, g), cos_tv_total=cosine(gt, g),
                sum_relative_error=norm(gc + gs + gt - g) / max(norm(g), 1e-30))


def measure(out, weights):
    torch.manual_seed(417)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with (out / 'trace.csv').open(newline='', encoding='utf8') as f:
        reference = {(r['name'], int(r['step'])): r for r in csv.DictReader(f)}
    net = Features(weights / 'vgg19-dcbb9e9d.pth').to(device)
    weight, guard = COND['nst']
    assert (weight, guard) == (5, 0)
    rows = []
    for scene in PHOTOS:
        for style in STYLES:
            name = f'{scene}_{style}_nst'
            photo, art = load(scene), load(style)
            frames, history = optimize(net, photo, art, weight, guard)
            content_target, style_targets = net(photo)[0], net(art)[1]
            for (step, x), stats in zip(frames.items(), history.tolist(), strict=True):
                row = dict(name=name, step=step)
                row.update(decompose(net, x, content_target, style_targets, weight))
                original = reference[name, step]
                fields = ('content', 'style', 'tv', 'gradient', 'total')
                row['max_trace_delta'] = max(
                    abs(value - float(original[key]))
                    for key, value in zip(fields, stats, strict=True))
                row['total_recalculation_delta'] = abs(row['total'] - stats[-1])
                # Compare exactly the same 8-bit RGB pixels as run.save().
                row['max_png_delta'] = None
                if step in (10, 30, 90, 180):
                    path = (out / f'{name}.png' if step == 180
                            else out / 'steps' / f'{name}_{step}.png')
                    with Image.open(path) as image:
                        ref = np.array(image, dtype=np.int16)
                    rgb = x[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte()
                    row['max_png_delta'] = int(np.abs(ref - rgb.cpu().numpy()).max())
                rows.append(row)
            print(name, len(frames), 'checkpoints', flush=True)
    return rows


def plot(rows, dest):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    mpl.rcParams.update({
        'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans'],
        'axes.unicode_minus': False, 'font.size': 12, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.edgecolor': '#afbec3',
        'text.color': '#1f343d', 'xtick.color': '#344b52', 'ytick.color': '#344b52',
        'axes.labelcolor': '#344b52'})
    groups = list(dict.fromkeys(r['name'] for r in rows))
    times = sorted({r['step'] for r in rows if r['step'] > 0})
    positions = np.arange(len(times))
    entries = {(r['name'], r['step']): r for r in rows}
    teal, orange, navy, olive = '#047671', '#bb4d27', '#325c9b', '#85632c'
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.12))
    fig.subplots_adjust(left=.078, right=.978, top=.855, bottom=.282, wspace=.25)
    for ax in (a, b):
        ax.set_xticks(positions[::2], [str(t) for t in times[::2]])
        ax.set_xlabel('更新步数（记录点等距排列）')
        ax.grid(axis='y', alpha=.26)
    a.set_title('加权梯度的 L2 范数（四组中位数）', loc='left', fontsize=13.5, pad=11)
    a.set_yscale('log')
    a.set_ylim(.00036, 1.18)
    a.yaxis.set_minor_locator(NullLocator())
    for key, label, color, marker in [
            ('norm_content', '内容', teal, 'o'),
            ('norm_style_weighted', '风格 × 5', orange, 's'),
            ('norm_tv_weighted', 'TV × 0.2', navy, '^')]:
        y = [np.median([entries[n, t][key] for n in groups]) for t in times]
        a.plot(positions, y, color=color, marker=marker, ms=4.6, lw=2.1, label=label)
    b.set_title('内容与风格梯度的方向余弦', loc='left', fontsize=13.5, pad=11)
    b.axhline(0, c='#8d9ca0', lw=1.1)
    for name, color, marker in zip(groups, [teal, orange, navy, olive], 'os^D', strict=True):
        scene, style, _ = name.split('_')
        label = ('游船' if scene == 'city' else '塔景') + ('莫奈' if style == 'monet' else '浮世绘')
        y = [entries[name, t]['cos_content_style'] for t in times]
        b.plot(positions, y, color=color, marker=marker, ms=4, label=label,
               ls='-' if scene == 'city' else '--', lw=1.9)
    for ax, ncols in ((a, 3), (b, 2)):
        ax.legend(frameon=False, ncol=ncols, loc='upper center', bbox_to_anchor=(.5, -.265),
                  fontsize=11, handlelength=1.6, handletextpad=.4, columnspacing=1.05)
    fig.savefig(dest / 'gradients.png', dpi=215, bbox_inches='tight', pad_inches=.035)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'repeat')
    parser.add_argument('--weights', type=Path, default=ROOT.parent/'weights')
    args = parser.parse_args()
    dest = args.out / 'gradients'
    dest.mkdir(exist_ok=True, parents=True)
    rows = measure(args.out, args.weights)
    with (dest / 'gradients.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, dest)
    for key in ('max_trace_delta', 'max_png_delta', 'total_recalculation_delta',
                'sum_relative_error'):
        print(key, max(r[key] for r in rows if r[key] is not None))


if __name__ == '__main__':
    main()
