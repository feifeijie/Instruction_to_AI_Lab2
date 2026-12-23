"""Two mask shapes x two transition widths, all via the same soft_gram.

For both scenes inspect the same side of the original sky box, never
moving the measurement with the new boundary. All coordinates are xyxy.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from contours import generate, masks
from metrics import read, lum, region
from regions import BOX, SKY, WATER
from run import PHOTOS, ROOT, device

VARIANTS = (('box0', 'box', 0), ('box4', 'box', 4),
            ('line0', 'line', 0), ('contour', 'line', 4))


def make_masks(name, shape, sigma):
    if shape == 'line':
        return masks(name, sigma)
    result = []
    for x1, y1, x2, y2 in (BOX[name], WATER[name]):
        mask = np.zeros((480, 640), dtype=np.float32)
        mask[y1:y2, x1:x2] = 1
        value = gaussian_filter(mask, sigma)
        result.append(torch.as_tensor(value, device=device)[None, None])
    return result


def measure(out):
    folder = out/'regions'
    rows = {}
    with (folder/'boundary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('photo', 'model', 'shape', 'sigma', 'x', 'top', 'bottom',
                         'n_per_side', 'inside', 'outside', 'inside_pct', 'outside_pct',
                         'abs_gap_pp', 'sky_dark_pct', 'across_edge_mae'))
        for n in PHOTOS:
            x = BOX[n][2]
            _, y1, _, y2 = SKY[n]
            size = (y2-y1)*16
            assert x-16 >= 0 and x+16 <= 640
            for k, shape, sigma in VARIANTS:
                y = lum(read(folder, n+'_'+k))
                dark = gaussian_filter(y, 4) - y > 20
                a = int(dark[y1:y2, x-16:x].sum())
                b = int(dark[y1:y2, x:x+16].sum())
                gap = 100*abs(a-b)/size
                sky = 100*float(region(dark, SKY[n]).mean())
                jump = float(np.abs(y[y1:y2, x]-y[y1:y2, x-1]).mean())
                row = [n, k, shape, sigma, x, y1, y2, size, a, b,
                       *[round(v, 7) for v in (100*a/size, 100*b/size, gap, sky, jump)]]
                writer.writerow(row)
                print(row, flush=True)
                rows[n,k] = gap
    return rows


def plot(out, gaps):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                         'text.color':'#173741'})
    fig,axes=plt.subplots(2,4,figsize=(10,4.95))
    for row,n in enumerate(PHOTOS):
        x = BOX[n][2]
        _,y1,_,y2 = SKY[n]
        for col, ((key, _, _), label) in enumerate(zip(VARIANTS,
            ['矩形 · 硬边','矩形 · 柔化','沿轮廓 · 硬边','沿轮廓 · 柔化'])):
            ax=axes[row,col]
            if row==0:ax.set_title(label,fontsize=15,pad=7)
            rgb=read(out/'regions',n+'_'+key).astype('uint8')
            # Preserve original aspect ratio. Window includes both counted strips.
            y0 = (y1+y2)//2 - 32
            ax.imshow(rgb[y0:y0+64,x-40:x+40],interpolation='nearest')
            ax.set_axis_off()
            ax.plot([.5,.5],[.93,1.02],lw=4,color='#fffefa',transform=ax.transAxes,clip_on=False)
            ax.plot([.5,.5],[.93,1.02],lw=2.2,color='#006764',transform=ax.transAxes,clip_on=False)
            ax.text(.5,-.055, f'{gaps[n,key]:.2f}',ha='center',va='top',
                    fontsize=14,fontweight='bold',transform=ax.transAxes)
    fig.subplots_adjust(top=.902,bottom=.067,left=.003,right=.997,wspace=.032,hspace=.22)
    fig.savefig(out/'regions/boundary.png',dpi=170,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'repeat')
    p.add_argument('--weights',type=Path,default=ROOT.parent/'weights')
    p.add_argument('--measure',action='store_true')
    args=p.parse_args()
    torch.manual_seed(417)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if not args.measure:
        # The fourth cell was already computed by contours.py.
        for key, shape, sigma in VARIANTS[:-1]:
            generate(args.out, args.weights, lambda name: make_masks(name, shape, sigma), key)
    plot(args.out,measure(args.out))
