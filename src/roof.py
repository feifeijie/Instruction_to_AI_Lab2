"""§7.3. Inspect the sky above the AURORA sign in two existing views.

This is a post-hoc diagnostic on the saved, lossless outputs. The two
photographs are not registered. All contrasts are computed within a view.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

# x0, x1, y of the first roof row. Coordinates refer to the input PNG.
# The roof spans are fixed across every variant and strip height.
ROOF = {'city': (440, 470, 94), 'alt': (525, 548, 255)}
VARIANTS = ('original', 'line0', 'contour')
HEIGHTS = (5, 10, 20, 30)


def read_images(out):
    images = {}
    for scene in ROOF:
        for key in VARIANTS:
            path = out/f'{scene}.png' if key == 'original' else out/'regions'/f'{scene}_{key}.png'
            with Image.open(path) as image:
                if image.size != (640, 480):
                    raise ValueError(f'Incorrect dimensions: {path}')
                images[scene, key] = np.array(image.convert('RGB'))
    return images


def measure(images, folder):
    """Compare equally tall adjacent sky strips, then subtract input contrast."""
    with (folder/'roof.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(('scene','variant','x0','x1','roof_y','height','n_each',
                    'near_mean','far_mean','near_minus_far','adjusted','near_std','far_std'))
        for scene, (left, right, roof) in ROOF.items():
            luma = {k: images[scene, k][:, left:right] @ [.299, .587, .114]
                    for k in VARIANTS}
            for h in HEIGHTS:
                if roof < 2*h:
                    raise ValueError('Not enough sky')
                for key in VARIANTS:
                    a = luma[key][roof-h:roof]
                    b = luma[key][roof-2*h:roof-h]
                    if a.shape != b.shape or a.size != h*(right-left):
                        raise ValueError('Incomplete strips')
                    gap = a.mean() - b.mean()
                    if key == 'original':
                        reference = gap
                    values = (a.mean(), b.mean(), gap, gap-reference, a.std(), b.std())
                    w.writerow([scene, key, left, right, roof, h, a.size,
                                *[f'{v:.8f}' for v in values]])


def plot(images, folder):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                         'text.color':'#173741'})
    fig, axes = plt.subplots(2,3,figsize=(10,3.85))
    for i,(scene,(x0,x1,y)) in enumerate(ROOF.items()):
        center=(x0+x1)//2
        for j,key in enumerate(VARIANTS):
            ax=axes[i,j]
            ax.imshow(images[scene,key],interpolation='nearest')
            ax.set_xlim(center-66.5,center+65.5)
            ax.set_ylim(y+25.5,y-46.5)
            ax.set_axis_off()
            if i==0:
                ax.set_title(['原片取样位置','沿轮廓 · 硬边','沿轮廓 · 柔化'][j],fontsize=15,pad=6)
            if j==0:
                for k,color in [(2,'#006579'),(1,'#d05212')]:
                    ax.add_patch(Rectangle((x0-.5,y-20*k-.5),x1-x0,20,fill=False,
                                           edgecolor=color,linewidth=1.6))
    fig.subplots_adjust(top=.905,bottom=.003,left=.002,right=.998,wspace=.025,hspace=.045)
    fig.savefig(folder/'roof.png',dpi=162,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'repeat')
    out=p.parse_args().out
    imgs=read_images(out)
    measure(imgs,out/'regions')
    plot(imgs,out/'regions')
    print('Roof contrasts: 2 views, 3 images per view, 4 strip heights.')
