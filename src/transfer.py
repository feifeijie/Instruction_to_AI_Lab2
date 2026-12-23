"""Held-out scenes. Sizes, ROIs and thresholds fixed on the two input photos.
Coordinates are left/top inclusive and right/bottom exclusive.
"""
import argparse, csv
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F
from torchvision.transforms.functional import gaussian_blur
from run import ROOT, device, STYLES, load, save, optimize, load_generator, Features
from metrics import lum, read, region, cosine
from scale import gradients

# For each image: frame size, relatively clear sky, clouds, landmark.
SCENES = {
    'dusk': ((640,356),(185,82,280,140),(285,102,365,183),(125,6,203,280)),
    'bridge': ((640,480),(22,36,184,154),(455,28,621,176),(238,14,429,274)),
}
METHODS = ('monet_gan','monet_nst','ukiyoe_gan','ukiyoe_nst','ukiyoe_select','ukiyoe_global')


def inputs(n):
    im=Image.open(ROOT/'inputs'/(n+'.jpg')).convert('RGB')
    im=im.resize(SCENES[n][0],Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(im)).to(device).float().permute(2,0,1)[None].contiguous()/255


def preprocess(x):
    # Same 15-pixel window, 2-6 gray-level transition and 3-pixel Gaussian as restore.py.
    def pool(v):
        return F.avg_pool2d(v,15,1,7,count_include_pad=False)
    y=x.mean(1,keepdim=True)*255
    sd=(pool(y*y)-pool(y)**2).clamp_min(0).sqrt()
    a=gaussian_blur(((6-sd)/4).clamp(0,1),[11,11],[2.,2.])
    blur=gaussian_blur(x,[19,19],[3.,3.])
    return x+a*(blur-x),blur


def generate(folder,weights):
    folder.mkdir(exist_ok=True,parents=True)
    for s in STYLES:
        gen=load_generator(weights/f'style_{s}.pth').to(device)
        for n in SCENES:
            x=inputs(n)
            save(x,folder/f'{n}.png')
            save((gen(2*x-1)+1)/2,folder/f'{n}_{s}_gan.png')
            if s=='ukiyoe':
                for label,z in zip(('select','global'),preprocess(x)):
                    save((gen(2*z-1)+1)/2,folder/f'{n}_{s}_{label}.png')
        del gen
    net=Features(weights/'vgg19-dcbb9e9d.pth').to(device)
    for s in STYLES:
        for n in SCENES:
            frames,hist=optimize(net,inputs(n),load(s),5,0)
            if not torch.isfinite(hist).all(): raise ValueError(n+s)
            save(frames[180],folder/f'{n}_{s}_nst.png')
            print(n,s,'180 steps',hist[-1].tolist(),flush=True)


def measure(out):
    folder=out/'transfer'
    with (out/'transfer.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['name','sky_dark_20_pct','detail_sigma1','detail_sigma3',
                    'cloud_sigma3','cloud_grad_ratio_sigma3'])
        for n,(size,sky,cloud,structure) in SCENES.items():
            x=read(folder,n)
            if x.shape[:2]!=size[::-1]: raise ValueError(n)
            cloud_x=gradients(x,cloud,3)
            for key in [n]+[n+'_'+method for method in METHODS]:
                gen=read(folder,key)
                y=lum(gen)
                dark=100*np.mean(region(gaussian_filter(y,4)-y,sky)>20)
                detail=[cosine(gradients(x,structure,s),gradients(gen,structure,s)) for s in (1,3)]
                cloud_y=gradients(gen,cloud,3)
                data=[dark,*detail,cosine(cloud_x,cloud_y),np.linalg.norm(cloud_y)/np.linalg.norm(cloud_x)]
                w.writerow([key]+[round(float(v),7) for v in data])


if __name__=='__main__':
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
    if not args.measure: generate(args.out/'transfer',args.weights)
    measure(args.out)
