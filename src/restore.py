"""Reintroduce high-frequency residuals and test selective low-pass input."""
from probe import BOX
from run import ROOT, PHOTOS, load_generator, device, save, load
from torchvision.transforms.functional import gaussian_blur
import torch
from torch.nn import functional as F
import argparse
from pathlib import Path


@torch.inference_mode()
def experiment(out, weights):
    gen = load_generator(weights/'style_ukiyoe.pth').to(device)
    for n in PHOTOS:
        x = load(n)
        l,t,r,b = BOX[n]
        mask = torch.zeros_like(x)
        mask[:,:,t:b,l:r] = 1
        mask = gaussian_blur(mask, [31,31],[5.,5.])
        blurred = gaussian_blur(x,[19,19],[3.,3.])
        for p in (25,50,75):
            sample = x + (1-p/100)*mask*(blurred-x)
            save((gen(2*sample-1)+1)/2, out/f'{n}_ukiyoe_r{p}.png')
        m = F.avg_pool2d
        y = x.mean(1,keepdim=True)*255
        sd = (m(y*y,15,1,7,count_include_pad=False)-m(y,15,1,7,count_include_pad=False)**2).clamp_min(0).sqrt()
        a = gaussian_blur(((6-sd)/4).clamp(0,1), [11,11],[2.,2.])
        for tag, sample in [('select', x+a*(blurred-x)), ('global',blurred)]:
            save(sample, out/f'{n}_input_{tag}.png')
            save((gen(2*sample-1)+1)/2,out/f'{n}_ukiyoe_{tag}.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'repeat')
    parser.add_argument('--weights', type=Path, default=ROOT.parent/'weights')
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    experiment(args.out, args.weights)
