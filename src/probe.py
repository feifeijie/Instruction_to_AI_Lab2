"""Smooth-sky intervention and local fusion. Coordinates are [left, top, right, bottom)."""
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from torchvision.transforms.functional import gaussian_blur
from torchvision.io import read_image
from run import ROOT, PHOTOS, device, load_generator, load, save

# Intervention rectangle and inner evaluation area. Avoid buildings and tower.
BOX = {'city': (18,12,370,113), 'alt': (160,12,600,180)}
SKY = {'city': (38,32,350,93), 'alt': (180,32,580,160)}


@torch.inference_mode()
def test(out, weights):
    gen = load_generator(weights/'style_ukiyoe.pth').to(device)
    for n in PHOTOS:
        x = load(n)
        l,t,r,b = BOX[n]
        local = x[:,:,t:b,l:r]
        mask = torch.zeros_like(x)
        mask[:,:,t:b,l:r] = 1
        mask = gaussian_blur(mask, [31,31], [5.,5.])
        mean = local.mean((2,3), keepdim=True)
        smooth = gaussian_blur(x, [19,19], [3.,3.])
        for tag, change in [('flat',mean),('blur',smooth)]:
            sample = x*(1-mask) + mask*change
            save(sample, out/f'{n}_input_{tag}.png')
            save((gen(2*sample-1)+1)/2, out/f'{n}_ukiyoe_{tag}.png')

        # In flat regions only, take a robust estimate across four orientations.
        imgs = [read_image(str(out/f'{n}_ukiyoe_{key}.png')).float()[None].to(device)/255
                for key in ('gan','lr','ud','rot')]
        y = x.mean(dim=1, keepdim=True)*255
        def pool(z):
            return F.avg_pool2d(z,15,1,7,count_include_pad=False)
        sd = (pool(y*y)-pool(y)**2).clamp_min(0).sqrt()
        m = gaussian_blur(((6-sd)/4).clamp(0,1), [11,11],[2.,2.])
        target = torch.stack(imgs).sort(dim=0).values[1:3].mean(0)
        save(imgs[0]*(1-m)+target*m,out/f'{n}_ukiyoe_fused.png')
        save(m.repeat(1,3,1,1),out/f'{n}_mask.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'repeat')
    parser.add_argument('--weights', type=Path, default=ROOT.parent/'weights')
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    test(args.out, args.weights)
