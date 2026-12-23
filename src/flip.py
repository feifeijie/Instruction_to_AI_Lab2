"""Test if the dark marks track the location or the input. No retraining."""
from run import ROOT, STYLES, PHOTOS, device, load, load_generator, save
import torch
import argparse
from pathlib import Path


@torch.inference_mode()
def test(out, weights):
    for s in STYLES:
        gen = load_generator(weights/f'style_{s}.pth').to(device)
        for n in PHOTOS:
            x = load(n)
            for name, axes in [('lr', [-1]), ('ud', [-2]), ('rot', [-1,-2])]:
                z = gen(x.flip(axes)*2-1).flip(axes)
                save((z+1)/2, out/f'{n}_{s}_{name}.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'repeat')
    parser.add_argument('--weights', type=Path, default=ROOT.parent/'weights')
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    test(args.out, args.weights)
