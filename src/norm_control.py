"""Does local input blur propagate via per-image normalization?

The original and altered image always go through the same pipeline within
each pair. The intervention is computed in memory, never from a quantized PNG.
"""
from pathlib import Path
import argparse, csv
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from torchvision.transforms.functional import gaussian_blur
from run import ROOT, device, PHOTOS, load_generator, load, save
from probe import BOX, SKY
from scale import FAR, crop


def array(t):
    return t[0].permute(1,2,0).cpu().numpy().astype(np.float64)*255


def dark(a, roi):
    y=np.rint(a) @ [.299,.587,.114]
    return 100*np.mean(crop(gaussian_filter(y,4)-y,roi)>20)


def compare(a, b, roi):
    diff=np.abs(crop(array(a)-array(b),roi))
    return float(diff.mean()), float(diff.max())


def local_blur(x,roi):
    l,t,r,b=roi
    mask=torch.zeros_like(x)
    mask[:,:,t:b,l:r]=1
    mask=gaussian_blur(mask,[31,31],[5.,5.])
    return x*(1-mask) + mask*gaussian_blur(x,[19,19],[3.,3.])


@torch.inference_mode()
def experiment(out,weights):
    dest=out/'control'
    dest.mkdir(exist_ok=True,parents=True)
    gen=load_generator(weights/'style_ukiyoe.pth').to(device)
    norm=[op for op in gen.modules() if isinstance(op,nn.InstanceNorm2d)]
    if len(norm)!=23 or any(layer.affine or layer.track_running_stats for layer in norm):
        raise RuntimeError('Expected 23 InstanceNorm2d layers without learned affine terms or running stats')
    def generate(x):
        return (gen(2*x-1)+1)/2
    with (out/'norm_control.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scene','path','region','in_mae','in_max','out_mae','out_max','base_dark_pct',
                    'blur_dark_pct','base_mae_to_native','base_max_to_native'])
        for photo in PHOTOS:
            x=load(photo)
            b=local_blur(x,BOX[photo])
            if compare(x,b,FAR[photo])[1]!=0:
                raise ValueError('Distant region modified in input')
            native=generate(x)
            stats={}
            # First repeat the ordinary computation explicitly, then keep the
            # features' original channel statistics for BOTH members of a pair.
            def hook(layer,args,output):
                v=args[0]
                if mode=='replay':
                    mu,inv=stats[layer]
                else:
                    var,mu=torch.var_mean(v,dim=(2,3),correction=0,keepdim=True)
                    inv=(var+layer.eps).rsqrt()
                    if mode=='record':
                        stats[layer]=(mu,inv)
                return (v-mu)*inv
            pairs={'native': (native,generate(b))}
            handles=[layer.register_forward_hook(hook) for layer in norm]
            try:
                mode='record'
                baseline=generate(x)
                mode='recompute'
                pairs['explicit']=(baseline,generate(b))
                mode='replay'
                pairs['frozen']=(generate(x),generate(b))
            finally:
                for h in handles:
                    h.remove()
            if not torch.equal(baseline,pairs['frozen'][0]):
                raise RuntimeError('Baseline replay differs from the recorded forward')
            for name,(orig,altered) in pairs.items():
                for k,z in [('base',orig),('blur',altered)]:
                    save(z,dest/f'{photo}_{name}_{k}.png')
                for area,roi in [('near',SKY[photo]),('far',FAR[photo])]:
                    vals=(*compare(x,b,roi),*compare(orig,altered,roi),
                          dark(array(orig),roi),dark(array(altered),roi),*compare(native,orig,roi))
                    w.writerow([photo,name,area]+[f'{v:.8f}' for v in vals])
                    print(photo,name,area,*[round(v,5) for v in vals])
                print('Total active layers',len(stats)) if name=='frozen' else None


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT/'repeat')
    p.add_argument('--weights', type=Path, default=ROOT.parent/'weights')
    args=p.parse_args()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    experiment(args.out,args.weights)
