"""Re-evaluate the actual saved 8-bit images. No VGG features used here."""
from pathlib import Path
from argparse import ArgumentParser
import csv
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F
from torchvision.models import resnet18
from torchvision.transforms.functional import normalize
from run import ROOT, PHOTOS, STYLES, device
from probe import SKY
from models import gram

DETAIL = {'city': (80,300,490,428), 'alt': (72,48,154,380)}


def read(out, tag):
    return np.asarray(Image.open(out/(tag+'.png')).convert('RGB'), dtype=np.float64)


def lum(img):
    return img @ [.299,.587,.114]


def region(a, box):
    x,y,r,b = box
    return a[y:b, x:r]


def gradients(a, box):
    return np.stack([region(d,box) for d in np.gradient(gaussian_filter(lum(a), 1.0))])


def cosine(a,b):
    return (a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10)


def representation(net, arr):
    x = torch.tensor(arr,device=device,dtype=torch.float32).permute(2,0,1)[None]/255
    x = normalize(x,[.485,.456,.406],[.229,.224,.225])
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    a = net.layer1(x)
    b = net.layer2(a)
    return net.layer3(b), [gram(a),gram(b)]


def sim(a,b):
    return F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item()


@torch.inference_mode()
def evaluate(out, weights):
    net = resnet18()
    net.load_state_dict(torch.load(weights/'resnet18-f37072fd.pth', map_location='cpu',weights_only=True))
    net = net.eval().to(device)
    style = {s:representation(net,read(out,s))[1] for s in STYLES}
    with (out/'metrics.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['name','content_cos','dist_monet','dist_ukiyoe','detail_cos',
                         'sky_dark_12_pct','sky_dark_20_pct','sky_dark_30_pct','sky_std','sky_highpass_rms'])
        for n in PHOTOS:
            x = read(out,n)
            ref,_ = representation(net,x)
            gx = gradients(x,DETAIL[n])
            for path in [out/(n+'.png')]+sorted(out.glob(n+'_*.png')):
                if path.stem.endswith('_mask'):
                    continue
                y = read(out,path.stem)
                assert y.shape==x.shape==(480,640,3)
                features,gs = representation(net,y)
                d = [np.mean([1-sim(a,b) for a,b in zip(gs,style[s])]) for s in STYLES]
                sky = region(lum(y),SKY[n])
                high = region(gaussian_filter(lum(y),4)-lum(y),SKY[n])
                dark = [100*np.mean(high>v) for v in (12,20,30)]
                row = [sim(ref,features), *d, cosine(gx,gradients(y,DETAIL[n])),
                       *dark, sky.std(), np.sqrt((high**2).mean())]
                assert np.isfinite(row).all()
                writer.writerow([path.stem]+[round(float(v),7) for v in row])


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'repeat')
    parser.add_argument('--weights', type=Path, default=ROOT.parent/'weights')
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    evaluate(args.out, args.weights)
