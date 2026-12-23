"""Follow-up to regions.py: replace the two input rectangles by soft,
hand-traced skylines/waterlines. Keep all reference targets fixed.
The far box is outside the old rectangle but inside the new sky mask.
"""
import argparse,csv
from pathlib import Path
import torch
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter
import numpy as np
from PIL import Image, ImageDraw
from models import Features,relative_error
from run import PHOTOS,load,save,ROOT,device
from regions import ART, WATER, METHODS, BOX, SKY, regional,style_loss
from metrics import read,lum,region,DETAIL,cosine,gradients,sim,gram
from scale import FAR
from torchvision.models import resnet18
from torchvision.transforms.functional import normalize
from regions import subset

# Boundary vertices in pixels (x,y), drawn from the input photographs.
LINES={
'city':(
 [(0,265),(29,265),(31,154),(62,150),(78,162),(95,150),(100,130),(128,130),(131,231),
  (154,231),(158,205),(170,205),(183,223),(202,233),(205,114),(256,136),(279,128),(286,247),
  (318,249),(320,218),(346,216),(349,197),(370,198),(377,235),(385,234),(386,72),
  (403,55),(410,26),(417,55),(427,76),(486,87),(489,108),(571,97),(579,161),(639,161)],
 [(0,348),(61,348),(80,363),(80,424),(130,438),(310,438),(449,424),(491,407),(494,367),
  (550,365),(570,350),(639,349)]),
'alt':(
 [(0,259),(10,317),(45,317),(53,294),(83,288),(95,182),(108,148),(118,52),(126,33),
  (132,153),(144,164),(131,242),(144,254),(175,251),(189,273),(210,273),(211,251),
  (235,251),(239,304),(254,293),(273,253),(287,275),(300,310),(353,307),(354,234),
  (372,192),(390,249),(433,276),(447,288),(468,285),(494,297),(514,302),(517,247),
  (560,249),(581,315),(607,329),(639,335)],
 [(0,399),(436,400),(484,406),(566,416),(639,415)])}

def masks(name, sigma=4):
    """Rasterize closed regions in vertex order, including vertical edges.

    The hull at x=80 and the outline of the tower are not functions of x.
    Closing each path along the image border preserves such turns.
    """
    width, height = 640, 480
    regions = []
    for line, edge_y in zip(LINES[name], (0, height - 1)):
        if any(not (0 <= x < width and 0 <= y < height) for x, y in line):
            raise ValueError(f'Out-of-bounds point in {name}')
        layer = Image.new("L", (width, height), 0)
        polygon = [(0, edge_y), *line, (width - 1, edge_y)]
        ImageDraw.Draw(layer).polygon(polygon, fill=1)
        regions.append(np.asarray(layer, dtype=np.float32))
    sky, water = regions
    if not (sky.any() and water.any()) or np.any(sky * water):
        raise ValueError(f'Empty or overlapping masks for {name}')
    if not np.all(sky[0]) or not np.all(water[-1]):
        raise ValueError(f'Incomplete boundary for {name}')
    return [torch.as_tensor(gaussian_filter(m, sigma), device=device)[None, None]
            for m in regions]

def soft_gram(z,m):
    a=z.flatten(2)
    w=F.interpolate(m,size=z.shape[-2:],mode='area').flatten(2)
    return (a*w) @ a.transpose(1,2) / w.sum(2,keepdim=True).clamp_min(1e-8)

def generate(out, weights, mask_fn=masks, variant='contour'):
    vgg=Features(weights/'vgg19-dcbb9e9d.pth').to(device)
    _,art,(a,b)=regional(vgg,load('ukiyoe'),ART)
    with (out/'regions'/f'{variant}_trace.csv').open('w',newline='') as f:
        r=csv.writer(f)
        r.writerow(['photo','step','content','global','sky_target','water_target','tv','total'])
        for n in PHOTOS:
            print(n,variant,flush=True)
            p=load(n)
            target=vgg(p)[0]
            ms=mask_fn(n)
            x=p.clone().requires_grad_(True)
            opt=torch.optim.Adam([x],lr=.025)
            def collect(layer,inputs,z):
                for j,m in enumerate(ms): local[j].append(soft_gram(z,m))
            hooks=[vgg.features[i].register_forward_hook(collect) for i in (1,6,11)]
            try:
                for i in range(181):
                    opt.zero_grad(set_to_none=True)
                    local=[[],[]]
                    c,gs=vgg(x)
                    lc=relative_error(c,target)
                    lg=style_loss(gs,art)
                    la,lb=style_loss(local[0],a),style_loss(local[1],b)
                    tv=x.diff(dim=-1).abs().mean()+x.diff(dim=-2).abs().mean()
                    loss=lc+2.5*lg+1.25*(la+lb)+.2*tv
                    if i in (0,1,5,10) or i%15==0:
                        data=torch.stack([lc,lg,la,lb,tv,loss]).detach()
                        assert torch.isfinite(data).all()
                        r.writerow([n,i,*data.tolist()])
                    if i<180:
                        loss.backward()
                        opt.step()
                        with torch.no_grad():x.clamp_(0,1)
                save(x,out/'regions'/f'{n}_{variant}.png')
            finally:
                for h in hooks:h.remove()

@torch.inference_mode()
def evaluate(out,weights):
    net=resnet18()
    net.load_state_dict(torch.load(weights/'resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
    net=net.eval().to(device)
    def wave(rgb,box):
        x=torch.tensor(rgb,device=device,dtype=torch.float32).permute(2,0,1)[None]/255
        x=normalize(x,[.485,.456,.406],[.229,.224,.225])
        a=net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
        b=net.layer2(a)
        return [gram(subset(v,box,rgb.shape[:2])) for v in [a,b]]
    ref=wave(read(out,'ukiyoe'),ART[1])
    with (out/'regions'/'contours.csv').open('w',newline='') as f:
        r=csv.writer(f)
        r.writerow(['photo','model','sky_dark_pct','far_dark_pct','detail_e','wave_distance'])
        for n in PHOTOS:
            x=read(out,n)
            for k in (*METHODS,'contour'):
                y=read(out,n+'_ukiyoe_nst') if k=='nst' else read(out/'regions',n+'_'+k)
                d=gaussian_filter(lum(y),4)-lum(y)
                a,b,c,z=WATER[n]
                g=wave(y,(a+12,b+12,c-12,z-12))
                dist=np.mean([1.-sim(j,h) for j,h in zip(g,ref)])
                e=cosine(gradients(x,DETAIL[n]),gradients(y,DETAIL[n]))
                row=[n,k,*[round(float(i),7) for i in [*((region(d,box)>20).mean()*100 for box in [SKY[n],FAR[n]]),e,dist]]]
                print(row,flush=True)
                r.writerow(row)

def plot(out):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                         'text.color':'#173741'})
    fig,axes=plt.subplots(2,3,figsize=(10,5.45))
    for row,n in enumerate(PHOTOS):
        x=read(out,n)/255.
        for m,color in zip(masks(n),[[.05,.8,.73],[1.,.45,.03]]):
            w=.57*m[0,0].cpu().numpy()[...,None]
            x=x*(1-w)+np.array(color)*w
        for j,t in enumerate(['轮廓软掩膜','矩形分区','沿轮廓分区']):
            ax=axes[row,j]
            if row==0:ax.set_title(t,fontsize=15,pad=5)
            ax.imshow(x.clip(0,1) if j==0 else read(out/'regions',n+('_paired' if j==1 else '_contour')).astype('uint8'))
            ax.axis('off')
    fig.subplots_adjust(top=.938,bottom=.003,left=.002,right=.998,wspace=.03,hspace=.04)
    fig.savefig(out/'regions/contours.png',dpi=177,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'repeat')
    p.add_argument('--weights',type=Path,default=ROOT.parent/'weights')
    p.add_argument('--measure',action='store_true')
    a=p.parse_args()
    torch.manual_seed(417)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if not a.measure:generate(a.out,a.weights)
    evaluate(a.out,a.weights)
    plot(a.out)

