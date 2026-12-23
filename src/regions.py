"""Post-hoc regional style experiment. Hand drawn rectangles use xyxy
coordinates with right and bottom excluded. No region is an independent test.
"""
import argparse,csv
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from torchvision.models import resnet18
from torchvision.transforms.functional import normalize
from scipy.ndimage import gaussian_filter
from models import Features, gram, relative_error
from run import device, PHOTOS, load, save, ROOT
from metrics import DETAIL,read,lum,cosine,gradients,region,sim
from probe import SKY, BOX

# Manually fixed on the input and reference images. These do not cover all sky/water.
WATER={'city':(496,360,640,480),'alt':(10,400,460,480)}
ART=((312,20,464,148),(10,136,150,224))
METHODS=('nst','half','paired','swapped')

def subset(z,box,shape):
    """Use cells whose rescaled centers are within the input rectangle."""
    h,w=z.shape[-2:]
    H,W=shape
    a,b,c,d=box
    i,j,k,l=(int(np.ceil(q*s-.5)) for q,s in zip((a,b,c,d),(w/W,h/H,w/W,h/H)))
    assert 0<=i<k<=w and 0<=j<l<=h
    return z[...,j:l,i:k]

def regional(vgg,x,boxes):
    local=[[],[]]
    def collect(layer,inputs,activation):
        for j,rect in enumerate(boxes):
            local[j].append(gram(subset(activation,rect,x.shape[-2:])))
    hooks=[vgg.features[i].register_forward_hook(collect) for i in (1,6,11)]
    try:
        c,gs=vgg(x)
    finally:
        for h in hooks:h.remove()
    return c,gs,local

def style_loss(gs,targets):
    return torch.stack([relative_error(a,b) for a,b in zip(gs,targets,strict=True)]).mean()

def run(out,weights):
    vgg=Features(weights/'vgg19-dcbb9e9d.pth').to(device)
    _,art,targets=regional(vgg,load('ukiyoe'),ART)
    with (out/'regions'/'trace.csv').open('w',newline='') as f:
        r=csv.writer(f)
        r.writerow(['photo','model','step','content','global','sky_target','water_target','tv','total'])
        for name in PHOTOS:
            p=load(name)
            content=vgg(p)[0]
            for key in METHODS[1:]:
                print(name,key,flush=True)
                local_weight=0 if key=='half' else 1.25
                a,b=targets[::-1] if key=='swapped' else targets
                x=p.clone().requires_grad_(True)
                opt=torch.optim.Adam([x],lr=.025)
                for i in range(181):
                    opt.zero_grad(set_to_none=True)
                    c,gs,(sky,water)=regional(vgg,x,(BOX[name],WATER[name]))
                    lc=relative_error(c,content)
                    lg=style_loss(gs,art)
                    la,lb=style_loss(sky,a),style_loss(water,b)
                    tv=x.diff(dim=-1).abs().mean()+x.diff(dim=-2).abs().mean()
                    loss=lc+2.5*lg+local_weight*(la+lb)+.2*tv
                    if i in (0,1,5,10) or i%15==0:
                        row=torch.stack([lc,lg,la,lb,tv,loss]).detach()
                        assert torch.isfinite(row).all()
                        r.writerow([name,key,i,*row.tolist()])
                    if i<180:
                        loss.backward()
                        opt.step()
                        with torch.no_grad():x.clamp_(0,1)
                save(x,out/'regions'/f'{name}_{key}.png')

@torch.inference_mode()
def measure(out,weights):
    net=resnet18()
    net.load_state_dict(torch.load(weights/'resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
    net=net.eval().to(device)
    def extract(rgb,boxes):
        x=torch.tensor(rgb,dtype=torch.float32,device=device).permute(2,0,1)[None]/255
        x=normalize(x,[.485,.456,.406],[.229,.224,.225])
        a=net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
        b=net.layer2(a)
        return [[gram(subset(z,box,rgb.shape[:2])) for z in (a,b)] for box in boxes]
    refs=extract(read(out,'ukiyoe'),ART)
    with (out/'regions'/'evaluation.csv').open('w',newline='') as f:
        r=csv.writer(f)
        r.writerow(['photo','model','sky_dark_pct','detail_e','sky_distance','wave_distance'])
        for name in PHOTOS:
            x=read(out,name)
            for k in METHODS:
                y=read(out,f'{name}_ukiyoe_nst') if k=='nst' else read(out/'regions',f'{name}_{k}')
                dif=gaussian_filter(lum(y),4)-lum(y)
                dark=(region(dif,SKY[name])>20).mean()*100
                e=cosine(gradients(x,DETAIL[name]),gradients(y,DETAIL[name]))
                # Evaluate on smaller inner boxes. Never swap evaluation targets.
                a,b,c,d=WATER[name]
                grams=extract(y,(SKY[name],(a+12,b+12,c-12,d-12)))
                distances=[np.mean([1.-sim(g,j) for g,j in zip(pair,target)]) for pair,target in zip(grams,refs)]
                row=[name,k,*[round(float(v),7) for v in [dark,e,*distances]]]
                print(row,flush=True)
                r.writerow(row)

def plot(out):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                         'text.color':'#173741'})
    fig,axes=plt.subplots(1,3,figsize=(10,2.61))
    for ax,name,title,boxes in zip(axes,['city','alt','ukiyoe'],['游船','东方明珠','《神奈川冲浪里》'],
                           [(BOX['city'],WATER['city']),(BOX['alt'],WATER['alt']),ART]):
        ax.imshow(read(out,name).astype(np.uint8))
        for (a,b,c,d),t in zip(boxes,['#00c9c8','#ff8221']):
            for col,width in [('#173741',3),(t,1.9)]:
                ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,lw=width,ec=col))
        ax.set_title(title,fontsize=14,pad=5)
        ax.axis('off')
    fig.subplots_adjust(top=.875,bottom=.01,left=.003,right=.997,wspace=.04)
    fig.savefig(out/'regions/boxes.png',dpi=190,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(10,3.69))
    for j,(k,label) in enumerate(zip(METHODS,['全局 5','全局 2.5','分区对应','分区对调'])):
        y=(read(out,'city_ukiyoe_nst') if k=='nst' else read(out/'regions',f'city_{k}')).astype(np.uint8)
        axes[0,j].set_title(label,fontsize=14,pad=4)
        for i,(x1,y1) in enumerate([(240,6),(472,354)]):
            axes[i,j].imshow(y[y1:y1+115,x1:x1+168],interpolation='nearest')
            axes[i,j].axis('off')
    fig.subplots_adjust(top=.918,bottom=.005,left=.001,right=.999,wspace=.028,hspace=.05)
    fig.savefig(out/'regions/crops.png',dpi=180,bbox_inches='tight',pad_inches=.03)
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
    (a.out/'regions').mkdir(exist_ok=True,parents=True)
    if not a.measure:run(a.out,a.weights)
    measure(a.out,a.weights)
    plot(a.out)

