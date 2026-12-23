"""Probe the two fixed networks. The same reference statistics are shared
within each pair; the three switch bits mean recompute per input if 1.
This experiment does not fit or replace model weights.
"""
from pathlib import Path
import argparse, csv, itertools
import torch
from torch import nn
import numpy as np
from scipy.ndimage import gaussian_filter
from run import ROOT, device, load, load_generator, Features, PHOTOS
from models import gram, relative_error
from norm_control import compare, local_blur, SKY, BOX, FAR
from metrics import read, lum, region
from transfer import SCENES

def export(out, name, rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def test_features(dest, weights):
    net=Features(weights/'vgg19-dcbb9e9d.pth').to(device)
    assert not any(x.requires_grad for x in net.parameters())
    params=sum(x.numel() for x in net.parameters())
    rows=[]
    for name in PHOTOS:
        x=load(name)
        for i,op in enumerate(net.features):
            if i==0:
                x=(x-net.mu)/net.sd
            x=op(x)
            if i in [1,6,11,20,22,29]:
                # Swap top and bottom halves of this activation only, across
                # ALL channels. The original activation feeds the next layer.
                f=x.cpu().double()
                perm=f.roll(f.shape[2]//2,dims=2)
                assert torch.equal(f,perm.roll(-f.shape[2]//2,dims=2))
                a,b=gram(f),gram(perm)
                if i==20 and name=='city':
                    show_permutation(dest,f,perm,a)
                e=relative_error(b,a).item()
                assert e<1e-22
                rows.append(dict(scene=name,vgg_parameters=params,module_index=i,
                    C=f.shape[1],H=f.shape[2],W=f.shape[3],
                    feature_relative_sq=relative_error(perm,f).item(),
                    gram_relative_sq=e,gram_max_abs=(a-b).abs().max().item()))
    export(dest,'permutation',rows)
    print('features',rows[:6])

def show_permutation(dest,f,perm,a):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","Noto Sans CJK SC"],
                         "text.color":"#173741"})
    fig,axes=plt.subplots(1,3,figsize=(10,2.48),gridspec_kw={"width_ratios":[4,4,3]})
    fig.subplots_adjust(left=.005,right=.995,top=.825,bottom=.015,wspace=.11)
    for ax,z,title in zip(axes,[f,perm],['原特征的通道均值','上下半区互换之后']):
        ax.imshow(z[0].mean(0).numpy(),cmap='cividis',interpolation='nearest')
        ax.set_title(title,fontsize=14)
    axes[2].imshow(np.log1p(a[0].numpy()),cmap='magma',interpolation='nearest')
    axes[2].set_title('共同的 Gram 结构',fontsize=14)
    for ax in axes:ax.axis('off')
    fig.savefig(dest/'permutation.png',dpi=190,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)


def norm_groups(dest,weights):
    gen=load_generator(weights/'style_ukiyoe.pth').to(device)
    layers=[l for l in gen.modules() if isinstance(l,nn.InstanceNorm2d)]
    assert len(layers)==23 and not any(x.requires_grad for x in gen.parameters())
    index={l:i for i,l in enumerate(layers)}
    group=[0]*3+[1]*18+[2]*2
    rows, shapes=[],[]
    def trace(layer,args,result):
        shapes.append(dict(index=list(gen).index(layer),layer=type(layer).__name__,
             parameters=sum(p.numel() for p in layer.parameters()),
             C=result.shape[1],H=result.shape[2],W=result.shape[3]))
    hooks=[l.register_forward_hook(trace) for l in gen]
    try: gen(load('city')*2-1)
    finally:
        for h in hooks:h.remove()
    export(dest,'generator',shapes)
    for name in PHOTOS:
        x=load(name)
        b=local_blur(x,BOX[name])
        assert compare(x,b,FAR[name])[1]==0
        stats={}
        def change(layer,args,output):
            v=args[0]
            if recording or live[group[index[layer]]]:
                var,mu=torch.var_mean(v,dim=(2,3),correction=0,keepdim=True)
                inv=(var+layer.eps).rsqrt()
                if recording:
                    stats[layer]=(mu,inv)
            else:
                mu,inv=stats[layer]
            return (v-mu)*inv
        hooks=[l.register_forward_hook(change) for l in layers]
        try:
            recording=True
            baseline=(gen(2*x-1)+1)/2
            recording=False
            for live in itertools.product((0,1),repeat=3):
                original=(gen(2*x-1)+1)/2
                assert torch.equal(original,baseline)
                altered=(gen(2*b-1)+1)/2
                near=compare(original,altered,SKY[name])[0]
                far=compare(original,altered,FAR[name])[0]
                if not any(live):assert far==0
                rows.append(dict(scene=name,encoder=live[0],residual=live[1],decoder=live[2],
                                 near_mae=near,far_mae=far))
                print(name,live,round(near,5),round(far,5))
        finally:
            for h in hooks:h.remove()
    export(dest,'groups',rows)

def sky_check(out,dest):
    rows=[]
    for n,(_,sky,_,subject) in SCENES.items():
        for k in ['gan','select']:
            y=lum(read(out/'transfer',n+'_ukiyoe_'+k))
            d=gaussian_filter(y,4)-y
            s=np.zeros_like(y,dtype=bool)
            region(s,sky)[:]=True
            for field in ['original','excluding_landmark']:
                if field!='original':
                    region(s,subject)[:]=False
                for level in [12,20,30]:
                    hits=int((d[s]>level).sum())
                    rows.append(dict(scene=n,method=k,region=field,level=level,
                                     n=int(s.sum()),dark=hits,percent=100*hits/s.sum()))
    export(dest,'counts',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'repeat')
    p.add_argument('--weights',type=Path,default=ROOT.parent/'weights')
    args=p.parse_args()
    dest=args.out/'anatomy'
    dest.mkdir(exist_ok=True,parents=True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    with torch.inference_mode():
        test_features(dest,args.weights)
        norm_groups(dest,args.weights)
        sky_check(args.out,dest)

