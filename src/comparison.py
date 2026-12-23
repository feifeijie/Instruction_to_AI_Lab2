"""Overview and normalization group contrast from the archived results."""
from pathlib import Path
import argparse,csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                     'text.color':'#173741','axes.labelcolor':'#173741',
                     'xtick.color':'#344b52','ytick.color':'#344b52'})
teal,orange,ink='#08716d','#b7512b','#173741'

def plan(out):
    f=plt.figure(figsize=(10,3.28))
    def tile(n,x,y,w,h):
        ax=f.add_axes([x,y,w,h])
        ax.imshow(Image.open(out/(n+'.png')))
        ax.axis('off')
    def label(x,y,s,c=ink,size=14):
        f.text(x,y,s,fontsize=size,ha='center',va='center',color=c)
    def arrow(x,u,y,c):
        f.add_artist(mpl.patches.FancyArrowPatch((x,y),(u,y),transform=f.transFigure,
            color=c,linewidth=1.6,arrowstyle='-|>',mutation_scale=14))
    tile('city',.002,.276,.19,.448)
    label(.095,.188,'同一张原片')
    for j,(s,c,k,r,t) in enumerate([('CycleGAN',teal,'gan','切换生成器权重','一次前向计算'),
                                    ('NST',orange,'nst','更换参考画','更新像素 180 次')]):
        y=.728-j*.472
        label(.353,y+.062,s,c,16)
        label(.353,y-.062,r,ink,13)
        label(.605,y,t,c,14)
        arrow(.2,.247,y,c)
        arrow(.455,.5,y,c)
        arrow(.705,.762,y,c)
        tile('city_ukiyoe_'+k,.772,y-.22,.214,.44)
    f.add_artist(plt.Line2D([.25,.71],[.49,.49],color='#cdd9d9',linewidth=1,transform=f.transFigure))
    f.savefig(out/'anatomy'/'routes.png',dpi=190,bbox_inches='tight',pad_inches=.025)
    plt.close(f)

def groups(out):
    with (out/'anatomy'/'groups.csv').open() as f:data=list(csv.DictReader(f))
    vals={(q['scene'],q['encoder']+q['residual']+q['decoder']):float(q['far_mae']) for q in data}
    keys=['000','100','010','001','110','101','011','111']
    names=['全固定','仅编码','仅残差','仅解码','编码+残差','编码+解码','残差+解码','全部重算']
    f,ax=plt.subplots(figsize=(10.4,3.45))
    f.subplots_adjust(left=.075,right=.992,top=.967,bottom=.163)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dce5e5',lw=.8)
    w=.34
    for scene,j,tag,color in [('city',-1,'游船',teal),('alt',1,'东方明珠',orange)]:
        x=np.arange(len(keys))+j*w/2
        y=[vals[scene,k] for k in keys]
        bars=ax.bar(x,y,w,color=color,label=tag)
        ax.bar_label(bars,labels=['%.2f'%v if v else '0' for v in y],fontsize=11,padding=2)
    ax.set_xticks(range(len(names)),names,fontsize=12)
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#b6cbce')
    ax.tick_params(length=0,pad=6)
    ax.set_ylabel('远端 RGB 平均绝对差',fontsize=14)
    ax.set_yticks([0,2,4,6,8],['0','2','4','6','8'],fontsize=12)
    ax.set_xlim(-.5,7.53)
    ax.set_ylim(0,9.25)
    ax.legend(ncol=2,frameon=False,loc='upper left',fontsize=13)
    f.savefig(out/'anatomy'/'groups.png',dpi=190,bbox_inches='tight',pad_inches=.055)
    plt.close(f)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'repeat')
    args=p.parse_args()
    plan(args.out)
    groups(args.out)

