"""Location of the intervention and the spatial footprint of a model response."""
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scale import NEAR, FAR, ROOT

mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC','DejaVu Sans'],
                     'text.color':'#173741','axes.unicode_minus':False})
def pic(p):
    return np.asarray(Image.open(str(p)+'.png').convert('RGB'),dtype=np.int16)

def roi(ax,box,c):
    l,t,r,b=box
    ax.add_patch(Rectangle((l,t),r-l,b-t,fill=False,edgecolor=c,lw=1.6))

def mechanism(out):
    fig,axes=plt.subplots(2,2,figsize=(10,3.8))
    fig.subplots_adjust(left=0,right=1,bottom=.06,top=.90,wspace=.045,hspace=.40)
    for i,(mode,title) in enumerate([('original','原片与测量框'),('native','正常生成'),('explicit','显式重算统计量'),('frozen','复用原片统计量')]):
        ax=axes.flat[i]
        if not i:
            ax.imshow(pic(out/'city')[:170].astype('uint8'))
            roi(ax,(18,12,370,113),'white')
        else:
            key='city_'+mode+'_'
            base,change=[pic(out/'control'/(key+z)) for z in ('base','blur')]
            diff=np.abs(base-change).mean(axis=-1)
            m=ax.imshow(diff[:170],cmap='inferno',vmin=0,vmax=35)
        roi(ax,NEAR['city'],'#00cbb3')
        roi(ax,FAR['city'],'#ff8235')
        ax.set_title(title,fontsize=14,pad=5)
        ax.set_axis_off()
    cb=fig.colorbar(m,cax=fig.add_axes([.27,-.025,.46,.038]),orientation='horizontal',extend='max')
    cb.set_ticks([0,5,10,15,20,25,30,35])
    cb.set_label('同一位置的输出差异（RGB 三通道绝对差的均值）',fontsize=12)
    fig.savefig(out/'figures'/'mechanism.png',dpi=200,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)

def cases(out):
    path=out/'transfer'
    fig,aa=plt.subplots(2,3,figsize=(10,4.95),gridspec_kw={'height_ratios':[356,480]})
    fig.subplots_adjust(top=.92,left=0,right=1,bottom=0,hspace=.035,wspace=.028)
    for i,name in enumerate(['dusk','bridge']):
        for j,(key,title) in enumerate([('','输入照片'),('_ukiyoe_gan','直接生成'),('_ukiyoe_select','选择性平滑后生成')]):
            ax=aa[i,j]
            ax.imshow(pic(path/(name+key)).astype('uint8'))
            if not i: ax.set_title(title,fontsize=14)
            if not j:
                for box,c in zip(AREAS[name][1:],['#047671','#fa7528','#ffe891']):
                    roi(ax,box,c)
            ax.set_axis_off()
    fig.savefig(out/'figures'/'transfer.png',dpi=195,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)

if __name__=='__main__':
    from transfer import SCENES as AREAS
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'repeat')
    out=p.parse_args().out
    (out/'figures').mkdir(exist_ok=True,parents=True)
    mechanism(out)
    cases(out)
