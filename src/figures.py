"""Report exhibits made from measured CSVs and fixed-coordinate model outputs."""
from pathlib import Path
import csv, argparse
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC','DejaVu Sans'],
    'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#afbec3','text.color':'#1f343d','xtick.color':'#344b52','ytick.color':'#344b52'})
teal,orange = '#047671','#bb4d27'


def charts(out):
    dest=out/'figures'
    dest.mkdir(exist_ok=True)
    def data(name):
        with (out/(name+'.csv')).open() as f:
            return list(csv.DictReader(f))
    trace=data('trace')
    m={r['name']:r for r in data('metrics')}
    def export(fig,name):
        fig.savefig(dest/(name+'.png'), dpi=205, bbox_inches='tight',pad_inches=.025)
        plt.close(fig)
    def strip(name, labels, names, box, height=2, box2=None):
        fig,aa=plt.subplots(1+(box2 is not None),len(names),figsize=(10,height),squeeze=False)
        fig.subplots_adjust(left=0,bottom=0,top=1,right=1,wspace=.035,hspace=.06)
        for i,row in enumerate(aa):
            for j,ax in enumerate(row):
                x=np.asarray(Image.open(out/(names[j]+'.png')))
                l,t,r,b = box if i==0 else box2
                ax.imshow(x[t:b,l:r],interpolation='nearest')
                ax.axis('off')
                if i==0: ax.set_title(labels[j],fontsize=13,pad=5)
        export(fig,name)
    strip('windows',['原图','莫奈 GAN','莫奈 NST','浮世绘 GAN','浮世绘 NST'],
          ['city','city_monet_gan','city_monet_nst','city_ukiyoe_gan','city_ukiyoe_nst'],
          (165,298,313,410),1.5)
    strip('steps',['第 0 步','第 10 步','第 30 步','第 90 步','第 180 步'],
          ['city']+['steps/city_monet_nst_'+str(i) for i in (10,30,90)]+['city_monet_nst'],
          (338,57,560,217),1.38)
    strip('intervention',['原照片','直接生成','上下翻转后还原','局部平滑','加回 75%'],
          ['city','city_ukiyoe_gan','city_ukiyoe_ud','city_ukiyoe_blur','city_ukiyoe_r75'],
          (40,28,200,138),1.32)
    strip('detail',['原始 GAN','全图平滑','四向融合','选择性平滑'],
          ['city_ukiyoe_'+k for k in ['gan','global','fused','select']],
          (35,21,279,115),2.04,(143,301,387,395))
    fig,axes=plt.subplots(1,2,figsize=(9.8,2.48),layout='constrained')
    for ax,metric,caption in zip(axes,['style','content'],['风格误差（对数刻度）','内容误差']):
        for s,label,color in [('monet','莫奈',teal),('ukiyoe','浮世绘',orange)]:
            rows=[x for x in trace if x['name']=='city_'+s+'_nst']
            ax.plot([int(x['step']) for x in rows],[float(x[metric]) for x in rows],'-o',ms=3.5,label=label,color=color)
        if metric=='style': ax.set_yscale('log')
        ax.set_title(caption,loc='left',fontsize=12)
        ax.set_xticks([0,30,60,90,120,150,180])
        ax.grid(axis='y',alpha=.24)
        ax.set_xlabel('更新步数')
        ax.legend(frameon=False,ncol=2,fontsize=10,loc='upper right')
    export(fig,'loss')
    fig,ax=plt.subplots(figsize=(9.65,2.85),layout='constrained')
    for n,label,col,d in [('city','游船',teal,1),('alt','东方明珠',orange,-1)]:
        vals=[float(m[n+'_ukiyoe_'+k]['sky_dark_20_pct']) for k in ('blur','r25','r50','r75','gan')]
        xx=[0,25,50,75,100]
        ax.plot(xx,vals,marker='o' if d>0 else 's',ms=6,color=col,label=label,linewidth=2.3)
        for i,(x,y) in enumerate(zip(xx,vals)):
            shift=(0,9 if d==1 else -17)
            if i==0 and d<0: continue
            if i==1: shift=(-9 if d==1 else 12,8 if d<0 else -17)
            if i==2: shift=(0,-17 if d>0 else 9)
            ax.annotate(f'{y:.2f}',(x,y),textcoords='offset points',xytext=shift,ha='center',color=col,fontsize=10)
    ax.set_xticks(xx, [f'{i}%' for i in xx])
    ax.set_xlabel('加回的高频残差比例')
    ax.set_ylabel('天空暗点占比（%）')
    ax.set_ylim(-.95,7.4)
    ax.set_yticks([0,2,4,6])
    ax.grid(axis='y',alpha=.25)
    ax.legend(frameon=False,loc='upper left',ncol=2)
    export(fig,'dose')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'repeat')
    charts(p.parse_args().out)
