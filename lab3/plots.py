import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p
from pathlib import Path
import io
out=Path('results')
s=np.loadtxt(out/'samples.csv',delimiter=',',skiprows=1).T
f=np.genfromtxt(out/'flowers.csv',delimiter=',',skip_header=1,usecols=range(4))
g=f[:,2].reshape(3,50)
names=['setosa','versicolor','virginica']
colors=['#2364a2','#cf590d','#07806b']
p.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':11,'svg.fonttype':'none'})
def fig(n=1,h=3):
    return p.subplots(1,n,figsize=(9,h),layout='constrained')
def save(i,tips=None):
    p.savefig(out/f'{i}.png',dpi=200)
    if tips:
        buf=io.StringIO()
        p.savefig(buf,format='svg')
        svg=buf.getvalue().split('<svg',1)[1]
        for k,v in tips.items():
            tag=f'<g id="{k}">'
            assert tag in svg
            svg=svg.replace(tag,tag+f'<title>{v}</title>')
        (out/f'{i}.html').write_text('<meta charset="utf-8"><style>body{margin:4%;font:16px Arial}svg{width:100%;height:auto}g[id^=tip]:hover{opacity:.55}text{pointer-events:none}</style>Наведите курсор на элемент, чтобы увидеть значение.<svg'+svg)
    p.close()
for mode in [1,2]:
    F,axes=fig(3,3.1)
    for j,ax in enumerate(axes):
        x=s[j] if mode==1 else s[2]
        n=20 if mode==1 else [5,15,40][j]
        ax.hist(x,bins=n,range=(s.min(),s.max()),color=colors[j] if mode==1 else colors[2],edgecolor='white',linewidth=.5)
        ax.set(title='ABC'[j] if mode==1 else f'C, k = {n}',xlabel='Значение')
        if mode==1:
            ax.axvline(x.mean(),color='black',lw=2.6,label='Среднее')
            ax.axvline(np.median(x),color='#ec335a',ls='--',lw=1.8,label='Медиана')
            ax.set_ylim(0,200)
            if j==0: ax.legend(fontsize=8,loc='upper left')
    axes[0].set_ylabel('Число наблюдений')
    save(mode)
F,ax=fig(h=2.5)
counts=[len(x) for x in g]
bars=ax.bar(names,counts,color=colors,width=.52)
tips={}
for j,b in enumerate(bars):
    b.set_gid(f'tip{j}')
    tips[f'tip{j}']=f'{names[j]} — {counts[j]} из {sum(counts)}'
ax.bar_label(bars,labels=[f'{n} ({n/sum(counts):.1%})' for n in counts],padding=4)
ax.set(ylim=(0,64),ylabel='Число растений')
save(3,tips)
F,ax=fig(h=3.4)
boxes=ax.boxplot(list(g),whis=1.5,patch_artist=True,medianprops=dict(color='black',linewidth=2))
for box,col in zip(boxes['boxes'],colors):
    box.set_facecolor(col)
    box.set_alpha(.55)
ax.set_xticks([1,2,3],names)
ax.set_ylabel('Длина лепестка, см')
save(4)
F,ax=fig(h=3.6)
for x,name,col in zip(f.reshape(3,50,4),names,colors):
    ax.scatter(x[:,2],x[:,3],label=name,color=col,alpha=.72)
ax.set(xlabel='Длина лепестка, см',ylabel='Ширина лепестка, см')
ax.legend()
save(5)
F,ax=fig(h=4)
r=np.corrcoef(f.T)
labels=['Длина чашел.','Ширина чашел.','Длина леп.','Ширина леп.']
tips={}
for i,j in np.ndindex(4,4):
    v=r[i,j]
    k=f'tip{i}{j}'
    ax.add_patch(p.Rectangle((j-.5,i-.5),1,1,color=p.cm.RdBu((v+1)/2),gid=k))
    tips[k]=f'{labels[i]} × {labels[j]}   r = {v:.6f}'
    ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>.65 else 'black')
ax.set(xticks=range(4),yticks=range(4),xticklabels=labels,yticklabels=labels,xlim=(-.5,3.5),ylim=(3.5,-.5))
F.colorbar(p.cm.ScalarMappable(norm=p.Normalize(-1,1),cmap='RdBu'),ax=ax,label='r Пирсона')
save(6,tips)
for i,data,lab in [(7,s,'ABC'),(8,g,names)]:
    F,ax=fig()
    for x,name,col in zip(data,lab,colors):
        a,b=np.unique(x,return_counts=True)
        ax.step(np.r_[data.min()-.2,a,data.max()+.2],np.r_[0,b.cumsum()/len(x),1],where='post',label=name,color=col,lw=2)
    if i==8: ax.axvline(4,ls='--',color='grey')
    ax.set(xlabel='Значение' if i==7 else 'Длина лепестка, см',ylabel='Накопленная доля',ylim=(-.02,1.02))
    ax.legend()
    save(i)
F,axes=fig(2,3.4)
for ax,x,title,v in zip(axes,np.loadtxt(out/'bootstrap.csv',delimiter=',',skiprows=1).T,['Среднее','Медиана'],[g[0].mean(),np.median(g[0])]):
    ax.hist(x,bins=np.arange(1.355,1.566,.01),color=colors[0],edgecolor='white')
    ax.axvline(v,color=colors[1],label=f'Исходное {v:.3f}')
    ax.set(xlabel=title+', см',ylabel='Число повторов')
    ax.legend(loc='upper left',fontsize=9)
save(9)
