import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

root=Path(__file__).resolve().parent
out=Path('/home/allanz/giyushino.github.io/site/files/dataloader')
mpl.rcParams.update({'svg.fonttype':'path','svg.hashsalt':'order-study','axes.unicode_minus':False})
ink,grey,base,blue,mid,sky='#1b2633','#5b6b7c','#5e7a9c','#0046b0','#0a7bf0','#2bb8f5'


def font(size,weight=400):
    return FontProperties(fname=root.parent/'loss-smoke-66220d7'/f'bricolage-{weight}.ttf',size=size)


def export(name,cols,rows):
    with (out/f'{name}.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(cols.split())
        w.writerows(rows)


def plot(title,xlabel,ylabel,ticks,labels,limits,yticks,curves,name):
    fig,ax=plt.subplots(figsize=(8.1,4.55))
    fig.subplots_adjust(left=.112,right=.966,bottom=.177,top=.806)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e3eaf2',lw=.95)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set(color='#b8c4d1',lw=.8)
    ax.tick_params(length=0,pad=6,colors=grey)
    ax.set_xticks(ticks,labels)
    ax.set_yticks(yticks)
    ax.set_ylim(limits)
    ax.margins(x=.035)
    for tick in [*ax.get_xticklabels(),*ax.get_yticklabels()]:
        tick.set_fontproperties(font(11))
    ax.set_xlabel(xlabel,fontproperties=font(12),color=ink,labelpad=9)
    ax.set_ylabel(ylabel,fontproperties=font(12),color=ink,labelpad=9)
    for label,y,color,style,marker in curves:
        ax.plot(ticks,y,label=label,color=color,ls=style,lw=2,marker=marker,
                ms=6.3,mec='#ffffff',mew=.85,clip_on=False)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.03),prop=font(11.3,600),
              frameon=False,labelcolor=ink,ncol=2,handlelength=2.25,columnspacing=2.25)
    path=out/f'{name}.svg'
    fig.savefig(path,metadata={'Date':None,'Title':title})
    path.write_text('\n'.join(s.rstrip() for s in path.read_text().splitlines())+'\n')
    fig.savefig(root/f'{name}.png',dpi=106)


trials=[json.loads(p.read_text()) for p in sorted((root/'small').glob('exposure*.json'))]
assert len(trials)==96
delays=trials[0]['delays']
arms=['random','related','exact']
scores=np.array([[[np.mean(t['scores'][k][i]) for k in arms] for i in range(len(delays))] for t in trials])
export('exposure','checkpoint batch intervening_steps random same_document exact',
       ([t['cut'],t['batch'],d,*scores[j,i]] for j,t in enumerate(trials) for i,d in enumerate(delays)))
control,related,exact=scores.mean(0).T
plot('How long does the benefit of one update last?', 'Intervening optimizer steps',
     'Reduction in loss (nats/token)',np.arange(len(delays)),delays,(0,.42),np.arange(0,.41,.1),
     [('Same passage',control-exact,blue,'-','o'),('Previous passage, same document',control-related,sky,'-','s')],'exposure')

small=[]
for p in sorted((root/'small').glob('6?-*.json')):
    r=json.loads(p.read_text())
    small.append([r['seed'],r['name'],r['clip'] or 'off',r['fixed'][7][1],r['fixed'][31][1],r['held'],r['clipped']])
assert len(small)==36
export('batch-study','seed order clip val_128 val_512 held_1024 clipped_fraction',small)

rows=[]
curves=[]
for mode,label,color,ls,marker in [('original','Documents only',ink,'-','o'),('within','Sequences within epochs',blue,'-','s'),
                                   ('global','Sequences across epochs',base,'--','^'),('rolling','Rolling 1,526',sky,'--','D')]:
    devs=[]
    for seed in [42,43,44]:
        folder=root/'large'/f'{seed}-{mode}'
        r=json.loads((folder/'result.json').read_text())
        events=json.loads((folder/'events.json').read_text())
        dev=[x['full_dev'] for x in events if 'full_dev' in x]
        losses=np.array([x['loss'] for x in events]).reshape(8,763)
        jump=np.abs(losses[1:,:16].mean(1)-losses[:-1,-16:].mean(1)).mean()
        assert np.argmin(dev)+1==r['selected'] and min(dev)==r['dev']
        devs.append(dev)
        rows.append([seed,mode,*dev,r['selected'],r['best_test'],r['final_test'],jump])
    curves.append((label,np.mean(devs,0)[2:],color,ls,marker))
export('replication-297m','seed order '+' '.join(f'dev_{i}' for i in range(1,9))+' best_epoch test_at_best_dev test_at_8 absolute_jump_16',rows)
plot('Validation loss on 50M DCLM tokens, 297M parameters','Epoch','Validation loss (nats/token)',
     np.arange(3,9),np.arange(3,9),(3.58,3.875),np.arange(3.6,3.86,.05),curves,'replication-297m')
