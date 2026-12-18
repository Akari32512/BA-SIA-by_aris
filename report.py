"""Regenerate tables, audit recorded rounds and draw figures without a GPU."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import csv

paper = Path('paper')
names = dict(dense='Dense',sia='SIA',tc='TC-SIA',matched='Matched',instant='Instant',ba='BA-SIA')
colors = ['#596776','#8B65AC','#CC7A15','#3384B6','#13836E','#CC3247']
groups = defaultdict(list)
for mode, count in [('main',36), ('extra',45)]:
    files = sorted(Path(mode).glob('*.csv'))
    assert len(files) == count
    for p in files:
        ds,seed,n,link,m,q = p.stem.split('-')
        a = np.genfromtxt(p,delimiter=',',names=True)
        assert np.array_equal(a['round'],np.arange(1,31)) and (a['test_size']==10000).all()
        assert np.isfinite(a.view(float)).all()
        if m in ('matched','ba','instant'):
            assert a['overruns'].sum()==0 and (a['bytes']<=a['allowance']).all()
        groups[ds,int(n),link,m,float(q)].append((int(seed),a))

def curves(key):
    rows = sorted(groups[key])
    assert [s for s,a in rows]==[11,22,33]
    return np.stack([a['correct']/100 for s,a in rows]), np.stack([a['bytes'].cumsum()/1e6 for s,a in rows])

with open('summary.csv','w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['dataset','nodes','link','method','q_if_local','accuracy_pct','sample_sd','MB','overrun_pct','seconds','hits','MB_at_hit_conditional','seed11','seed22','seed33'])
    for key in sorted(groups):
        ds,n,link,m,q=key
        acc,mb=curves(key)
        final=acc[:,-1]
        hit=acc >= (70 if ds=='MNIST' else 60)
        costs=[b[h][0] for b,h in zip(mb,hit) if h.any()]
        late=np.mean([a['overruns'].mean()/n*100 for _,a in groups[key]])
        sec=np.mean([a['seconds'].sum() for _,a in groups[key]])
        row=[ds,n,link,m,q if m in ('sia','tc') else '',final.mean(),final.std(ddof=1),mb[:,-1].mean(),late,sec,len(costs),np.mean(costs) if costs else '',*final]
        writer.writerow([round(float(v),5) if isinstance(v,float) else v for v in row])
        print(ds[:2],n,link,m,q,*[round(float(v),2) if v!='' else '-' for v in row[5:]])

plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(2,2,figsize=(7.0,4.25),layout='constrained')
for j,ds in enumerate(['MNIST','FashionMNIST']):
    for (m,label),color in zip(names.items(),colors):
        acc,mb=curves((ds,12,'mid',m,.025))
        for i,x in enumerate([np.arange(1,31),mb.mean(0)]):
            ax=axs[i,j]
            ax.plot(x,acc.mean(0),label=label,color=color,lw=1.45 if m=='ba' else 1.1,ls='--' if m in ('instant','dense') else '-')
            ax.set_xlabel(['Round','Cumulative payload (MB, log scale)'][i])
            if j==0: ax.set_ylabel('Test accuracy (%)')
            if i==0: ax.set_title(ds)
            else: ax.set_xscale('log')
            ax.grid(alpha=.18)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.075),ncol=6,frameon=False)
fig.savefig(paper/'curves.pdf',bbox_inches='tight',pad_inches=.03)

rates=np.random.default_rng(10011).uniform(5,15,(30,12))[:,0]
ema=rates[0]
smooth=[]
for x in rates:
    ema=.8*ema+.2*x
    smooth.append(min(x,ema))
fig,ax=plt.subplots(figsize=(3.34,1.7),layout='constrained')
for arr,label,c in [(rates,'Instant','#13836E'),(np.array(smooth),'BA-SIA','#CC3247')]:
    ax.plot(range(1,31),np.floor(arr*1e4/64),label=label,color=c,lw=1.15)
ax.set(xlabel='Round',ylabel='Allowed entries',xlim=(1,30),ylim=(0,2500))
ax.legend(frameon=False,ncol=2,loc='lower center')
fig.savefig(paper/'caps.pdf',bbox_inches='tight',pad_inches=.03)

with open('summary.csv') as src, (paper/'seedrows.tex').open('w') as dest:
    for row in csv.DictReader(src):
        method = names[row['method']]
        if row['q_if_local']:
            method += ' ' + format(100*float(row['q_if_local']), 'g') + r'\%'
        cells = [row['dataset'].replace('FashionMNIST','Fashion'),row['nodes'],row['link'],method]
        cells += [format(float(row[k]),'.2f') for k in ('seed11','seed22','seed33','MB','overrun_pct','seconds')]
        cells.append(row['hits']+'/3')
        print(' & '.join(cells)+r'\\',file=dest)
