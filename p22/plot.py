"""Rebuild audit plot from aggregate CSVs."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
def read(f):
    with open(O/(f+'.csv')) as h:return list(csv.DictReader(h))
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.right':False,'axes.spines.top':False})
fig,axes=plt.subplots(2,2,figsize=(11,7.3))
curves=read('curves');rows=read('paired')
for i,(s,title) in enumerate([('PTB','Germany'),('NB','Ningbo')]):
    ax=axes[0,i]
    for m,label,color in [('extended','Original, up to 200','#555555'),('combo' if i==0 else 'residual','Selected','#205981')]:
        r=[x for x in curves if x['source']==s and x['config']==m and x['expert']=='M' and x['seed']=='42']
        ax.plot([int(x['epoch']) for x in r],[float(x['macro']) for x in r],label=label,color=color)
    ax.axvline(50,ls=':',color='#ac512d',label='Old limit')
    ax.set_title(title+' training: medical MLP, seed 42')
    ax.set_xlabel('Epoch');ax.set_ylabel('Validation Macro-AUROC')
    ax.legend(frameon=False,fontsize=8,loc='lower right')
    ax=axes[1,i]
    ax.set_title(['Germany to Ningbo','Ningbo to Germany'][i]+'   |   External evaluation')
    ax.axvline(0,color='.5',lw=.8)
    for k,(m,ref,col) in enumerate([('B9plus','B9','#205981'),('B9plus','B8plus','#ac512d')]):
        for j,t in enumerate(['Macro','STD','LVH','CD']):
            r=next(x for x in rows if x['source']==s and x['model']==m and x['ref']==ref and x['task']==t)
            v,l,u=[float(r[key]) for key in ['dAUROC','low','high']]
            ax.errorbar(v,j+.18*(k-.5),xerr=[[v-l],[u-v]],fmt='os'[k],color=col,capsize=3,
                        label=['B9+ minus B9','B9+ minus B8+'][k] if j==0 else None)
    ax.set_yticks(range(4),['Macro','STD','LVH','CD'])
    ax.set_xlabel('AUROC difference and paired 95% interval')
    ax.set_ylim(-.45,3.45)
limits=[a.get_xlim() for a in axes[1]]
for a in axes[1]:a.set_xlim(min(l[0] for l in limits),max(l[1] for l in limits))
fig.legend(*axes[1,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
fig.tight_layout(rect=(0,.05,1,1))
fig.savefig(O/'audit.png',dpi=180)
