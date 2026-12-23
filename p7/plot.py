from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
O=Path(__file__).parent
r=pd.read_csv(O/'paired.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','text.color':'#172b47','xtick.color':'#334155','ytick.color':'#334155'})
fig,axes=plt.subplots(1,2,figsize=(12,5.6))
fig.subplots_adjust(left=.19,right=.975,bottom=.21,top=.76,wspace=.15)
for j,(ax,src) in enumerate(zip(axes,['PTB','NB'])):
 sub=r[(r.source==src)&(r.target!=src)&(r.task=='CD')&(r.model=='F5')]
 pairs=[('all','F4'),('all','F6'),('all','FR'),('no_AFL','F4'),('AFL','F4')]
 ax.axvline(0,color='#94a3b8',ls='--')
 for i,(group,ref) in enumerate(pairs):
  row=sub[(sub.group==group)&(sub.reference==ref)]
  if row.empty:ax.text(.002,4-i,'Too few cases',va='center',color='#64748b');continue
  v=row.iloc[0];c='#087d78' if not j else '#2c59aa'
  ax.plot([v.low,v.high],[4-i]*2,color=c,lw=2);ax.scatter(v.delta,4-i,color=c,s=42,zorder=5)
  ax.text(v.delta,4-i+.19,f'{v.delta:+.4f}',ha='center',fontsize=9)
 ax.set_yticks(range(4,-1,-1),['vs S5 only','vs shuffled topology','vs rhythm features','vs S5 / no AFL code','vs S5 / AFL code'] if j==0 else ['']*5)
 ax.tick_params(axis='y',length=0);ax.set_ylim(-.5,4.6);ax.set_title(['PTB-XL → Ningbo','Ningbo → PTB-XL'][j],fontweight='bold',pad=14)
 ax.grid(axis='x',alpha=.13);ax.set_xlabel('Paired change in CD AUROC')
lim=max(max(abs(v) for v in ax.get_xlim()) for ax in axes)
for ax in axes:ax.set_xlim(-lim,lim)
fig.text(.035,.91,'Does beat-wise topology improve CD transfer?',fontsize=18,fontweight='bold')
fig.text(.035,.845,'F5 combines S5 and the mean H1 Betti curve. Positive values favor F5.',fontsize=11)
fig.text(.035,.045,'Seed 42    |    95% paired bootstrap intervals    |    2,000 resamples    |    AFL = atrial flutter code',color='#475569')
fig.savefig(O/'transfer.png',dpi=180)

