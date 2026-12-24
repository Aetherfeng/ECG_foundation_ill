import csv,numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
o=Path(__file__).parent
def rows(f):return list(csv.DictReader(open(o/(f+'.csv'))))
def sel(f,**kw):return [r for r in rows(f) if all(r[k]==v for k,v in kw.items())]
with open(o/'stability.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('source task B8_mean B9_mean B9_sd delta_mean delta_min delta_max wins'.split())
 for t in ['LVH','Macro','CD','STD']:
  def x(d):return np.array([[float(r['AUROC']) for r in sel('seeds',task=t,source=d,model=m)] for m in ['B8','B9']])
  for d,z in [('PTB',x('PTB')),('NB',x('NB')),('mean',(x('PTB')+x('NB'))/2)]:
   h=z[1]-z[0];w.writerow([d,t,*z.mean(1),z[1].std(ddof=1),h.mean(),h.min(),h.max(),(h>0).sum()])
for f in ['dca','bins']:
 fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
 for i,d in enumerate(['PTB','NB']):
  for j,t in enumerate(['CD','LVH','STD']):
   a=ax[i,j];a.set_title(['Germany to Ningbo','Ningbo to Germany'][i]+' | '+t)
   for m,c in [('B8','#2563a6'),('B9','#cd5120')]:
    for mode,ls in [('raw','--'),('platt','-')]:
     r=sel(f,source=d,task=t,model=m,mode=mode)
     def col(k):return np.array([float(v[k]) for v in r])
     if f=='dca':a.plot(col('threshold'),col('net_benefit'),ls,color=c,label=m+' '+mode)
     else:a.plot(col('predicted'),col('observed'),ls,marker='.',color=c,label=m+' '+mode)
   if f=='dca':
    a.axhline(0,color='gray',label='None');a.set_ylim(bottom=-.02);a.set_autoscale_on(False);a.plot(col('threshold'),col('all'),':',color='black',label='All');a.set(xlabel='Threshold',ylabel='Net benefit')
   else:a.plot([0,1],[0,1],':',color='black');a.set(xlabel='Mean score',ylabel='Observed label fraction')
   a.grid(alpha=.2)
   if i==0 and j==0:a.legend(fontsize=8)
 fig.savefig(o/(f+'.png'),dpi=150)
