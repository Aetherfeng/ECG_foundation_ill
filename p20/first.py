import numpy as np,csv
from pathlib import Path
from scipy.stats import rankdata
O=Path(__file__).parent
a=dict(np.load('work/p18/NB_all.npz'))
ids=np.concatenate([np.load(f'work/p8/PTB_{s}.npz')['ids'][a['i'][a['split']==s]] for s in ['train','val','test']])
order=ids.astype(int).argsort()
ix=order[np.unique(a['g'][order],return_index=True)[1]]
assert len(ix)==18188
rng=np.random.default_rng(42);y=a['y'][ix].astype(float)
p=[a[m][ix] for m in ['Wminus','M1']]
def auc(b):
 z=y[b];n=z.sum(0)
 return np.array([((rankdata(s[b],axis=0)*z).sum(0)-n*(n+1)/2)/(n*(len(z)-n)) for s in p])
r=np.array([auc(np.arange(len(ix)))]+[auc(rng.integers(len(ix),size=len(ix))) for i in range(2000)])
r=np.concatenate([r,r.mean(2,keepdims=True)],2)
with open(O/'one_per_patient.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('task B8 B9 delta lo hi'.split())
 for i,t in enumerate(['CD','LVH','STD','Macro']):
  d=r[:,1,i]-r[:,0,i];w.writerow([t,*r[0,:,i],d[0],*np.quantile(d[1:],[.025,.975])])
