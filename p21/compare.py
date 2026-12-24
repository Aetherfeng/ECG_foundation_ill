from pathlib import Path
import sys,numpy as np
o=Path(__file__).resolve().parent;d=Path("work/p18")
sys.path.insert(0,str(o.parent/"p142"))
from prepare import metrics,tasks,dbs
import csv
rng=np.random.default_rng(42)
def write(name,header,rows):
 with open(o/(name+'.csv'),'w',newline='') as fp:
  w=csv.writer(fp);w.writerow(header.split());w.writerows(rows)
def boot(y,s,B,cut):
 ix=np.argsort(-s);k=np.r_[s[ix][1:]!=s[ix][:-1],True]
 yy=y[ix]; ss=s[ix];out=[]
 for a in range(0,len(B),100):
  b=B[a:a+100,ix]
  def cum(x):return np.cumsum(x,1)[:,k]
  p=cum(b*yy);n=cum(b*(1-yy));P=p[:,-1];N=n[:,-1]
  dp=np.diff(p,axis=1,prepend=0);dn=np.diff(n,axis=1,prepend=0)
  out.append(np.stack([((p-.5*dp)*dn).sum(1)/P/N,(dp*p/np.maximum(1,p+n)).sum(1)/P,(b*(ss-yy)**2).sum(1)/(P+N),(b*(yy*(ss>=cut))).sum(1)/P,(b*((1-yy)*(ss<cut))).sum(1)/N],1))
 r=np.vstack(out)
 np.testing.assert_allclose(r[0,0],(rankdata(s)@y-y.sum()*(y.sum()+1)/2)/y.sum()/(len(y)-y.sum()),atol=1e-10)
 return r
from scipy.special import expit
from scipy.stats import rankdata
import hashlib
D=Path('work/p19')
results={}
for src,dst in [('PTB','NB'),('NB','PTB')]:
 a=dict(np.load(d/f'{src}_all.npz'))
 Y=a['y'].astype(float);assert len(Y)==(32281 if dst=='NB' else 20805)
 h,g=np.unique(a['g'],return_inverse=True)
 B=np.empty((2001,len(g)),dtype=np.int16);B[0]=1
 for i in range(1,2001):
  B[i]=np.bincount(rng.integers(len(h),size=len(h)),minlength=len(h))[g]
 parts=['train','val','test']
 p=np.load(D/f'{src}_pred.npz')
 for k in ['split','i','g','y']:np.testing.assert_array_equal(a[k],p[k])
 np.testing.assert_array_equal(a['M1'],p['B9'])
 np.testing.assert_array_equal((a['R2']+p['B8'])/2,p['B9'])
 z=(p['B7']+a['R2'])/2
 np.savez(f'work/p21/{src}.npz',scores=z,i=a['i'],split=a['split'])
 for m in ['B10','B9','B7']:
  for j,t in enumerate(tasks):
   y=Y[:,j];s=(z if m=='B10' else p[m])[:,j]
   if m=='B10':r=boot(y,s,B,.5)
   else:
    digest=hashlib.sha256(np.column_stack([y,s,g]).tobytes()).hexdigest()
    r=np.load(D/f'{src}_{m}_{t}_{digest}.npy')
   np.testing.assert_allclose(r[0,:3],metrics(y,s),atol=1e-10)
   assert np.isfinite(r).all()
   results[src,m,t]=r
  results[src,m,'Macro']=np.mean([results[src,m,t] for t in tasks],0)
 print(src,flush=True)
rows=[];paired=[]
for src in [*dbs,'mean']:
 for t in tasks+['Macro']:
  def fetch(m):return np.mean([results[s,m,t] for s in (dbs if src=='mean' else [src])],0)
  def pack(x):return [v for col in x.T for v in [col[0],*np.quantile(col[1:],[.025,.975])]]
  for m in ['B10','B9','B7']:
   rows.append([src,m,t,*pack(fetch(m))])
   if m!='B10':paired.append([src,m,t,*pack(fetch('B10')-fetch(m))])
fields=' '.join(k+s for k in 'AUROC AP Brier Sens Spec'.split() for s in ['','_lo','_hi'])
write('metrics','source model task '+fields,rows)
write('paired','source reference task '+fields,paired)
