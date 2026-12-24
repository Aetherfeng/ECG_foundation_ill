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
 p={'B8':a['Wminus'],'B9':a['M1']}
 for key in ['B0','B3','B7','B1','B2','B6','B4','B5']:
  file=D/f'{src}_{key}.npz'
  if key in ['B1','B2','B4','B5','B6'] and not file.exists():continue
  arr=[]
  for sp in parts:
   ix=a['split']==sp;ii=a['i'][ix];b=np.load(f'work/p8/{dst}_{sp}.npz')
   assert np.array_equal(Y[ix],b['y'][ii]) and np.array_equal(a['g'][ix],b['g'][ii])
   if key=='B0':
    med=np.load(f'work/p9/measure_{dst}_{sp}.npz')
    assert np.array_equal(med['ids'],b['ids'])
    z=med['x'][:,2:3].astype(float)
   elif key in ['B3','B7']:
    tag='M' if key=='B3' else 'N0'
    z=np.round(expit(np.load(d/f'{src}_{tag}_new.npz' if sp!='test' else d/f'{src}_{tag}.npz')[sp if sp!='test' else dst].astype(float)),4)
   else:z=np.load(file)[sp]
   arr.append(z[ii])
  p[key]=np.vstack(arr)
 assert np.array_equal(a['M1'],(a['Wminus']+a['R2'])/2)
 np.savez(D/f'{src}_pred.npz',**p,**{k:a[k] for k in ['g','i','split','y']})
 for key,z in p.items():
  assert np.isfinite(z).all()
  for j,t in enumerate(tasks):
   if key=='B0' and j!=1:continue
   y=Y[:,j];s=z[:,0 if key=='B0' else j]
   digest=hashlib.sha256(np.column_stack([y,s,g]).tobytes()).hexdigest()
   path=D/f'{src}_{key}_{t}_{digest}.npy'
   if path.exists():r=np.load(path)
   else:
    r=boot(y,s,B,3.5 if key=='B0' else .5)
    if key=='B0':r[:,2]=np.nan
    np.save(path,r)
   if key in ['B8','B9']:
    prev='M1' if key=='B9' else 'Wminus'
    np.testing.assert_allclose(r,np.load(d/f'boot_{src}_{t}_{prev}.npy'),atol=1e-10)
   results[src,key,t]=r
  if key!='B0':results[src,key,'Macro']=np.mean([results[src,key,t] for t in tasks],0)
  print(src,key,flush=True)
if len(results)!=74:sys.exit('waiting for heads')
rows=[];paired=[]
def ci(v):return [v[0],*np.quantile(v[1:],[.025,.975])] if np.isfinite(v[0]) else ['']*3
for src in [*dbs,'mean']:
 for j in range(10):
  k='B'+str(j)
  for t in (tasks+['Macro'] if j else ['LVH']):
   def fetch(m):return np.mean([results[s,m,t] for s in (dbs if src=='mean' else [src])],0)
   x=fetch(k)
   rows.append([src,k,t,*sum([ci(v) for v in x.T],[])])
   if j!=9:paired.append([src,k,t,*sum([ci(v) for v in (fetch('B9')-x).T],[])])
fields=' '.join(k+s for k in 'AUROC AP Brier Sens Spec'.split() for s in ['','_lo','_hi'])
write('metrics','source model task '+fields,rows)
write('B9_minus_reference','source reference task '+fields,paired)
