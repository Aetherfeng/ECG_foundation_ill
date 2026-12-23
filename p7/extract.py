import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,csv,time,io,json,zipfile,warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.io import loadmat
from wfdb.processing import xqrs_detect
from gtda.homology import VietorisRipsPersistence
O=Path(__file__).parent;D=Path('work/tda_cache');W=Path('work/CD_V1_LOCK/work')
grid=np.linspace(0,np.sqrt(12),50)
leads='I II III AVR AVL AVF V1 V2 V3 V4 V5 V6'.split()
def init(db,path):
 global z,prefix,vr
 z=zipfile.ZipFile('work/ptb.zip' if db=='PTB' else path)
 prefix=next(s[:-len('ptbxl_database.csv')] for s in z.namelist() if s.endswith('ptbxl_database.csv')) if db=='PTB' else ''
 vr=VietorisRipsPersistence(metric='euclidean',homology_dimensions=(1,),n_jobs=1)
def raw(db,path):
 h=[s.split() for s in z.read(prefix+path+'.hea').decode().splitlines() if s.strip()]
 assert h[0][1:4]==['12','500','5000']
 a=h[1:13];order=[s[-1].upper() for s in a]
 assert all(l[2] in ('1000.0(0)/mV','1000(0)/mV','1000/mV') and l[4]=='0' for l in a)
 x=np.frombuffer(z.read(prefix+path+'.dat'),'<i2').reshape(5000,12).T if db=='PTB' else loadmat(io.BytesIO(z.read(path+'.mat')))['val']
 assert x.shape==(12,5000) and np.isfinite(x).all()
 return x[[order.index(k) for k in leads]].astype(float)/1000
def extract(r):
 db,i,sp,path=r;t=time.perf_counter();x=raw(db,path)
 errors=[]
 def detect(j):
  if np.ptp(x[j])==0:return []
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore',RuntimeWarning)
    p=xqrs_detect(sig=x[j],fs=500,verbose=False)
   return sorted(set(int(v) for v in p if 150<=v<=4850))
  except (ValueError,IndexError,ZeroDivisionError,FloatingPointError) as e:
   errors.append([j,type(e).__name__]);return []
 p=detect(1);lead=1;fallback=len(p)<5
 if fallback:
  for j in range(12):
   if j==1:continue
   q=detect(j)
   if len(q)>len(p):lead,p=j,q
 n=min(15,len(p));b=np.zeros((15,50),np.float32);flat=0
 if n:
  a=np.stack([x[:,v-150:v+150].T for v in p[:15]])
  span=np.ptp(a,axis=1,keepdims=True);flat=int((span==0).sum())
  a=(a-a.min(axis=1,keepdims=True))/np.where(span==0,1,span)
  assert a.shape==(n,300,12) and a.min()>=0 and a.max()<=1
  diag=vr.fit_transform(a)
  assert np.all(diag[:,:,2]==1)
  for j,d in enumerate(diag):
   b[j]=((d[:,0,None]<=grid)&(grid<d[:,1,None])).sum(0)
   if sys.argv[1]=='pilot':
    assert np.array_equal(b[j],[sum(float(u)<=e<float(v) for u,v,_ in d) for e in grid])
  assert not b[:,0].any() and not b[:,-1].any()
 return (i,sp,leads[lead],p,fallback,errors,flat,time.perf_counter()-t),b
def chunk(rows):
 a=[extract(r) for r in rows];return [v for v,b in a],np.stack([b for v,b in a])
def job(pool,rows,dest):
 if dest.exists():
  with np.load(dest) as a:assert [r[0] for r in json.loads(str(a['meta']))]==[r[1] for r in rows]
  return
 parts=list(pool.map(chunk,[rows[j:j+4] for j in range(0,len(rows),4)]))
 meta=sum([r for r,b in parts],[])
 tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,meta=json.dumps(meta),b=np.concatenate([b for r,b in parts]));tmp.replace(dest)
def finish(db,d,rows,files):
 import pandas as pd
 lookup={r[1]:j for j,r in enumerate(rows)}
 meta=[None]*len(rows);stack=np.zeros((len(rows),15,50),np.float32)
 for f in files:
  with np.load(f) as a:
   for m,b in zip(json.loads(str(a['meta'])),a['b']):
    j=lookup[m[0]];assert meta[j] is None and rows[j][2]==m[1];meta[j]=m;stack[j]=b
 assert all(meta)
 tab=pd.DataFrame(meta,columns=['id','split','lead','peaks','fallback','errors','flat','seconds'])
 tab['detected']=tab.peaks.map(len);n=np.minimum(tab.detected.to_numpy(),15);mask=np.arange(15)<n[:,None]
 tab['success']=n>0;tab['single']=n==1;tab['count']=n;tab['errors']=tab.errors.map(json.dumps)
 tab[['id','lead','peaks']].to_parquet(d/'r_peaks.parquet',index=False)
 tab.drop(columns='peaks').to_parquet(d/'index.parquet',index=False)
 mean=stack.sum(1)/np.maximum(n[:,None],1)
 std=np.sqrt((((stack-mean[:,None,:])**2)*mask[:,:,None]).sum(1)/np.maximum(n[:,None],1))
 delta=(np.abs(np.diff(stack,axis=1))*mask[:,1:,None]).sum(1)/np.maximum(n[:,None]-1,1)
 rr=[]
 for p in tab.peaks:
  v=np.diff(p)*2.
  rr.append([60000/v.mean() if len(v) else np.nan,min(len(p),15),v.std() if len(v)>1 else np.nan])
 arrays=dict(betti_stack=stack,valid_beat_mask=mask,beat_count=n)
 for k,v in arrays.items():np.save(d/(k+'.npy'),v)
 pooled=dict(T0=mean,T1=np.c_[mean,std],T2=np.c_[mean,std,stack.max(1)],T3=np.c_[mean,std,delta],RR=np.array(rr))
 for v in pooled.values():v[n==0]=np.nan
 np.savez(d/'features.npz',ids=np.array(tab.id.tolist()),**{k:v.astype('f') for k,v in pooled.items()})
 return [db,len(n),int((n==0).sum()),int((n==1).sum()),int(tab.fallback.sum()),int((tab.errors!='[]').sum()),int((tab.flat>0).sum()),float(n.mean()),int(((n>0)&(stack.sum((1,2))==0)).sum()),float(tab.seconds.mean())]
if __name__=='__main__':
 mode,path=sys.argv[1:3];assert mode in ['pilot','full']
 D.mkdir(exist_ok=True);qc=[]
 cfg=dict(seed=42,fs=500,lead='II',fallback_below=5,window=[-150,150],max_beats=15,normalization='beat lead minmax; constant to zero',homology=[1],metric='euclidean',grid=grid.tolist(),workers=10)
 (D/'extraction_config.json').write_text(json.dumps(cfg,indent=2))
 for db,name in [('PTB','ptbxl'),('NB','ningbo')]:
  d=D/name;d.mkdir(exist_ok=True)
  loc={r['ecg_id']:r['filename_hr'] for r in csv.DictReader(open(W/'index.csv'))} if db=='PTB' else {r[0]:r[1][:-4] for r in csv.reader(open(W/'nb_split.csv'))}
  rows=[(db,str(i),sp,loc[i]) for sp in ['train','val','test'] for i in np.load(f'work/v2/{db}_{sp}.npz')['ids']]
  assert len(rows)==len(set(r[1] for r in rows))
  idx=np.random.default_rng(42).choice(sum(r[2]=='train' for r in rows),100,replace=False)
  sample=[rows[j] for j in idx];skip=set(idx);rest=[r for j,r in enumerate(rows) if j not in skip]
  pilot=d/'pilot.npz';files=[pilot];start=time.perf_counter()
  with ProcessPoolExecutor(10,initializer=init,initargs=(db,path)) as pool:
   if mode=='pilot':
    job(pool,sample,pilot)
    with np.load(pilot) as a:
     meta=json.loads(str(a['meta']));print(db,len(meta),np.mean([m[-1] for m in meta]),time.perf_counter()-start,sum(not m[3] for m in meta),sum(m[4] for m in meta),a['b'].max(),sum(bool(m[5]) for m in meta),flush=True)
    continue
   assert pilot.exists()
   for j in range(0,len(rest),256):
    dest=d/f'block{j}.npz';job(pool,rest[j:j+256],dest);files.append(dest)
    print(db,min(len(rows),356+j),round(time.perf_counter()-start),flush=True)
  qc.append(finish(db,d,rows,files));print(qc[-1])
 if qc:
  with open(O/'qc.csv','w',newline='') as f:
   w=csv.writer(f);w.writerow('db n failed single fallback detection_errors flat_window mean_beats valid_zero_stack mean_worker_seconds'.split());w.writerows(qc)
 print('DONE')

