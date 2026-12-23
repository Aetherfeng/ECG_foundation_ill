from pathlib import Path
import numpy as np,pandas as pd,csv,json
O=Path(__file__).parent
D=Path('work/tda_cache')
rows=[]
for db,dirname in [('PTB','ptbxl'),('NB','ningbo')]:
 d=D/dirname
 tab=pd.read_parquet(d/'index.parquet')
 p=pd.read_parquet(d/'r_peaks.parquet')
 b=np.load(d/'betti_stack.npy');mask=np.load(d/'valid_beat_mask.npy');n=np.load(d/'beat_count.npy')
 a=np.load(d/'features.npz')
 assert np.array_equal(p.id,tab.id) and np.array_equal(a['ids'],tab.id) and tab.id.is_unique
 assert b.shape==(len(tab),15,50) and b.dtype==np.float32
 assert (mask.sum(1)==n).all() and not b[~mask].any() and not b[:,:,[0,-1]].any()
 assert (b>=0).all() and (b==b.round()).all() and np.array_equal(mask,n[:,None]>np.arange(15))
 assert np.array_equal(np.minimum(p.peaks.map(len),15),n)
 for j,peaks in enumerate(p.peaks):
  assert (np.diff(peaks)>0).all() and all(150<=r<=4850 for r in peaks)
 for k in ['T0','T1','T2','T3']:
  v=a[k];assert np.isnan(v[n==0]).all() and np.isfinite(v[n>0]).all()
 for j in np.random.default_rng(42).choice(np.flatnonzero(n>1),200,replace=False):
  x=b[j,:n[j]].astype(float)
  assert np.allclose(a['T0'][j],x.mean(0))
  assert np.allclose(a['T1'][j],np.r_[x.mean(0),x.std(0)])
  assert np.allclose(a['T2'][j],np.r_[x.mean(0),x.std(0),x.max(0)])
  assert np.allclose(a['T3'][j],np.r_[x.mean(0),x.std(0),np.abs(np.diff(x,axis=0)).mean(0)])
 seen=set()
 for sp in ['train','val','test']:
  idx=tab.split==sp;ref=np.load(f'work/v2/{db}_{sp}.npz')
  assert np.array_equal(tab.id[idx],ref['ids']) and not seen.intersection(ref['G'])
  seen.update(ref['G'])
  for y in [0,1]:
   v=n[idx][ref['Y'][:,0]==y]
   rows.append([db,sp,y,len(v),int((v==0).sum()),int((v==1).sum()),v.mean()])
 print(db,len(tab),'PASS')
pd.DataFrame(rows,columns='db split CD n failed single mean_beats'.split()).to_csv(O/'coverage.csv',index=False)
