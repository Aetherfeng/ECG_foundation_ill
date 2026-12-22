import torch,numpy as np,csv,ast
from torch import nn
from pathlib import Path
from scipy.stats import rankdata
torch.set_num_threads(4)
D=Path('work/v3');O=Path(__file__).parent;S=Path('work/CD_V1_LOCK/work')
runs=list(csv.DictReader(open(O/'runs.csv')))
seeds=sorted({int(r['seed']) for r in runs})
assert len(seeds)==5 and len(runs)==40 and len(set(r['params'] for r in runs))==1
B=2000
def auc(y,s):
 n=y.sum()
 return (rankdata(s)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
def bootstrap(y,s,w):
 # Weighted concordance, with half credit for tied pairs.
 j=s.argsort();v=s[j];k=np.r_[0,np.flatnonzero(np.diff(v))+1]
 p=np.add.reduceat(w[:,j]*y[j],k,axis=1)
 q=np.add.reduceat(w[:,j]*(1-y[j]),k,axis=1)
 return (p*(q.cumsum(1)-.5*q)).sum(1)/(p.sum(1)*q.sum(1))
raw=[];summary=[];counts=[]
contrasts={'A0':[1,0,0,0],'A1':[0,1,0,0],'A2':[0,0,1,0],'A3':[0,0,0,1],
 'A1-A0':[-1,1,0,0],'A2-A0':[-1,0,1,0],'A3-A0':[-1,0,0,1],'A3-A1':[0,-1,0,1],'A3-A2':[0,0,-1,1],'A1-A2':[0,1,-1,0],'interaction':[1,-1,-1,1]}
for src,dst in [('PTB','NB'),('NB','PTB')]:
 a=np.load(f'work/v2/{dst}_test.npz')
 X=torch.tensor(a['X']);Y=a['Y'][:,0];G=a['G']
 if dst=='NB':af={i for i,s,d in csv.reader(open(S/'nb.csv')) if '164890007' in d.split(';')}
 else:af={r['ecg_id'] for r in csv.DictReader(open(S/'ptbxl_database.csv')) if 'AFLT' in ast.literal_eval(r['scp_codes'])}
 flag=np.isin(a['ids'],list(af))
 P=np.empty((5,4,len(Y)))
 for i,seed in enumerate(seeds):
  for arm in range(4):
   ck=torch.load(D/f'{src}_{seed}_A{arm}.pt',map_location='cpu',weights_only=True)
   m=nn.Sequential(nn.Linear(1024,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,3))
   m.load_state_dict(ck['state']);m.eval()
   with torch.no_grad():P[i,arm]=m((X-ck['mu'])/ck['sd'])[:,0].numpy()
 assert np.isfinite(P).all()
 np.savez(D/f'{src}_external.npz',P=P,ids=a['ids'],seeds=seeds)
 for group,mask in [('all',np.ones(len(Y),bool)),('AFL',flag),('no_AFL_code',~flag)]:
  y=Y[mask];u,g=np.unique(G[mask],return_inverse=True);scores=P[:,:,mask]
  counts.append([src,dst,group,len(y),len(u),y.sum(),len(y)-y.sum()])
  if min(y.sum(),len(y)-y.sum())<10:continue
  point=np.array([[auc(y,s) for s in z] for z in scores])
  for seed,v in zip(seeds,point):raw.append([src,dst,group,seed,*v])
  rng=np.random.default_rng(20261222)
  sw=rng.multinomial(5,[.2]*5,size=B)/5
  boot=np.zeros((B,4))
  for b in range(0,B,100):
   w=np.stack([np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[g] for _ in range(100)])
   if b==0:unit=np.ones((1,len(y)))
   for i in range(5):
    for arm in range(4):
     vals=bootstrap(y,scores[i,arm],w)
     if b==0:assert abs(bootstrap(y,scores[i,arm],unit)[0]-point[i,arm])<1e-10
     boot[b:b+100,arm]+=vals*sw[b:b+100,i]
  assert np.isfinite(boot).all()
  for name,c in contrasts.items():
   v=point@c
   row=[src,dst,group,name,v.mean(),v.std(ddof=1),*np.percentile(boot@c,[2.5,97.5]),int((v>0).sum()) if len(name)>2 else '']
   summary.append(row)
   if group!='no_AFL_code' or len(name)==2:print(src,group,name,*[round(x,5) for x in row[4:8]],row[-1])
for fn,h,rr in [('subgroups','source target group n groups positive negative',counts),('seeds','source target group seed A0 A1 A2 A3',raw),('external','source target group contrast mean sd low high positive_seeds',summary)]:
 with open(O/(fn+'.csv'),'w',newline='') as f:
  w=csv.writer(f);w.writerow(h.split());w.writerows(rr)
