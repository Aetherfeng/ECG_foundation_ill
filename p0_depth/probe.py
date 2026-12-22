import torch,numpy as np,csv
from torch import nn
from pathlib import Path
from scipy.stats import rankdata
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
D=Path('work/layers');O=Path(__file__).parent
seeds=[42,123,2025,3407,7777]
stages=['S3','S5','S7']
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

def load(db,sp):
 a=np.load(f'work/v2/{db}_{sp}.npz')
 ids=a['ids']; y=a['Y'][:,0];g=a['G']
 x={k:[] for k in stages}
 for start in range(0,len(ids),1024):
  with np.load(D/f'{db}_{sp}_{start}.npz') as part:
   assert np.array_equal(ids[start:start+1024],part['ids'])
   for k in stages:x[k].append(part[k])
 x={k:torch.from_numpy(np.concatenate(v)) for k,v in x.items()}
 assert np.allclose(x['S7'].numpy(),a['X'],rtol=1e-4,atol=1e-4)
 return x,y,g,ids
runs=[];raw=[];summary=[]
contrasts={'S3':[1,0,0],'S5':[0,1,0],'S7':[0,0,1],'S5-S3':[-1,1,0],'S7-S3':[-1,0,1],'S7-S5':[0,-1,1]}
for src in ['PTB','NB']:
 train,y,gtr,_=load(src,'train');val,z,gv,_=load(src,'val')
 assert not set(gtr)&set(gv)
 Y=torch.tensor(y).float()
 crit=nn.BCEWithLogitsLoss(pos_weight=(1-Y).sum()/Y.sum())
 for k in stages:
  mu=train[k].mean(0);sd=train[k].std(0).clamp_min(1e-6)
  X=(train[k]-mu)/sd;V=(val[k]-mu)/sd
  for seed in seeds:
   torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
   model=nn.Linear(X.shape[1],1);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
   best=-1
   for epoch in range(1,51):
    for j in torch.randperm(len(y),generator=gen).split(256):
     opt.zero_grad();loss=crit(model(X[j]).flatten(),Y[j]);loss.backward();opt.step()
    with torch.no_grad():
     score=auc(z,model(V).flatten().numpy())
     assert np.isfinite(score)
     if score>best:
      best=score;at=epoch
      torch.save(dict(state=model.state_dict(),mu=mu,sd=sd,epoch=epoch),D/f'{src}_{k}_{seed}.pt')
     if epoch-at>=8:break
   runs.append([src,k,seed,X.shape[1],at,best])
  print('trained',src,k,flush=True)
for src in ['PTB','NB']:
 for dst in ['PTB','NB']:
  x,y,g,ids=load(dst,'test')
  for sp in ['train','val']:assert not set(np.load(f'work/v2/{dst}_{sp}.npz')['G'])&set(g)
  u,g=np.unique(g,return_inverse=True)
  scores=np.empty((5,3,len(y)))
  for i,seed in enumerate(seeds):
   for j,k in enumerate(stages):
    ck=torch.load(D/f'{src}_{k}_{seed}.pt',weights_only=True)
    m=nn.Linear(x[k].shape[1],1);m.load_state_dict(ck['state'])
    with torch.no_grad():scores[i,j]=m((x[k]-ck['mu'])/ck['sd']).flatten().numpy()
  assert np.isfinite(scores).all()
  np.savez(D/f'{src}_to_{dst}.npz',scores=scores,ids=ids,seeds=seeds)
  group='internal' if src==dst else 'external'
  point=np.array([[auc(y,s) for s in z] for z in scores])
  for seed,v in zip(seeds,point):raw.append([src,dst,group,seed,*v])
  rng=np.random.default_rng(20261222)
  sw=rng.multinomial(5,[.2]*5,size=B)/5
  boot=np.zeros((B,3))
  for b in range(0,B,100):
   w=np.stack([np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[g] for _ in range(100)])
   if b==0:unit=np.ones((1,len(y)))
   for i in range(5):
    for arm in range(3):
     vals=bootstrap(y,scores[i,arm],w)
     if b==0:assert abs(bootstrap(y,scores[i,arm],unit)[0]-point[i,arm])<1e-10
     boot[b:b+100,arm]+=vals*sw[b:b+100,i]
  assert np.isfinite(boot).all()
  for name,c in contrasts.items():
   v=point@c
   row=[src,dst,group,name,v.mean(),v.std(ddof=1),*np.percentile(boot@c,[2.5,97.5]),int((v>0).sum()) if len(name)>2 else '']
   summary.append(row)
   if True:print(src,group,name,*[round(x,5) for x in row[4:8]],row[-1])

for fn,h,rr in [('runs','source stage seed channels epoch val_auc',runs),('seeds','source target group seed S3 S5 S7',raw),('results','source target group contrast mean sd low high positive_seeds',summary)]:
 with open(O/(fn+'.csv'),'w',newline='') as f:
  w=csv.writer(f);w.writerow(h.split());w.writerows(rr)
