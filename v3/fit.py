import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,numpy as np,csv,hashlib
from torch import nn
from pathlib import Path
from scipy.stats import rankdata
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
D=Path('work/v3');D.mkdir(exist_ok=True)
O=Path(__file__).parent
S=Path('work/CD_V1_LOCK/work')
dev='cuda'
seeds=[42,123,2025,3407,7777]
def data(db,sp):
 a=np.load(f'work/v2/{db}_{sp}.npz')
 return torch.tensor(a['X'],device=dev),torch.tensor(a['Y'],device=dev,dtype=torch.float32)
def check(db):
 if db=='PTB':
  ref={r['ecg_id']:(r['split'],int(r['CD']),r['patient_id']) for r in csv.DictReader(open(S/'index.csv')) if r['CD']!='-1'}
 else:ref={i:(sp,int(y),i) for i,s,y,q,sp in csv.reader(open(S/'nb_split.csv')) if sp!='excluded'}
 seen=set()
 for sp in ['train','val','test']:
  a=np.load(f'work/v2/{db}_{sp}.npz')
  assert set(a['ids'])=={i for i,r in ref.items() if r[0]==sp}
  assert len(a['ids'])==len(set(a['ids'])) and not seen.intersection(a['G'])
  seen.update(a['G'])
  assert all(ref[i]==(sp,y,g) for i,y,g in zip(a['ids'],a['Y'][:,0],a['G']))
  assert np.isfinite(a['X']).all() and np.isin(a['Y'],[0,1]).all()
for db in ['PTB','NB']:check(db)
with open(O/'runs.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('source seed arm params init_hash best_epoch val_cd_auc'.split())
 for db in ['PTB','NB']:
  X,Y=data(db,'train');V,Z=data(db,'val')
  mu=X.mean(0);sd=X.std(0).clamp_min(1e-6)
  X=(X-mu)/sd;V=(V-mu)/sd
  pos=Z[:,0].cpu().numpy()==1;n=pos.sum()
  loss=nn.BCEWithLogitsLoss(pos_weight=(1-Y).sum(0)/Y.sum(0),reduction='none')
  for seed in seeds:
   for arm,cols in enumerate([[0],[0,1],[0,2],[0,1,2]]):
    torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
    m=nn.Sequential(nn.Linear(1024,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,3))
    h=hashlib.sha256(torch.nn.utils.parameters_to_vector(m.parameters()).detach().numpy().tobytes()).hexdigest()
    if arm==0:h0=h
    assert h==h0
    m.to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    best=-1
    for epoch in range(1,51):
     m.train()
     for idx in torch.randperm(len(X),generator=gen).to(dev).split(256):
      opt.zero_grad();l=loss(m(X[idx]),Y[idx])[:,cols].mean();l.backward();opt.step()
     m.eval()
     with torch.no_grad():
      s=m(V)[:,0].cpu().numpy()
      score=(rankdata(s)[pos].sum()-n*(n+1)/2)/(n*(len(pos)-n))
      assert np.isfinite(score)
      if score>best:
       best=score;at=epoch
       torch.save(dict(state=m.state_dict(),mu=mu,sd=sd,epoch=at),D/f'{db}_{seed}_A{arm}.pt')
      if epoch-at>=8:break
    w.writerow([db,seed,'A'+str(arm),sum(p.numel() for p in m.parameters()),h,at,best]);f.flush()
    print(db,seed,arm,at,best,flush=True)
