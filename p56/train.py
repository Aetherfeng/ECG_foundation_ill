import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import copy,csv,itertools,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
from scipy.stats import rankdata
torch.set_num_threads(3)
D=Path('work/p56');D.mkdir(exist_ok=True)
O=Path(__file__).parent
dbs=['PTB','NB'];tasks=['CD','LVH','STD']
def auc(y,s):
 assert np.isfinite(s).all()
 n=y.sum()
 return (rankdata(s)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
def data(db,sp):
 with np.load(f'work/v2/{db}_{sp}.npz') as a:return a['ids'],a['Y'],a['G']
def branch(w):return nn.Sequential(nn.Linear(400,w),nn.GELU(),nn.Dropout(.2))
class Model(nn.Module):
 def __init__(self,name):
  super().__init__();self.name=name
  if name=='E0':self.head=nn.Linear(400,3);return
  if name=='E1':self.shared=branch(256)
  else:
   if name=='P4':self.shared=branch(128)
   a=branch(128 if name=='P4' else 256)
   self.private=nn.ModuleList([copy.deepcopy(a) for _ in tasks])
  self.head=nn.Linear(256,3)
 def forward(self,x):
  if self.name=='E0':return self.head(x)
  if self.name=='E1':return self.head(self.shared(x))
  z=torch.stack([m(x) for m in self.private],1)
  if self.name=='P4':z=torch.cat([self.shared(x)[:,None,:].expand(-1,3,-1),z],2)
  return (z*self.head.weight).sum(-1)+self.head.bias

torch.use_deterministic_algorithms(True)
O=Path(__file__).parent
def load(db,sp):
 ids,y,g=data(db,sp);blocks=[]
 for i in range(0,len(ids),1024):
  with np.load(f'work/layers/{db}_{sp}_{i}.npz') as a:
   assert np.array_equal(ids[i:i+1024],a['ids'])
   blocks.append([a[k] for k in ['S3','S5','S7']])
 return [torch.tensor(np.concatenate(t),device='cuda') for t in zip(*blocks)],torch.tensor(y,device='cuda',dtype=torch.float32)
class Gate(Model):
 def __init__(self,n):
  super().__init__('P4');self.kind=n
  if n=='B1':self.logits=nn.Parameter(torch.zeros(3))
  if n=='B2':
   self.g=nn.Sequential(nn.Linear(400,32),nn.GELU(),nn.Linear(32,3))
   nn.init.zeros_(self.g[-1].weight);nn.init.zeros_(self.g[-1].bias)
 def forward(self,x,mode='normal'):
  z=torch.stack([m(x) for m in self.private],1)
  s=self.shared(x)[:,None,:].expand(-1,3,-1)
  a=torch.sigmoid(self.logits.expand(len(x),3) if self.kind=='B1' else self.g(x))
  self.alpha=a.detach()
  if mode=='fixed':a=torch.full_like(a,.5)
  if mode=='shuffle':a=a[torch.randperm(len(x),generator=torch.Generator().manual_seed(42))]
  if mode=='no_shared':s=s*0
  if mode=='no_private':z=z*0
  a=a.unsqueeze(-1)
  return (torch.cat([2*a*s,2*(1-a)*z],2)*self.head.weight).sum(-1)+self.head.bias
def make(n):
 return Gate(n) if n in ['B1','B2'] else Model('E1' if n in ['A0','A1'] else 'P4')
rules={'A0':[(1,400)],'A1':[(2,400)],'A2':[(1,400)],'A3':[(2,400)],'A4':[(1,200),(2,200)],'A5':[(0,100),(1,150),(2,150)]}
def project(x,n,pca):
 return torch.cat([(x[j]-pca[j][0])@pca[j][1][:,:w] if j!=1 or w!=400 else x[j] for j,w in rules[n]],1)
def fit(db,n,rule):
 torch.manual_seed(42);gen=torch.Generator().manual_seed(42)
 model=make(n).cuda()
 X=project(train,rule,pca);mu=X.mean(0);sd=X.std(0).clamp_min(1e-6)
 X=(X-mu)/sd;V=(project(val,rule,pca)-mu)/sd
 opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
 crit=nn.BCEWithLogitsLoss(pos_weight=(1-Y).sum(0)/Y.sum(0),reduction='none')
 best=-1
 for epoch in range(1,51):
  model.train()
  for idx in torch.randperm(len(Y),generator=gen).to('cuda').split(256):
   opt.zero_grad(set_to_none=True);loss=crit(model(X[idx]),Y[idx]).mean(0).sum()
   loss.backward();opt.step()
  model.eval()
  with torch.no_grad():
   pred=model(V).cpu().numpy()
   scores=[float(auc(y,s)) for y,s in zip(Z.T,pred.T)]
   if scores[0]>best:
    best=scores[0];at=epoch
    ck=dict(state=copy.deepcopy(model.state_dict()),mu=mu,sd=sd,epoch=at,validation=scores,rule=rule,params=sum(p.numel() for p in model.parameters()))
   if epoch-at>=8:break
 torch.save(ck,D/f'{db}_{n}.pt')
 print(db,n,rule,at,best,flush=True)
 return ck
if __name__=='__main__':
 rows=[]
 for db in dbs:
  train,Y=load(db,'train');val,z=load(db,'val');Z=z.cpu().numpy()
  pca={}
  for j,x in enumerate(train):
   mu=x.mean(0);u=(x-mu).double()
   _,v=torch.linalg.eigh(u.T@u)
   pca[j]=(mu,v.flip(1).float())
  torch.save(pca,D/f'{db}_pca.pt')
  c={n:fit(db,n,n) for n in rules}
  best=max(['A2','A3','A4','A5'],key=lambda n:c[n]['validation'][0])
  c['B0']=c[best];torch.save(c[best],D/f'{db}_B0.pt')
  for n in ['B1','B2']:c[n]=fit(db,n,best)
  for n,k in c.items():rows.append([db,n,k['rule'],k['params'],k['epoch'],*k['validation']])
  with open(O/'selection.csv','w',newline='') as f:
   w=csv.writer(f);w.writerow('source model input_rule parameters epoch CD LVH STD'.split());w.writerows(rows)
 print('DONE')
