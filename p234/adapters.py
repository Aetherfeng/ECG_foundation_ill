import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import copy,csv,itertools,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
from scipy.stats import rankdata
torch.set_num_threads(3)
D=Path('work/p234');D.mkdir(exist_ok=True)
O=Path(__file__).parent
dbs=['PTB','NB'];tasks=['CD','LVH','STD']
def auc(y,s):
 assert np.isfinite(s).all()
 n=y.sum()
 return (rankdata(s)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
def data(db,sp):
 with np.load(f'work/v2/{db}_{sp}.npz') as a:return a['ids'],a['Y'],a['G']
def pooled(db,sp):
 ids,y,_=data(db,sp);xx=[]
 for i in range(0,len(ids),1024):
  with np.load(f'work/layers/{db}_{sp}_{i}.npz') as a:
   assert np.array_equal(a['ids'],ids[i:i+1024])
   xx.append(a['S5'])
 x=torch.tensor(np.concatenate(xx),device='cuda')
 assert x.shape==(len(y),400) and x.isfinite().all()
 return x,torch.tensor(y,dtype=torch.float32,device='cuda')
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
 def dist(self):
  return sum((a-b).square().sum() for p,q in itertools.combinations(self.private,2) for a,b in zip(p.parameters(),q.parameters()))
def fit(db,name,lam,X,Y,V,Z,mu,sd):
 torch.manual_seed(42);gen=torch.Generator().manual_seed(42)
 model=Model(name).cuda()
 opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
 crit=nn.BCEWithLogitsLoss(pos_weight=(1-Y).sum(0)/Y.sum(0),reduction='none')
 best=-1
 for epoch in range(1,51):
  model.train()
  for idx in torch.randperm(len(Y),generator=gen).to('cuda').split(256):
   opt.zero_grad(set_to_none=True)
   loss=crit(model(X[idx]),Y[idx]).mean(0).sum()
   if lam:loss=loss+lam*model.dist()
   loss.backward();opt.step()
  model.eval()
  with torch.no_grad():
   pred=model(V).cpu().numpy()
   scores=[auc(y,s) for y,s in zip(Z.T,pred.T)]
   if scores[0]>best:
    best=scores[0];at=epoch
    ck=dict(state=copy.deepcopy(model.state_dict()),mu=mu,sd=sd,epoch=at,validation=[float(x) for x in scores],lam=lam,params=sum(p.numel() for p in model.parameters()),distance=float(model.dist()) if name in ('P2','IND') else None)
   if epoch-at>=8:break
 print(db,name,lam,at,best,ck['distance'],flush=True)
 return ck
def run(phase):
 torch.use_deterministic_algorithms(True)
 rows=[]
 for db in dbs:
  x,y=pooled(db,'train');v,z=pooled(db,'val')
  mu=x.mean(0);sd=x.std(0).clamp_min(1e-6)
  x=(x-mu)/sd;v=(v-mu)/sd;z=z.cpu().numpy()
  for name in (['E0','E1','IND','P2'] if phase=='P2' else ['P4']):
   trials=[fit(db,name,lam,x,y,v,z,mu,sd) for lam in ([.001,.01,.1] if name=='P2' else [0.])]
   best=max(trials,key=lambda a:a['validation'][0])
   torch.save(best,D/f'{db}_{name}.pt')
   for r in trials:rows.append([db,name,r['lam'],r['epoch'],r['params'],*r['validation'],r['distance'],int(r is best)])
 with open(O/f'{phase}_selection.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('source model lambda epoch parameters CD LVH STD squared_distance chosen'.split());w.writerows(rows)
if __name__=='__main__':
 assert sys.argv[1] in ('P2','P4')
 run(sys.argv[1])
