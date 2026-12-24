import numpy as np,torch,sys,copy
from torch import nn
from pathlib import Path
from scipy.stats import rankdata
from scipy.special import expit
D=Path('work/p19');O=Path(__file__).resolve().parent
torch.set_num_threads(4)
splits=['train','val','test']
def data(db,sp):return np.load(f'work/p8/{db}_{sp}.npz')
def chunks(db,sp,wave):
 ids=data(db,sp)['ids'];v=[];names=[]
 for i in range(0,len(np.load(f'work/v2/{db}_{sp}.npz')['ids']),1024):
  if wave:
   p=Path(f'work/p1/{db}_{sp}_{i}')
   names.extend(np.load(p/'ids.npy'));x=np.load(p/'0.npy')
   v.append(x.reshape(len(x),12,1000,5).mean(-1))
  else:
   a=np.load(f'work/layers/{db}_{sp}_{i}.npz');names.extend(a['ids']);v.append(a['S7'])
 mask=np.isin(names,ids);assert np.array_equal(np.array(names)[mask],ids)
 return np.concatenate(v)[mask]
def conv(a,b,k,s=1):return nn.Conv1d(a,b,k,s,k//2,bias=False)
class Residual(nn.Module):
 def __init__(self,a,b,s):
  super().__init__()
  self.main=nn.Sequential(conv(a,b,7,s),nn.BatchNorm1d(b),nn.ReLU(),conv(b,b,5),nn.BatchNorm1d(b))
  self.skip=nn.Identity() if a==b and s==1 else nn.Sequential(conv(a,b,1,s),nn.BatchNorm1d(b))
 def forward(self,x):return torch.relu(self.main(x)+self.skip(x))
class Inc(nn.Module):
 def __init__(self,a):
  super().__init__()
  self.b=conv(a,16,1) if a>16 else nn.Identity()
  self.c=nn.ModuleList([conv(min(a,16),16,k) for k in [39,19,9]])
  self.pool=nn.Sequential(nn.MaxPool1d(3,1,1),conv(a,16,1));self.bn=nn.BatchNorm1d(64)
 def forward(self,x):
  z=self.b(x);return torch.relu(self.bn(torch.cat([c(z) for c in self.c]+[self.pool(x)],1)))
class Block(nn.Module):
 def __init__(self,a):
  super().__init__();self.main=nn.Sequential(Inc(a),Inc(64),Inc(64));self.skip=nn.Sequential(conv(a,64,1),nn.BatchNorm1d(64))
 def forward(self,x):return torch.relu(self.main(x)+self.skip(x))
def model(tag):
 if tag=='B4':return nn.Sequential(conv(12,32,15,2),nn.BatchNorm1d(32),nn.ReLU(),Residual(32,32,1),Residual(32,64,2),Residual(64,64,1),Residual(64,128,2),Residual(128,128,1),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(128,3))
 return nn.Sequential(Block(12),Block(64),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(64,3))
def fit(src,dst,tag,X):
 torch.manual_seed(42);m=model(tag).cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.001)
 y=torch.tensor(data(src,'train')['y'],device='cuda',dtype=torch.float32)
 val=data(src,'val')['y'].astype(float)
 loss=nn.BCEWithLogitsLoss(pos_weight=(1-y).sum(0)/y.sum(0))
 best=-1
 @torch.no_grad()
 def pred(x):
  m.eval();return torch.cat([m(b) for b in x.split(128)]).cpu().numpy()
 for e in range(1,21):
  m.train()
  for i in torch.randperm(len(y),device='cuda').split(128):
   opt.zero_grad(set_to_none=True);l=loss(m(X[src,'train'][i]),y[i]);l.backward();opt.step()
  z=pred(X[src,'val']);r=rankdata(z,axis=0);n=val.sum(0)
  score=((np.sum(r*val,0)-n*(n+1)/2)/(n*(len(val)-n))).mean()
  print(src,tag,e,round(score,6),flush=True)
  if score>best:best=score;at=e;state=copy.deepcopy(m.state_dict())
  if e-at>=5:break
 m.load_state_dict(state);torch.save(state,D/f'{src}_{tag}.pt')
 np.savez(D/f'{src}_{tag}.npz',epoch=at,auc=best,**{s:expit(pred(X[dst,s]).astype(float)) for s in splits})
if __name__=='__main__':
 X={(d,s):torch.tensor(chunks(d,s,True),device='cuda') for d in ['PTB','NB'] for s in splits}
 for tag in ['B4','B5']:
  for src,dst in [('PTB','NB'),('NB','PTB')]:
   if not (D/f'{src}_{tag}.npz').exists():fit(src,dst,tag,X)
