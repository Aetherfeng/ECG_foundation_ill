from pathlib import Path
import csv,torch,numpy as np
from torch import nn
from scipy.stats import rankdata
D=Path('work/v2');O=Path(__file__).parent
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
def auc(y,s):
 p=y==1;n=p.sum()
 return (rankdata(s)[p].sum()-n*(n+1)/2)/(n*(len(y)-n))
def head(mode,n):
 return nn.Linear(1024,n) if mode=='E0' else nn.Sequential(nn.Linear(1024,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,n))
def run(db,mode):
 def load(sp):
  a=np.load(D/f'{db}_{sp}.npz')
  return torch.tensor(a['X']),torch.tensor(a['Y']).float()
 X,Y=load('train');V,Z=load('val')
 mu=X.mean(0);sd=X.std(0).clamp_min(1e-6);X=(X-mu)/sd;V=(V-mu)/sd
 for cols in ([[0,1,2]] if mode=='E1' else [[0],[1],[2]]):
  torch.manual_seed(42)
  gen=torch.Generator().manual_seed(42)
  model=head(mode,len(cols))
  opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
  y=Y[:,cols];z=Z[:,cols].numpy()
  loss=nn.BCEWithLogitsLoss(pos_weight=(1-y).sum(0)/y.sum(0))
  best=-1
  for epoch in range(1,51):
   model.train()
   for i in torch.randperm(len(X),generator=gen).split(256):
    opt.zero_grad();L=loss(model(X[i]),y[i]);L.backward();opt.step()
   model.eval()
   with torch.no_grad():
    s=model(V).numpy()
    score=np.mean([auc(a,b) for a,b in zip(z.T,s.T)])
    assert np.isfinite(score)
    if score>best:
     best=score;at=epoch
     torch.save(dict(state=model.state_dict(),mu=mu,sd=sd,cols=cols,epoch=at),D/f'{db}_{mode}_{cols[0]}.pt')
    if epoch-at>=8:break
  print(db,mode,cols,at,best,flush=True)
  yield [db,mode,'+'.join(['CD','LVH','STD'][j] for j in cols),at,best]
if __name__=='__main__':
 with open(O/'selection.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('source model tasks epoch val_auc_or_macro'.split())
  for mode in ['E0','E1','E2']:
   for db in ['PTB','NB']:
    for row in run(db,mode):w.writerow(row);f.flush()
