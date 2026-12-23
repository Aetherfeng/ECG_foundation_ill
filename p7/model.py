import os,sys,csv,copy
from pathlib import Path
O=Path(__file__).parent
sys.path.insert(0,str(O.parent/'p234'))
from adapters import auc,pooled,data,torch,nn,np
D=Path('work/p7');D.mkdir(exist_ok=True);torch.use_deterministic_algorithms(True)
names={'PTB':'ptbxl','NB':'ningbo'}
def load(db,sp):
 ids,y,g=data(db,sp)
 with np.load(Path('work/tda_cache')/names[db]/'features.npz') as a:
  idx={v:i for i,v in enumerate(a['ids'])};j=[idx[i] for i in ids]
  ok=np.isfinite(a['T0'][j]).all(1)
  f={k:torch.tensor(a[k][j][ok],device='cuda') for k in ['T0','T1','T2','T3','RR']}
 f['S']=pooled(db,sp)[0][ok]
 return f,torch.tensor(y[ok],device='cuda',dtype=torch.float32),ids[ok],g[ok]
# mode, feature
spec={'C0':('linear','T0'),'C1':('mlp','T0'),'C2':('mlp','T1'),'C3':('mlp','T3'),'Cmax':('mlp','T2'),'R0':('mlp','RR'),
'F0':('solo',''),'F1':('solo','T0'),'F2':('hard',''),'F3':('hard','T0'),'F4':('private',''),'F5':('private','T0'),'F6':('private','T0'),
'FR':('private','RR'),'F5std':('private','T1'),'F5max':('private','T2'),'F5adj':('private','T3')}
def branch(d,w):return nn.Sequential(nn.Linear(d,w),nn.GELU(),nn.Dropout(.2))
class Net(nn.Module):
 def __init__(self,mode,n):
  super().__init__();self.mode=mode
  if mode in ['linear','mlp']:
   self.net=nn.Linear(n,1) if mode=='linear' else nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
   return
  self.top=nn.Sequential(nn.Linear(n,64),nn.ReLU()) if n else None
  d=400+64*int(n>0)
  self.shared=branch(d,128 if mode=='private' else 256)
  if mode=='private':
   b=branch(d,128)
   self.private=nn.ModuleList([copy.deepcopy(b) for _ in range(3)])
  self.head=nn.Linear(256,1 if mode=='solo' else 3)
 def forward(self,s,t):
  if self.mode in ['linear','mlp']:return self.net(t)
  x=torch.cat([s,self.top(t)],1) if self.top else s
  h=self.shared(x)
  if self.mode!='private':return self.head(h)
  z=torch.stack([b(x) for b in self.private],1)
  return (torch.cat([h[:,None,:].expand(-1,3,-1),z],2)*self.head.weight).sum(-1)+self.head.bias
def transform(f,stats=None):
 if stats is None:
  stats={}
  for k,x in f.items():
   mu=x.nanmean(0);x=torch.where(x.isfinite(),x,mu)
   stats[k]=(mu,x.std(0).clamp_min(1e-6))
 out={}
 for k,(mu,sd) in stats.items():
  x=(f[k]-mu)/sd
  out[k]=torch.where(torch.isnan(x),0.,x)
  assert out[k].isfinite().all()
 return out,stats
def inputs(f,name,db,sp):
 s=f['S'];k=spec[name][1];t=f[k] if k else s[:,:0]
 if name=='F6':
  rng=np.random.default_rng(42)
  # independent, reproducible substreams for each DB and split
  rng.bit_generator.advance((['PTB','NB'].index(db)*3+['train','val','test'].index(sp))*10**7)
  t=t[torch.tensor(rng.permutation(len(t)),device=t.device)]
 return s,t
def threshold(y,s):
 j=np.argsort(-s);k=np.r_[s[j][1:]!=s[j][:-1],True]
 return float(s[j][k][np.argmax(y[j].cumsum()[k]/y.sum()-(1-y[j]).cumsum()[k]/(1-y).sum())])
def train(db,name):
 torch.manual_seed(42);gen=torch.Generator().manual_seed(42)
 mode,k=spec[name];s,t=inputs(X,name,db,'train');v,u=inputs(V,name,db,'val')
 m=Net(mode,t.shape[1]).cuda();multi=mode in ['hard','private']
 y=Y if multi else Y[:,:1]
 loss=nn.BCEWithLogitsLoss(pos_weight=(1-y).sum(0)/y.sum(0),reduction='none')
 opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
 best=-1
 for e in range(1,51):
  m.train()
  for j in torch.randperm(len(y),generator=gen).cuda().split(256):
   opt.zero_grad(set_to_none=True);l=loss(m(s[j],t[j]),y[j]).mean(0).sum();l.backward();opt.step()
  m.eval()
  with torch.no_grad():pred=m(v,u).cpu().numpy()
  score=float(auc(Z[:,0],pred[:,0]))
  if score>best:
   best=score;at=e
   ck=dict(epoch=e,val=best,state=copy.deepcopy(m.state_dict()),params=sum(p.numel() for p in m.parameters()),thresholds=[threshold(a,b) for a,b in zip(Z.T,pred.T)])
  if e-at>=8:break
 print(db,name,at,best,flush=True)
 torch.save(ck,D/f'{db}_{name}.pt')
 return [db,name,mode,k,at,best,ck['params']]
if __name__=='__main__':
 rows=[]
 for db in names:
  X,Y,_,_=load(db,'train');V,z,_,_=load(db,'val');Z=z.cpu().numpy()
  X,stats=transform(X);V,_=transform(V,stats);torch.save(stats,D/f'{db}_stats.pt')
  for name in spec:rows.append(train(db,name))
  for dst in names:
   test,_,ids,_=load(dst,'test');test,_=transform(test,stats);P={}
   for name,(mode,k) in spec.items():
    s,t=inputs(test,name,dst,'test')
    ck=torch.load(D/f'{db}_{name}.pt',weights_only=True)
    m=Net(mode,t.shape[1]).cuda();m.load_state_dict(ck['state']);m.eval()
    with torch.no_grad():P[name]=m(s,t).cpu().numpy()
   np.savez(D/f'{db}_{dst}.npz',ids=ids,**P)
 with open(O/'selection.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('db model mode topology epoch val_CD params'.split());w.writerows(rows)
 print('DONE')
