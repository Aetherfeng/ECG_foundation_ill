from adapters import *
import time
sys.path.insert(0,str(O.parent/'p1'))
from fit import build
torch.backends.cudnn.allow_tf32=True
maps={'H0':([0,0,0],[0,0,0]),'H1':([0,1,2],[0,1,2]),'H2':([0,0,0],[0,1,2]),'H3':([0,1,0],[0,1,2])}
class Hierarchy(nn.Module):
 def __init__(self,base,db,name):
  super().__init__()
  self.a,self.b=maps[name]
  self.s6=nn.ModuleList([copy.deepcopy(base.stage_list[5]) for _ in set(self.a)])
  self.s7=nn.ModuleList([copy.deepcopy(base.stage_list[6]) for _ in set(self.b)])
  self.heads=nn.ModuleList()
  for t in range(3):
   c=torch.load(f'work/v2/{db}_E0_{t}.pt',map_location='cpu',weights_only=True)
   assert c['cols']==[t]
   h=nn.Linear(1024,1);h.load_state_dict(c['state']);self.heads.append(h)
   if t==0:
    self.register_buffer('mu',c['mu']);self.register_buffer('sd',c['sd'])
   else:assert torch.equal(self.mu,c['mu']) and torch.equal(self.sd,c['sd'])
  self.requires_grad_(True)
  for m in self.modules():
   if isinstance(m,nn.BatchNorm1d):m.requires_grad_(False)
 def forward(self,x):
  z=[s(x) for s in self.s6]
  v=[(s(z[self.a[i]]).mean(-1)-self.mu)/self.sd for i,s in enumerate(self.s7)]
  return torch.cat([h(v[self.b[i]]) for i,h in enumerate(self.heads)],1)
def batches(db,sp,rng=None):
 ids,y,_=data(db,sp)
 order=list(range(0,len(y),1024))
 if rng is not None:rng.shuffle(order)
 for j in order:
  d=Path('work/p1')/f'{db}_{sp}_{j}'
  assert np.array_equal(np.load(d/'ids.npy'),ids[j:j+1024])
  x=torch.from_numpy(np.load(d/'5.npy')).cuda()
  assert x.shape==(min(1024,len(y)-j),400,79)
  b=torch.tensor(y[j:j+len(x)],device='cuda',dtype=torch.float32)
  if rng is not None:
   idx=torch.tensor(rng.permutation(len(x)),device='cuda')
   x,b=x[idx],b[idx]
  yield x,b
@torch.inference_mode()
def predict(model,db,sp):
 model.eval()
 return torch.cat([model(u) for x,_ in batches(db,sp) for u in x.split(32)]).cpu().numpy()
def train(base,db,name):
 torch.manual_seed(42);rng=np.random.default_rng(42)
 m=Hierarchy(base,db,name).cuda()
 params=[p for p in m.parameters() if p.requires_grad]
 opt=torch.optim.AdamW([dict(params=[p for s in (m.s6,m.s7) for p in s.parameters() if p.requires_grad],lr=1e-6),dict(params=m.heads.parameters(),lr=.0001)],weight_decay=.01,fused=True)
 y=torch.tensor(data(db,'train')[1],device='cuda',dtype=torch.float32)
 val=data(db,'val')[1]
 loss=nn.BCEWithLogitsLoss(pos_weight=(1-y).sum(0)/y.sum(0),reduction='none')
 start=time.monotonic();winner=-1;history=[];steps=0
 for epoch in [1,2]:
  m.train()
  for x,b in batches(db,'train',rng):
   for j in range(0,len(x),128):
    opt.zero_grad(set_to_none=True)
    n=len(b[j:j+128])
    for k in range(j,j+n,32):
     a=x[k:k+32];l=loss(m(a),b[k:k+32]).sum()/n
     l.backward()
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step();steps+=1
   if steps==8 or steps%64==0:print(db,name,epoch,steps,round(time.monotonic()-start),flush=True)
  assert all(any(p.grad is not None for p in s.parameters()) for s in [*m.s6,*m.s7,*m.heads])
  pred=predict(m,db,'val')
  scores=[float(auc(a,b)) for a,b in zip(val.T,pred.T)]
  history.append(scores)
  print('validation',db,name,epoch,scores,round(time.monotonic()-start),flush=True)
  if scores[0]>winner:
   winner=scores[0]
   ck=dict(state={k:t.detach().cpu().clone() for k,t in m.state_dict().items()},epoch=epoch,params=sum(p.numel() for p in params),validation=scores)
 ck.update(history=history)
 tmp=D/'best.tmp';torch.save(ck,tmp);tmp.replace(D/f'{db}_{name}.pt')
if __name__=='__main__':
 base,_=build()
 base=base.cpu();del _
 for name in ['H1','H2','H3','H0']:
  for db in dbs:
   if not (D/f'{db}_{name}.pt').exists():train(base,db,name)
 print('DONE')
