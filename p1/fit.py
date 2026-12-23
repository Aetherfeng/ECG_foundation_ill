import csv,sys,time,hashlib,os
from pathlib import Path
import torch,numpy as np
from torch import nn
from scipy.stats import rankdata
torch.set_num_threads(2)
torch.backends.cudnn.allow_tf32=True
D=Path('work/p1')
O=Path(__file__).parent
seeds=[42,123,2025,3407,7777]
sources=['PTB','NB']
modeldir=Path('work/CD_V1_LOCK/model')
sys.path.insert(0,str(modeldir/'founder'))
from net1d import Net1D
torch.serialization.add_safe_globals([(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),type(np.dtype('int64'))])
def auc(y,s):
 n=y.sum()
 assert np.isfinite(s).all()
 return (rankdata(s)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
def get(db,sp):
 a=np.load(f'work/v2/{db}_{sp}.npz')
 return a['Y'][:,0],a['ids'],a['G']
def build():
 with open(modeldir/'founder.pth','rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997'
 state=torch.load(modeldir/'founder.pth',map_location='cpu',weights_only=True)['state_dict']
 m=Net1D(12,64,1,[64,160,160,400,400,1024,1024],[2,2,2,3,3,4,4],16,2,16,150,use_bn=False,use_do=False,return_features=True)
 m.load_state_dict(state)
 return m.cuda().eval(),state
def streams(db,sp,layer,rng=None):
 y,ids,g=get(db,sp)
 chunks=list(range(0,len(y),1024))
 if rng is not None:rng.shuffle(chunks)
 for start in chunks:
  p=D/f'{db}_{sp}_{start}'
  assert np.array_equal(np.load(p/'ids.npy'),ids[start:start+1024])
  x=torch.from_numpy(np.load(p/f'{layer}.npy')).cuda()
  labels=torch.as_tensor(y[start:start+len(x)],device='cuda',dtype=torch.float32)
  if rng is not None:
   idx=torch.tensor(rng.permutation(len(x)),device='cuda')
   x=x[idx];labels=labels[idx]
  yield x,labels
def save(obj,path):
 tmp=path.with_suffix('.tmp')
 torch.save(obj,tmp);tmp.replace(path)
def warm(src,seed):
 ck=torch.load(f'work/layers/{src}_S7_{seed}.pt',map_location='cpu',weights_only=True)
 h=nn.Linear(1024,1);h.load_state_dict(ck['state'])
 return h,ck['mu'],ck['sd']
def run(m,state,src,arm,seed):
 path=D/f'{src}_F{arm}_{seed}.pt'
 if path.exists():return
 start=time.monotonic()
 torch.manual_seed(seed);rng=np.random.default_rng(seed)
 layer=[None,6,5,0][arm]
 m.load_state_dict(state);m.requires_grad_(False)
 mods=([m.first_conv] if layer==0 else [])+list(m.stage_list[layer:])
 net=nn.Sequential(*([m.first_conv,m.first_activation] if layer==0 else []),*m.stage_list[layer:]).requires_grad_(True)
 # This checkpoint disables BN and dropout. Do not optimize inactive BN modules.
 for mod in net.modules():
  if isinstance(mod,nn.BatchNorm1d):mod.requires_grad_(False)
 params=[p for p in net.parameters() if p.requires_grad]
 h,mu,sd=warm(src,seed);h=h.cuda();mu=mu.cuda();sd=sd.cuda()
 def forward(x):return h((net(x).mean(-1)-mu)/sd).flatten()
 opt=torch.optim.AdamW([dict(params=params,lr=1e-6),dict(params=h.parameters(),lr=1e-4)],weight_decay=.01,fused=True)
 y,_,_=get(src,'train');v,_,_=get(src,'val')
 loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y)-y.sum())/y.sum(),device='cuda',dtype=torch.float32))
 best=-1;steps=0;history=[]
 for epoch in (1,2):
  net.train()
  for x,b in streams(src,'train',layer,rng):
   for j in range(0,len(x),128):
    opt.zero_grad(set_to_none=True)
    n=len(b[j:j+128])
    for k in range(j,j+n,32):
     a=x[k:k+32]
     l=loss(forward(a),b[k:k+32])*len(a)/n
     l.backward()
    torch.nn.utils.clip_grad_norm_(params+list(h.parameters()),1.,error_if_nonfinite=True)
    opt.step();steps+=1
   if steps==8 or steps%64==0:print(src,arm,seed,epoch,steps,round(time.monotonic()-start,1),flush=True)
  net.eval()
  with torch.no_grad():pred=torch.cat([forward(a) for x,_ in streams(src,'val',layer) for a in x.split(32)]).cpu().numpy()
  score=auc(v,pred);history.append(score)
  print('val',src,arm,seed,epoch,score,round(time.monotonic()-start),flush=True)
  if score>best:
   best=score
   winner=dict(net={k:t.detach().cpu().clone() for k,t in net.state_dict().items()},head={k:t.detach().cpu().clone() for k,t in h.state_dict().items()},epoch=epoch,auc=score)
 assert all(any(p.grad is not None for p in module.parameters()) for module in mods)
 winner.update(history=history,steps=steps,params=sum(p.numel() for p in params)+1025)
 save(winner,path)
def ready(src):
 return all((D/f'{src}_{sp}_{j}').exists() for sp in ['train','val'] for j in range(0,len(get(src,sp)[0]),1024))
if __name__=='__main__':
 while not ready('PTB'):time.sleep(10)
 m,state=build()
 for src in sources:
  while not ready(src):time.sleep(15)
  for seed in seeds:
   for arm in (1,2,3):run(m,state,src,arm,seed)
 print('TRAINED')
