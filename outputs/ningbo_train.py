import csv,sys,time,zipfile,hashlib,ast,os
from pathlib import Path
import numpy as np,torch
from scipy.signal import medfilt,iirnotch,filtfilt,butter
from scipy.stats import rankdata
D=Path('model')
sys.path.insert(0,str(D/'founder'))
from net1d import Net1D
src=(D/'founder/util.py').read_text(encoding='utf8')
node=next(n for n in ast.parse(src).body if getattr(n,'name','')=='filter_bandpass')
exec(ast.get_source_segment(src,node))
torch.manual_seed(42)
torch.set_num_threads(3)
W=Path('work')
import io,concurrent.futures
from scipy.io import loadmat
tag='ningbo';full=True
zfile=zipfile.ZipFile('work/ecg-arrhythmia-1.0.0.zip')
allrows=[dict(ecg_id=i,path=s,CD=y,split=sp) for i,s,y,q,sp in csv.reader(open(W/'nb_split.csv')) if sp!='excluded']
rows=[r for r in allrows if r['split']!='test']
torch.serialization.add_safe_globals([(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),type(np.dtype('int64'))])
state=torch.load(D/'founder.pth',map_location='cpu',weights_only=True)['state_dict']
m=Net1D(12,64,1,[64,160,160,400,400,1024,1024],[2,2,2,3,3,4,4],16,2,16,150,use_bn=False,use_do=False,return_features=True)
m.load_state_dict(state,strict=True)
m.requires_grad_(False).eval().cuda()
def prepare(r):
 x=loadmat(io.BytesIO(zfile.read(r['path'][:-3]+'mat')))['val'].astype(float)/1000.
 x=filter_bandpass(x,500)
 assert np.isfinite(x).all() and x.std()>0
 return ((x-x.mean())/(x.std()+1e-8)).astype('float32')
pool=concurrent.futures.ThreadPoolExecutor(5)
Z=[]
with torch.no_grad():
 for i in range(0,len(rows),32):
  x=torch.from_numpy(np.stack(list(pool.map(prepare,rows[i:i+32])))).cuda()
  z=m(x)[1]
  assert torch.isfinite(z).all() and z.shape[1]==1024
  if i==0:assert torch.allclose(z,m(x)[1]) and z.std(0).mean()>0
  Z.append(z.cpu())
  if i%320==0:print('embedded',i+len(z))
X=torch.cat(Z)
np.savez(W/(tag+'.npz'),X=X.numpy(),ids=[r['ecg_id'] for r in rows])
Y=torch.tensor([float(r['CD']) for r in rows])
tr=torch.tensor([r['split']=='train' for r in rows])
raw=X
X=(X-X[tr].mean(0))/X[tr].std(0).clamp_min(1e-6)
head=torch.nn.Linear(1024,1)
opt=torch.optim.AdamW(head.parameters(),lr=.001)
loss=torch.nn.BCEWithLogitsLoss(pos_weight=(1-Y[tr]).sum()/Y[tr].sum())
best=-1
for epoch in range(1,51):
 idx=torch.where(tr)[0]
 for j in idx[torch.randperm(len(idx))].split(256):
  opt.zero_grad()
  l=loss(head(X[j]).flatten(),Y[j]);l.backward();opt.step()
 with torch.no_grad():
  pred=head(X).flatten()
  L=loss(pred[tr],Y[tr]).item()
  assert np.isfinite(L)
  if full:
   pos=Y[~tr].numpy()==1;n=pos.sum()
   score=(rankdata(pred[~tr].numpy())[pos].sum()-n*(n+1)/2)/(n*(len(pos)-n))
  else:score=-L
  print(epoch,'loss',round(L,6),'val_auc',score if full else 'unused')
  if score>best or epoch==1:
   best=score;at=epoch
   torch.save(dict(head=head.state_dict(),mean=raw[tr].mean(0),std=raw[tr].std(0).clamp_min(1e-6),epoch=epoch),W/(tag+'.pt'))
  if epoch-at>=8:break
print('DONE',tag,len(rows),at)

