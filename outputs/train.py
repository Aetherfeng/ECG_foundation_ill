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
full='--full' in sys.argv
tag='full' if full else 'pilot'
rows=list(csv.DictReader(open(W/'index.csv')))
rows=[r for r in rows if r['CD']!='-1' and r['split']!='test']
if not full:rows=sum(([r for r in rows if r['split']=='train' and r['CD']==y][:32] for y in '01'),[])
else:
 print('Waiting for PTB-XL archive')
 while (W/'ptb.zip').stat().st_size<1839504686:time.sleep(30)
 archive=zipfile.ZipFile(W/'ptb.zip')
 root=next(s[:-len('ptbxl_database.csv')] for s in archive.namelist() if s.endswith('ptbxl_database.csv'))
 assert archive.read(root+'ptbxl_database.csv')==(W/'ptbxl_database.csv').read_bytes()
def read(r,ext):
 name=r['filename_hr']+ext
 return archive.read(root+name) if full else (W/Path(name).name).read_bytes()
torch.serialization.add_safe_globals([(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),type(np.dtype('int64'))])
state=torch.load(D/'founder.pth',map_location='cpu',weights_only=True)['state_dict']
m=Net1D(12,64,1,[64,160,160,400,400,1024,1024],[2,2,2,3,3,4,4],16,2,16,150,use_bn=False,use_do=False,return_features=True)
m.load_state_dict(state,strict=True)
m.requires_grad_(False).eval().cuda()
seen={}
def prepare(r):
 h=read(r,'.hea').decode().splitlines()
 assert h[0].split()[1:4]==['12','500','5000']
 a=[l.split() for l in h[1:13]]
 assert all(l[1]=='16' and l[2] in ('1000.0(0)/mV','1000(0)/mV','1000/mV') for l in a)
 order=[l[-1].upper() for l in a]
 data=read(r,'.dat')
 key=hashlib.sha256(data).digest()
 assert seen.setdefault(key,r['split'])==r['split']
 x=np.frombuffer(data,'<i2').reshape(5000,12).T
 assert all((x.sum(1)-[int(l[6]) for l in a])%65536==0)
 x=x[[order.index(t) for t in 'I II III AVR AVL AVF V1 V2 V3 V4 V5 V6'.split()]]/1000.
 x=filter_bandpass(x,500)
 assert np.isfinite(x).all() and x.std()>0
 return ((x-x.mean())/(x.std()+1e-8)).astype('float32')
Z=[]
with torch.no_grad():
 for i in range(0,len(rows),32):
  x=torch.from_numpy(np.stack([prepare(r) for r in rows[i:i+32]])).cuda()
  z=m(x)[1]
  assert torch.isfinite(z).all() and z.shape[1]==1024
  if i==0:assert torch.allclose(z,m(x)[1]) and z.std(0).mean()>0
  Z.append(z.cpu())
  if i%320==0:print('embedded',i+len(z))
X=torch.cat(Z)
np.savez(W/(tag+'.npz'),X=X.numpy(),ids=[r['ecg_id'] for r in rows])
Y=torch.tensor([float(r['CD']) for r in rows])
tr=torch.tensor([r['split']=='train' for r in rows])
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
   torch.save(dict(head=head.state_dict(),mean=torch.cat(Z)[tr].mean(0),std=torch.cat(Z)[tr].std(0).clamp_min(1e-6),epoch=epoch),W/(tag+'.pt'))
  if epoch-at>=8:break
print('DONE',tag,len(rows),at)

