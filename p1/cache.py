import csv,sys,time,zipfile,hashlib,ast,os
from pathlib import Path
import numpy as np,torch
from scipy.signal import medfilt,iirnotch,filtfilt,butter
from scipy.stats import rankdata
D=Path('work/CD_V1_LOCK/model')
sys.path.insert(0,str(D/'founder'))
from net1d import Net1D
src=(D/'founder/util.py').read_text(encoding='utf8')
node=next(n for n in ast.parse(src).body if getattr(n,'name','')=='filter_bandpass')
exec(ast.get_source_segment(src,node))
torch.manual_seed(42)
torch.set_num_threads(3)
W=D.parent/'work'
import io,concurrent.futures
from scipy.io import loadmat
tag='ningbo';full=True
zfile=zipfile.ZipFile(sys.argv[1])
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
pool=concurrent.futures.ThreadPoolExecutor(8)
nbprep=prepare
pt=list(csv.DictReader(open(W/'index.csv')))
archive=zipfile.ZipFile(Path('work/ptb.zip'))
root=next(s[:-len('ptbxl_database.csv')] for s in archive.namelist() if s.endswith('ptbxl_database.csv'))
def read(r,ext):
 name=r['filename_hr']+ext
 return archive.read(root+name) if full else (W/Path(name).name).read_bytes()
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



out=Path('work/p1');out.mkdir(exist_ok=True)
hooks={}
def capture(j):
 def hook(module,inputs,y): hooks[j]=y.detach().cpu().numpy()
 return hook
for j in (5,6): m.stage_list[j-1].register_forward_hook(capture(j))
for db,rr,fn in [('PTB',pt,prepare),('NB',allrows,nbprep)]:
 lookup={r['ecg_id']:r for r in rr}
 groups=set()
 for part in ['val','train','test']:
  ref=np.load(f'work/v2/{db}_{part}.npz')
  ids=ref['ids'];Z=ref['X'];Y=ref['Y'][:,0]
  assert not groups.intersection(ref['G']);groups.update(ref['G'])
  rows=[lookup[i] for i in ids]
  assert all(r['split']==part and int(r['CD'])==y for r,y in zip(rows,Y))
  for start in range(0,len(ids),1024):
   dest=out/f'{db}_{part}_{start}'
   if dest.exists():continue
   tmp=out/'chunk';tmp.mkdir(exist_ok=True)
   buffers={}
   with torch.inference_mode():
    for i in range(start,min(start+1024,len(ids)),32):
     x=np.stack(list(pool.map(fn,rows[i:i+32])))
     z=m(torch.from_numpy(x).cuda())[1].cpu().numpy()
     old=Z[i:i+len(x)]
     assert np.min((z*old).sum(1)/(np.linalg.norm(z,axis=1)*np.linalg.norm(old,axis=1)))>.99999
     for k,v in [(0,x),*hooks.items()]:
      assert np.isfinite(v).all()
      if k not in buffers:
       buffers[k]=np.lib.format.open_memmap(tmp/f'{k}.npy','w+',dtype='float32',shape=(min(1024,len(ids)-start),*v.shape[1:]))
       if start==0 and i==0:print(db,part,k,v.shape,flush=True)
      buffers[k][i-start:i-start+len(v)]=v
   buffers.clear()
   np.save(tmp/'ids.npy',ids[start:start+1024])
   tmp.rename(dest)
   print(db,part,start+min(1024,len(ids)-start),flush=True)
print('DONE')
