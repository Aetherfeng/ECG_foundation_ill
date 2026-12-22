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
nbprep=prepare
pt=list(csv.DictReader(open(W/'index.csv')))
archive=zipfile.ZipFile(W/'ptb.zip')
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

for r in pt:
 if r['split']!='test':seen[hashlib.sha256(read(r,'.dat')).digest()]=r['split']
sets={'full':pt,'ningbo':allrows}
tests={}
for name,rr in sets.items():
 rows=[r for r in rr if r['split']=='test' and r['CD']!='-1']
 fn=prepare if name=='full' else nbprep
 out=[]
 with torch.no_grad():
  for i in range(0,len(rows),32):
   x=np.stack(list(pool.map(fn,rows[i:i+32])))
   out.append(m(torch.from_numpy(x).cuda())[1].cpu())
 X=torch.cat(out)
 assert torch.isfinite(X).all()
 np.savez(W/(name+'_test.npz'),X=X.numpy(),ids=[r['ecg_id'] for r in rows])
 tests[name]=(X,np.array([int(r['CD']) for r in rows]),np.array([r.get('patient_id',r['ecg_id']) for r in rows]))
 print('test features',name,len(rows))
def curve(y,s,w):
 j=np.argsort(-s);k=np.r_[s[j][1:]!=s[j][:-1],True]
 p=np.cumsum((w*y)[j])[k];q=np.cumsum((w*(1-y))[j])[k]
 return p/p[-1],q/q[-1],p/np.maximum(1,p+q),s[j][k]
def metrics(y,s,w,th):
 a,b,c,d=curve(y,s,w)
 return [np.trapezoid(np.r_[0,a],np.r_[0,b]),np.diff(np.r_[0,a])@c,(w*y)@(s>=th)/(w@y),(w*(1-y))@(s<th)/(w@(1-y))]
result=[]
for name,rr in sets.items():
 while 'DONE '+name not in Path('outputs/'+name+'.log').read_text(encoding='utf-8-sig',errors='ignore'):time.sleep(15)
 ck=torch.load(W/(name+'.pt'),map_location='cpu',weights_only=True)
 def predict(x):
  return torch.nn.functional.linear((x-ck['mean'])/ck['std'],ck['head']['weight'],ck['head']['bias']).flatten().numpy()
 cache=np.load(W/(name+'.npz'))
 val={r['ecg_id']:int(r['CD']) for r in rr if r['split']=='val' and r['CD']!='-1'}
 j=[i for i,k in enumerate(cache['ids']) if k in val]
 y=np.array([val[cache['ids'][i]] for i in j])
 assert len(y)==len(val)
 a,b,c,d=curve(y,predict(torch.tensor(cache['X'][j])),np.ones(len(y)))
 th=d[(a-b).argmax()]
 for dest,(x,y,p) in tests.items():
  s=predict(x);u,g=np.unique(p,return_inverse=True);rng=np.random.default_rng(42)
  est=metrics(y,s,np.ones(len(y)),th)
  sim=[metrics(y,s,np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[g],th) for _ in range(1000)]
  print(name,dest,len(y),len(u),est)
  for key,v,(l,h) in zip(['AUROC','AP','Sensitivity','Specificity'],est,np.percentile(sim,[2.5,97.5],axis=0).T):
   result.append([name,dest,len(y),len(u),th,key,v,l,h])
  with open('outputs/results.csv','w',newline='') as f:
   w=csv.writer(f);w.writerow('source target records groups logit_threshold metric value lower upper'.split());w.writerows(result)

