from pathlib import Path
import hashlib,json,sys,csv,torch,numpy as np
root=Path(sys.argv[1]).resolve()
for name,expected in json.loads((root/'sha256.json').read_text()).items():
 if name.startswith('input/'):continue
 with (root/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected,name
W=root/'work'
pt=list(csv.DictReader(open(W/'index.csv')))
nb=[dict(ecg_id=i,CD=y,split=sp) for i,s,y,q,sp in csv.reader(open(W/'nb_split.csv')) if sp!='excluded']
tests={};sets={'full':pt,'ningbo':nb}
for name,rr in sets.items():
 for suffix,parts in [('',{'train','val'}),('_test',{'test'})]:
  a=np.load(W/(name+suffix+'.npz'))
  rows=[r for r in rr if r['split'] in parts and r['CD']!='-1']
  assert list(a['ids'])==[r['ecg_id'] for r in rows]
  assert a['X'].shape==(len(rows),1024) and np.isfinite(a['X']).all()
  if suffix:tests[name]=(torch.tensor(a['X']),np.array([int(r['CD']) for r in rows]),np.array([r.get('patient_id',r['ecg_id']) for r in rows]))
def curve(y,s,w):
 j=np.argsort(-s);k=np.r_[s[j][1:]!=s[j][:-1],True]
 p=np.cumsum((w*y)[j])[k];q=np.cumsum((w*(1-y))[j])[k]
 return p/p[-1],q/q[-1],p/np.maximum(1,p+q),s[j][k]
def metrics(y,s,w,th):
 a,b,c,d=curve(y,s,w)
 return [np.trapezoid(np.r_[0,a],np.r_[0,b]),np.diff(np.r_[0,a])@c,(w*y)@(s>=th)/(w@y),(w*(1-y))@(s<th)/(w@(1-y))]
result=[]
for name,rr in sets.items():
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

ref=list(csv.reader(open(root/'outputs/results.csv')))[1:]
assert len(ref)==len(result)==16
for a,b in zip(ref,result):
 assert a[:4]==list(map(str,b[:4])) and a[5]==b[5]
 np.testing.assert_allclose(np.array(a[6:],float),b[6:],atol=1e-7,rtol=0)
 assert abs(float(a[4])-b[4])<1e-6
print('PASS: hashes, feature order, 16 estimates and 32 CI endpoints')
