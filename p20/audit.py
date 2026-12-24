from pathlib import Path
import csv,json,numpy as np,hashlib
O=Path(__file__).parent
patients={r['ecg_id']:r['patient_id'] for r in csv.DictReader(open('work/ptbxl_database.csv'))}
audit={};seen={}
for db,src in [('PTB','NB'),('NB','PTB')]:
 groups=[];a=dict(np.load(f'work/p18/{src}_all.npz'))
 repeated=0
 for s in ['train','val','test']:
  b=dict(np.load(f'work/p8/{db}_{s}.npz'));ids=b['ids']
  if db=='PTB':
   assert all(patients[i]==g and float(g)>0 for i,g in zip(ids,b['g']))
  else:assert np.array_equal(ids,b['g'])
  groups.append(set(b['g']))
  k=a['split']==s;i=a['i'][k]
  for key in ['g','y']:assert np.array_equal(a[key][k],b[key][i])
  assert len(set(i))==len(i)
  wanted=set(ids);found=set()
  for j in range(0,len(np.load(f'work/v2/{db}_{s}.npz')['ids']),1024):
   p=Path(f'work/p1/{db}_{s}_{j}')
   for name,x in zip(np.load(p/'ids.npy'),np.load(p/'0.npy',mmap_mode='r')):
    if name not in wanted:continue
    found.add(name);h=hashlib.sha256(x).digest()
    if h in seen:repeated+=1
    seen[h]=(db,s)
  assert found==wanted
 assert not set(a['g'])&set(np.load(f'work/p14_llm/{db}_pilot.npz')['groups'])
 assert not set(a['g'])&set(np.load(f'work/p14_llm/{src}_test.npz')['groups'])
 overlaps=[len(groups[i]&groups[j]) for i,j in [(0,1),(0,2),(1,2)]]
 u,c=np.unique(a['g'],return_counts=True)
 audit[db]=dict(unit='patient' if db=='PTB' else 'record',n=len(a['g']),groups=len(u),multi=int((c>1).sum()),max_records=int(c.max()),split_overlap=overlaps,identical_preprocessed_all_splits=repeated)
 print(audit[db],flush=True)
(O/'audit.json').write_text(json.dumps(audit,indent=2))
