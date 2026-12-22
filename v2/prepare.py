from pathlib import Path
import csv,ast,collections,hashlib,json
import numpy as np
root=Path('work/CD_V1_LOCK')
W=root/'work'
D=Path('work/v2')
O=Path(__file__).parent
D.mkdir(exist_ok=True)
for n,h in json.loads((root/'sha256.json').read_text()).items():
 if n.startswith('work/'):
  with (root/n).open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==h
pt=list(csv.DictReader(open(W/'index.csv')))
nb=[dict(ecg_id=i,split=sp,CD=y) for i,s,y,q,sp in csv.reader(open(W/'nb_split.csv')) if sp!='excluded']
P={r['ecg_id']:ast.literal_eval(r['scp_codes']) for r in csv.DictReader(open(W/'ptbxl_database.csv'))}
N={i:dict.fromkeys(c.split(';')) for i,s,c in csv.reader(open(W/'nb.csv'))}
audit=[];extra=[]
for db,key,rows,labels,codes in [('PTB','full',pt,P,['LVH','STD_']),('NB','ningbo',nb,N,['164873001','429622005'])]:
 for c in codes:
  a=[d for d in labels.values() if c in d]
  print(db,c,len(a),collections.Counter(d[c] for d in a))
  extra.append([db,c,len(a),sum('NORM' in d for d in a),sum('426783006' in d for d in a),sum('164890007' in d for d in a),str(dict(collections.Counter(d[c] for d in a)))])
 groups=[]
 for suff,parts in [('',('train','val')),('_test',('test',))]:
  cache=np.load(W/(key+suff+'.npz'))
  rr={r['ecg_id']:r for r in rows if r['split'] in parts and r['CD']!='-1'}
  assert len(rr)==len(cache['ids'])==len(set(cache['ids'])) and set(cache['ids'])==set(rr)
  assert cache['X'].shape==(len(rr),1024) and np.isfinite(cache['X']).all()
  for sp in parts:
   ii=[j for j,i in enumerate(cache['ids']) if rr[i]['split']==sp]
   ids=cache['ids'][ii];g=np.array([rr[i].get('patient_id',i) for i in ids])
   assert not any(set(g)&prev for prev in groups);groups.append(set(g))
   assert all(labels[i] and '' not in labels[i] for i in ids)
   y=np.array([[int(rr[i]['CD'])]+[int(c in labels[i]) for c in codes] for i in ids])
   assert (y.sum(0)>0).all() and (y.sum(0)<len(ids)).all()
   u,v,w=y.T
   row=[db,sp,len(ids),len(set(g)),*y.sum(0),u@v,u@w,v@w,(u*v*w).sum()]
   print(row);audit.append(row)
   np.savez(D/f'{db}_{sp}.npz',X=cache['X'][ii],Y=y,G=g,ids=ids)
for fn,header,data in [('cohort','db split n groups CD LVH STD CD_LVH CD_STD LVH_STD triple',audit),('labels','db code all_positive with_NORM with_NSR with_AFL likelihood',extra)]:
 with open(O/(fn+'.csv'),'w',newline='') as f:
  w=csv.writer(f);w.writerow(header.split());w.writerows(data)
