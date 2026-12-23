from run import *
from collections import defaultdict
def write(name,header,rows):
 with open(O/name,'w',newline='') as f:
  w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
def report():
 calls=defaultdict(list);pred={};rows=[];diff=[];private=[]
 for db,i,l,req in jobs():
  path=raw/f'{db}_{i}_{l}.json'
  a=read(path);r=json.loads(a['body'])
  assert a['valid'] and a['hash']==digest(req) and a['status']==200
  pred[db,i,l]=parse(r)
  for e in [a]+[read(x) for x in raw.glob(f'{db}_{i}_{l}_*.attempt')]:
   assert e['hash']==digest(req)
   start=datetime.fromisoformat(e['utc'])
   assert 10<=start.hour or start.hour<1 or 4<=start.hour<6
   try:u=json.loads(e['body']).get('usage',{})
   except (ValueError,AttributeError):u={}
   hit=u.get('prompt_cache_hit_tokens',0);miss=u.get('prompt_cache_miss_tokens',u.get('prompt_tokens',0)-hit)
   comp=u.get('completion_tokens',0)
   if e['valid']:assert hit+miss+comp==u['total_tokens']
   usd=(hit*.003+miss*.15+comp*.6)/1e6
   calls[db,l].append((start.timestamp(),e['seconds'],int(e['valid']),hit,miss,comp,usd,int(not u)))
 assert len(pred)==1200
 usage=[]
 for k,v in list(calls.items())+[(('all','all'),sum(calls.values(),[]))]:
  a=np.array(v);t=a.sum(0);start=min(a[:,0]);end=max(a[:,0]+a[:,1])
  usage.append([*k,len(a),int(t[2]),int(len(a)-t[2]),*map(int,t[3:6]),int(t[3:6].sum()),round(t[6],9),int(t[7]),round(end-start,3),round(a[:,1].mean(),3),datetime.fromtimestamp(start,timezone.utc).isoformat(),datetime.fromtimestamp(end,timezone.utc).isoformat()])
 write('api_usage.csv','source level attempts valid retries input_hit input_miss output total_tokens estimated_USD missing_usage elapsed_s mean_request_s start_utc end_utc',usage)
 assert usage[-1][3]==1200
 for db,dst in zip(dbs,dbs[::-1]):
  f=dict(np.load(P/f'{db}_test.npz'));c=dict(np.load(D/f'{db}.npz'))
  y=f['y'];models={'L1':c['L1'],'L2':c['L2'],'L3':np.array([pred[db,i,'L3'] for i in range(300)]),'L5':np.array([pred[db,i,'L5'] for i in range(300)]),'W0':f['weighted'],'W1':c['W1'],'LR1':f['LR1'],'LR2':f['LR2'],'MLP_FMT':f['MLP_FMT']}
  res={}
  for m,s in models.items():
   assert s.shape==(300,3) and np.isfinite(s).all()
   # Historical MLP cache stores logits. Sigmoid only converts the output scale.
   if m=='MLP_FMT':s=expit(s)
   z=np.array([metrics(r,q) for r,q in zip(y.T,s.T)])
   for j,t in enumerate(tasks+['macro']):
    res[m,t]=z[j] if j<3 else z.mean(0)
    rows.append([db,dst,m,t,*res[m,t]])
   for i in range(300):private.append([db,dst,i,int(f['index'][i]),m,*s[i]])
  for m,r in [('W1','W0'),('L3','L2'),('L5','L2'),('L5','W1'),('L3','W1')]+[(l,b) for l in ('L3','L5') for b in ['W0','LR1','LR2','MLP_FMT']]:
   for t in tasks+['macro']:diff.append([db,dst,m,r,t,*(res[m,t]-res[r,t])])
  for r in csv.DictReader(open(H/'metrics.csv')):
   m='W0' if r['model']=='weighted' else r['model']
   if r['source']==db and m in models:
    assert np.allclose(res[m,r['task']][:2],[float(r['AUROC']),float(r['AP'])],atol=1e-10,rtol=0)
 write('metrics.csv','source target model task AUROC AUPRC Brier',rows)
 write('comparisons.csv','source target model reference task delta_AUROC delta_AUPRC delta_Brier',diff)
 write('predictions.csv','source target sample_position test_index model CD LVH STD',private)
 assert len(private)==5400 and len(rows)==72
 print(usage[-1])
 for r in rows:
  if r[3]=='macro':print(r[0],r[2],np.round(r[4:],5))
if __name__=='__main__':report()
