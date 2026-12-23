from experiment import *
from datetime import datetime,timezone
from collections import defaultdict
def write(name,header,rows):
 with open(O/name,'w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header.split());w.writerows(rows)
def checked(y,s):
 vals=metrics(y,s)
 p=s[y==1,None];q=s[y==0]
 independent=[(p>q).mean()+.5*(p==q).mean(),np.mean([y[s>=v].mean() for v in p[:,0]]),sum((a-b)**2 for a,b in zip(y,s))/len(y)]
 assert np.allclose(vals,independent,atol=1e-10,rtol=0)
 return vals
def report():
 assert read(O/'prompts.json')==dict(**settings,prompts=prompt)
 times=defaultdict(list);results={};rows=[];diff=[];local=[]
 for db,i,l,req in jobs():
  dest=raw/f'{db}_{i}_{l}.json'
  log=read(dest);assert log['valid'] and log['status']==200
  assert (db,i,l) not in results
  results[db,i,l]=api.parse(json.loads(log['body']))
  for item in [log]+[read(p) for p in raw.glob(f'{db}_{i}_{l}_*.attempt')]:
   assert item['hash']==digest(req)
   try:u=json.loads(item['body']).get('usage',{})
   except (ValueError,AttributeError):u={}
   start=datetime.fromisoformat(item['utc'])
   assert start.hour>=10 or start.hour<1 or 4<=start.hour<6
   hit=u.get('prompt_cache_hit_tokens',0);miss=u.get('prompt_cache_miss_tokens',0);out=u.get('completion_tokens',0)
   if item['valid']:assert hit+miss+out==u['total_tokens']
   times[db,l].append((start.timestamp(),item['seconds'],int(item['valid']),hit,miss,out,(hit*.003+miss*.15+out*.6)/1e6,int(not u)))
 usage=[]
 for k,v in list(times.items())+[(('all','all'),sum(times.values(),[]))]:
  a=np.array(v);t=a.sum(0);start=min(a[:,0]);end=max(a[:,0]+a[:,1])
  usage.append([*k,len(a),int(t[2]),int(len(a)-t[2]),*map(int,t[3:6]),int(t[3:6].sum()),round(t[6],9),int(t[7]),round(end-start,3),datetime.fromtimestamp(start,timezone.utc).isoformat(),datetime.fromtimestamp(end,timezone.utc).isoformat()])
 assert usage[-1][3]==len(results)==1800
 previous=list(csv.DictReader(open(base/'metrics.csv')))
 for db,dst in zip(dbs,dbs[::-1]):
  f=dict(np.load(P/f'{db}_test.npz'));y=f['y']
  models={'W0':f['weighted'],'L2':np.load(W/'p142'/f'{db}.npz')['L2'],'L3':np.array([api.parse(json.loads(read(W/'p142'/'raw'/f'{db}_{i}_L3.json')['body'])) for i in range(300)])}
  models.update({l:np.array([results[db,i,l] for i in range(300)]) for l in levels})
  res={}
  for m,s in models.items():
   assert s.shape==y.shape==(300,3)
   for i in range(300):local.append([db,dst,i,f['index'][i],m,*s[i]])
   z=np.array([checked(r,q) for r,q in zip(y.T,s.T)])
   for j,t in enumerate(tasks+['macro']):
    vals=z[j] if j<3 else z.mean(0)
    res[m,t]=vals
    if m not in levels:
     old=next(r for r in previous if (r['source'],r['model'],r['task'])==(db,m,t))
     assert np.allclose(vals,[float(old[k]) for k in ['AUROC','AUPRC','Brier']],atol=1e-10,rtol=0)
    rows.append([db,dst,m,t,*vals])
   print(db,m,z.mean(0).round(5))
  for l in levels:
   for b in ['W0','L2','L3']:
    for t in tasks+['macro']:diff.append([db,dst,l,b,t,*(res[l,t]-res[b,t])])
 write('api_usage.csv','source level attempts valid retries hit miss output tokens estimated_USD missing_usage elapsed_s start_utc end_utc',usage)
 write('predictions.csv','source target position test_index model CD LVH STD',local)
 write('metrics.csv','source target model task AUROC AUPRC Brier',rows)
 write('comparisons.csv','source target model reference task delta_AUROC delta_AUPRC delta_Brier',diff)
 print(usage[-1])
 assert len(rows)==48 and len(local)==3600 and len(diff)==72
if __name__=='__main__':report()
