from experiment import *
from datetime import datetime
def audit(stage):
 usage=[];out={}
 attempts={}
 for p in raw.glob(stage+'_*.attempt'):
  attempts.setdefault(p.stem.rsplit('_',1)[0],[]).append(read(p))
 for prefix,i,l,req in jobs(stage):
  stem=f'{prefix}_{i}_{l}';log=read(raw/(stem+'.json'))
  assert log['valid'] and log['status']==200
  z=api.parse(json.loads(log['body']))
  db=prefix.split('_')[1]
  assert (db,i,l) not in out
  out[db,i,l]=z
  for a in [log]+attempts.get(stem,[]):
   assert a['hash']==digest(req)
   start=datetime.fromisoformat(a['utc'])
   assert start.hour>=10 or start.hour<1 or 4<=start.hour<6
   try:u=json.loads(a['body']).get('usage',{})
   except (ValueError,AttributeError):u={}
   h=u.get('prompt_cache_hit_tokens',0);m=u.get('prompt_cache_miss_tokens',0);c=u.get('completion_tokens',0)
   if a['valid']:assert h+m+c==u['total_tokens']
   usage.append((l,[start.timestamp(),a['seconds'],int(a['valid']),h,m,c,(h*.003+m*.15+c*.6)/1e6,int(not u)]))
 rows=[]
 for k in levels+['all']:
  x=np.array([a for l,a in usage if k=='all' or l==k]);t=x.sum(0)
  rows.append([stage,k,len(x),int(t[2]),int(len(x)-t[2]),*map(int,t[3:6]),int(t[3:6].sum()),round(t[6],9),int(t[7]),round(max(x[:,0]+x[:,1])-min(x[:,0]),3)])
 assert len(out)==rows[-1][3]==(120 if stage=='pilot' else 2400)
 return out,rows
if __name__=='__main__':
 out,rows=audit('pilot')
 distinct={l:[len(set(v[j] for k,v in out.items() if k[2]==l)) for j in range(3)] for l in levels}
 assert min(min(x) for x in distinct.values())>1
 save(O/'pilot.json',dict(passed=True,config_hash=digest(dict(**settings,prompts=prompts)),records=30,valid=120,distinct=distinct,tokens=rows[-1][8],estimated_USD=rows[-1][9]))
 print(distinct,*rows,sep='\n')
