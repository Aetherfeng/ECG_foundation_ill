from prepare import *
import os,getpass,http.client,time,threading
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
raw=D/'raw';raw.mkdir(exist_ok=True)
local=threading.local()
def parse(r):
 def unique(items):
  assert len(items)==3
  return dict(items)
 c=r['choices'][0]
 assert c['finish_reason']=='stop' and r['model']==model
 p=json.loads(c['message']['content'],object_pairs_hook=unique)
 assert type(p)==dict and set(p)==set(tasks)
 assert all(type(v) in [float,int] and math.isfinite(v) and 0<=v<=1 for v in p.values())
 return [p[t] for t in tasks]
def jobs():
 rel=read(O/'expert_reliability.json')
 for db in dbs:
  f=dict(np.load(P/f'{db}_test.npz'))
  f.update(cal=np.load(D/f'{db}.npz')['cal'],reliability=rel[db])
  for i in range(300):
   for l in ['L3','L5']:
    payload=packet(f,i,l)
    ref=packet(f,i,'L2')
    if l=='L3':assert {k:v for k,v in payload.items() if k!='source_validation'}==ref
    else:assert payload.keys()==ref.keys() and payload['features']==ref['features']
    req={k:v for k,v in cfg.items() if k!='prompts'}
    req['messages']=[dict(role='system',content=prompts[l]),dict(role='user',content=json.dumps(payload,allow_nan=False,separators=(',',':')))]
    yield db,i,l,req
def call(job):
 db,i,l,req=job
 base=f'{db}_{i}_{l}';dest=raw/(base+'.json');h=digest(req)
 if dest.exists():
  a=read(dest);assert a['hash']==h;parse(json.loads(a['body']));return
 for attempt in range(3):
  path=raw/(base+f'_{attempt}.attempt')
  if path.exists():continue
  start=time.perf_counter();status=0;body='';err='';valid=False
  utc=datetime.now(timezone.utc).isoformat()
  try:
   if not getattr(local,'conn',None):local.conn=http.client.HTTPSConnection('api.deepseek.com',timeout=60)
   c=local.conn
   c.request('POST','/chat/completions',json.dumps(req,allow_nan=False).encode(),{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
   response=c.getresponse();status=response.status;body=response.read().decode()
   if status==200:parse(json.loads(body));valid=True
  except (ValueError,KeyError,IndexError,AssertionError,TypeError,OSError,http.client.HTTPException) as exc:err=type(exc).__name__
  log=dict(hash=h,utc=utc,seconds=time.perf_counter()-start,status=status,body=body,error=err,valid=valid,attempt=attempt+1)
  save(path,log)
  if valid:path.replace(dest);return
  local.conn=None
  if status not in [0,200,429,500,502,503,504]:raise RuntimeError('HTTP '+str(status))
  time.sleep(2**attempt)
 raise RuntimeError('3 failed attempts '+base)
if __name__=='__main__':
 key=os.environ.get('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek key (hidden): ').strip()
 work=list(jobs());assert len(work)==1200
 call(work[0]);call(work[1]);print('first L3 and L5 verified',flush=True)
 with ThreadPoolExecutor(12) as pool:
  for i in range(2,len(work),60):
   list(pool.map(call,work[i:i+60]));print(min(i+60,1200),flush=True)
