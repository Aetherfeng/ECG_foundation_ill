from pathlib import Path
import sys,os,getpass,json,csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'p142'))
import run as api
from prepare import tasks,dbs,experts,W,P,read,save,metrics,digest,packet
D=W/'p143';raw=D/'raw';raw.mkdir(exist_ok=True,parents=True)
base=api.O
levels=['L6','L7','L8']
additions={'L6':"""Evidence integration rules:

1. Preserve strong agreement between reliable experts. Avoid unnecessary adjustments when multiple high-performing experts provide consistent evidence.
2. When two reliable experts agree and a weaker expert disagrees, limit the influence of the weaker expert unless there is compelling independent evidence.
3. Treat conventional ECG measurements and topological statistics as supporting evidence. Avoid counting information twice when it is already represented in an expert prediction.
4. Do not override reliable expert predictions solely because a measurement appears clinically suggestive.
5. Expert scores are not necessarily calibrated probabilities. A score of 0.5 does not represent a universal diagnostic threshold.
6. Preserve meaningful differences in continuous scores. Avoid unnecessary rounding, discrete risk categories, and repeated default values.
7. Apply the same decision principles consistently across all ECG records.

Evaluate each disease independently.""",
'L7':"""Interpret each expert prediction relative to its own source-validation score distribution.

Raw scores from different experts are not directly comparable.

Use the supplied percentiles and class-conditional score distributions to estimate the relative strength of evidence.

A numerically low score may still represent strong positive evidence for a particular expert.

A numerically high score may provide limited evidence if it is common among negative examples.

Do not interpret percentiles as disease probabilities.

Source-domain distributions may shift during external validation.""",
'L8':"""You are a conservative residual fusion model for multi-label ECG classification.

A baseline prediction has already been generated using a reliability-weighted combination of three expert models.

Your task is to determine whether the available evidence justifies adjusting this baseline.

Decision rules:
- Preserve the baseline when the evidence is consistent or insufficient to justify a change.
- Make adjustments only when there is meaningful disagreement, unreliable evidence, missing information, or relevant complementary evidence.
- Prioritize reliable experts for each task.
- Avoid excessive corrections based on a single measurement or a weak expert.
- Do not introduce unsupported clinical assumptions.
- Small corrections are preferred when uncertainty is high.
- Evaluate CD, LVH, and STD independently.

Return only the final continuous scores between 0 and 1 in the following JSON format:

{
  "CD": 0.0,
  "LVH": 0.0,
  "STD": 0.0
}"""}
settings={k:v for k,v in api.cfg.items() if k!='prompts'}
prompt={l:api.prompts['L3']+'\n\n'+additions[l] for l in levels}
def request(l,e):
 return dict(**settings,messages=[dict(role='system',content=api.prompts['L3'] if l=='L3' else prompt[l]),dict(role='user',content=json.dumps(e,allow_nan=False,separators=(',',':')))])
def jobs(write=False):
 rel=read(base/'expert_reliability.json');audit=read(base/'audit.json')
 stats={};work=[]
 for db in dbs:
  dst=audit[db]['target'];f=dict(np.load(P/f'{db}_test.npz'))
  f['reliability']=rel[db]
  target=np.load(W/'p8'/f'{dst}_test.npz')
  idx=f['index'];assert len(set(idx))==len(idx)==300
  assert np.array_equal(f['y'],target['y'][idx]) and np.array_equal(f['groups'],target['g'][idx])
  assert np.allclose(f['weighted'],(f['scores']*np.array(audit[db]['weights'])).sum(1),atol=1e-14,rtol=0)
  val=np.load(W/'p8'/f'{db}_val.npz')['y'].astype(float)
  def get(k):return np.load(W/'p9'/f'fusion_{db}_{k}.npz')['val']
  t=np.column_stack([np.load(W/'p8'/f'{db}_empty_mlp_global_7_T{k}_0.npz')['val'][:,j] for j,k in enumerate(audit[db]['tda_pool'])])
  scores=np.round(expit(np.stack([get('N0'),t,get('M')],1).astype(float)),4)
  stats[db]={};pct=np.empty_like(f['scores'])
  for a,name in enumerate(experts):
   stats[db][name]={}
   for j,task in enumerate(tasks):
    x=scores[:,a,j];y=val[:,j]
    assert np.allclose(metrics(y,x),[rel[db][name][task][k] for k in ('AUROC','AUPRC','Brier')],atol=5.01e-7,rtol=0)
    u=np.sort(x);v=f['scores'][:,a,j]
    pct[:,a,j]=np.round((u.searchsorted(v,'left')+u.searchsorted(v,'right'))/(2*len(x)),4)
    stats[db][name][task]={k:round(float(np.median(x[y==b])),5) for b,k in enumerate(['negative_median','positive_median'])}
  for i in range(300):
   e=packet(f,i,'L3')
   rec=read(W/'p142'/'raw'/f'{db}_{i}_L3.json')
   assert rec['hash']==digest(request('L3',e)) and rec['valid']
   for l in levels:
    payload=e.copy()
    if l=='L7':
     payload['source_distribution']={n:{t:dict(**stats[db][n][t],source_percentile=float(pct[i,a,j])) for j,t in enumerate(tasks)} for a,n in enumerate(experts)}
    if l=='L8':payload['baseline']=dict(zip(tasks,np.round(f['weighted'][i],4).tolist()))
    work.append((db,i,l,request(l,payload)))
 if write:
  save(O/'prompts.json',dict(**settings,prompts=prompt))
  save(O/'distributions.json',stats)
 assert len(work)==1800
 return work
if __name__=='__main__':
 if sys.argv[1]=='audit':
  print(len(jobs(True)),'jobs checked');sys.exit()
 api.key=os.environ.get('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek key (hidden): ').strip()
 api.raw=raw
 work=jobs()
 for job in work[:3]:api.call(job)
 print('first 3 OK',flush=True)
 with ThreadPoolExecutor(12) as pool:
  for i in range(3,len(work),60):
   list(pool.map(api.call,work[i:i+60]));print(min(i+60,len(work)),flush=True)
