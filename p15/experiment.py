from pathlib import Path
import sys,json,os,getpass,csv
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.special import expit
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'p142'))
import run as api
from prepare import tasks,dbs,W,P,read,save,metrics,digest
D=W/'p15';raw=D/'raw';raw.mkdir(exist_ok=True,parents=True)
levels=['R2','R3','R4','R6']
settings={k:v for k,v in api.cfg.items() if k!='prompts'}
prompt="""You are the final scorer for a de-identified 12-lead ECG research benchmark. Return independent continuous ranking scores for conduction disturbance (CD), left ventricular hypertrophy (LVH), and ST-segment depression (STD). Coexistence is possible. Use only the supplied evidence, consistently across records. Higher values indicate stronger evidence. Scores are not calibrated probabilities. Measurements are algorithmic proxies, not confirmed findings. Null means unavailable. R and S are nonnegative magnitudes, ST60 is signed displacement 60 ms after estimated QRS offset. Do not invent evidence, diagnoses, or clinical advice. Return only one JSON object with exactly three numeric scores from 0 to 1, four decimals if possible: {"CD":0.0,"LVH":0.0,"STD":0.0}."""
top=""" Betti curves describe H1 loop counts across 50 equally spaced filtration scales from 0 to sqrt(12) for 12-dimensional beats. Mean, population SD and mean absolute change between consecutive beats use per-beat per-lead min-max scaling. Amplitude_mean uses a fixed 4 mV scale. These descriptors are not disease scores. Consider shape and variability without assuming a diagnostic cutoff or double counting voltage."""
prompts={'R2':prompt,'R3':prompt+top,'R4':prompt+top+""" S3 is a raw pooled 160-dimensional ECGFounder representation. Its dimensions are latent features with no supplied clinical labels. Do not invent meanings for individual coordinates.""",'R6':prompt+top+""" Founder supplies independent class-weighted ECG model scores, not calibrated probabilities. Integrate them with the other available evidence, taking agreement and possible redundancy into account."""}
def prepare(stage):
 for src in dbs:
  db=src if stage=='pilot' else dbs[1-dbs.index(src)]
  sp='val' if stage=='pilot' else 'test'
  f=dict(np.load(P/f'{src}_{stage}.npz'));ix=f['index']
  assert len(ix)==len(set(ix))==(15 if sp=='val' else 300)
  base=np.load(W/'p8'/f'{db}_{sp}.npz');ids=base['ids'][ix]
  assert np.array_equal(base['y'][ix],f['y']) and np.array_equal(base['g'][ix],f['groups'])
  def aligned(path,key):
   a=np.load(path);assert np.array_equal(a['ids'],base['ids'])
   return a[key][ix].astype(float)
  med=aligned(W/'p9'/f'measure_{db}_{sp}.npz','x')
  amp=aligned(W/'p13'/f'amp_{db}_{sp}.npz','f')
  feat=np.load(W/'tda_cache'/('ptbxl' if db=='PTB' else 'ningbo')/'features.npz')
  def order(allids):
   lookup={v:i for i,v in enumerate(allids)}
   assert len(lookup)==len(allids)
   return [lookup[i] for i in ids]
  t=feat['T3'][order(feat['ids'])].reshape(len(ix),3,50).astype(float)
  chunks=[np.load(p) for p in sorted((W/'layers').glob(f'{db}_{sp}_*.npz'))]
  s=np.concatenate([a['S3'] for a in chunks])[order(np.concatenate([a['ids'] for a in chunks]))].astype(float)
  for a in chunks:a.close()
  logits=np.load(W/'p9'/f'fusion_{src}_N0.npz')['val' if sp=='val' else db][ix].astype(float)
  founder=np.round(expit(logits),4)
  assert np.array_equal(founder,f['scores'][:,0,:])
  assert s.shape==(len(ix),160) and med.shape==(len(ix),40) and amp.shape==(len(ix),50)
  assert all(np.isfinite(z).all() for z in (t,s,amp,founder)) and not np.isinf(med).any()
  assert np.array_equal(np.round(t.sum(2),2),f['details'][:,9:12])
  np.savez(D/f'{stage}_{src}.npz',med=med,amp=amp,t=t,s=s,founder=founder,ix=ix)
  print(stage,src,db,len(ids),flush=True)
 save(O/'prompts.json',dict(**settings,prompts=prompts))
def jobs(stage):
 work=[]
 leads='I II III aVR aVL aVF V1 V2 V3 V4 V5 V6'.split()
 for src in dbs:
  f=dict(np.load(D/f'{stage}_{src}.npz'))
  assert np.array_equal(f['ix'],np.load(P/f'{src}_{stage}.npz')['index'])
  for i,x in enumerate(f['med']):
   v=[round(float(a),4) if np.isfinite(a) else None for a in x]
   m=dict(zip(['QRS_ms','PR_ms','SV1_plus_max_RV5_RV6_mV','RaVL_plus_SV3_mV'],v[:4]))
   for j,k in enumerate(['R_mV','S_mV','ST60_mV']):m[k]=dict(zip(leads,v[4+12*j:16+12*j]))
   curves=dict(zip(['Mean','SD','Adjacent_change'],f['t'][i].round(4).tolist()))
   curves['Amplitude_mean']=f['amp'][i].round(4).tolist()
   for l in levels:
    e={'measurements':m}
    if l!='R2':e['Betti']=curves
    if l=='R4':e['S3']=f['s'][i].round(4).tolist()
    if l=='R6':e['Founder']=dict(zip(tasks,f['founder'][i].tolist()))
    req=dict(**settings,messages=[dict(role='system',content=prompts[l]),dict(role='user',content=json.dumps(e,allow_nan=False,separators=(',',':')))])
    work.append((stage+'_'+src,i,l,req))
 return work
if __name__=='__main__':
 stage=sys.argv[2];assert stage in ('pilot','test')
 if sys.argv[1]=='prepare':prepare(stage);sys.exit()
 if stage=='test':
  assert read(O/'pilot.json')['passed']
  assert read(O/'pilot.json')['config_hash']==digest(dict(**settings,prompts=prompts))
 api.key=os.environ.get('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek key (hidden): ').strip()
 api.raw=raw;work=jobs(stage)
 for job in work[:4]:api.call(job)
 print('first four verified',flush=True)
 with ThreadPoolExecutor(12) as pool:
  for i in range(4,len(work),60):
   list(pool.map(api.call,work[i:i+60]));print(min(len(work),i+60),flush=True)
