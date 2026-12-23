import csv,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
O=Path(__file__).resolve().parent
W=Path('work');P=W/'p14_llm';H=O.parent/'p14_llm'/'results'
D=W/'p142';D.mkdir(exist_ok=True)
tasks=['CD','LVH','STD'];experts=['Founder','TDA','Measurement'];dbs=['PTB','NB']
names=['QRS_ms','PR_ms','SV1_plus_RV56_mV','RaVL_plus_SV3_mV','RV5_mV','RV6_mV','SV1_mV','ST60_min_mV','ST60_max_mV','betti_mean_mass','betti_std_mass','betti_adjacent_mass','betti_mean_peak']
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
cfg=read(O/'prompts.json');model=cfg['model'];prompts=cfg['prompts']
def metrics(y,s):
 assert np.isfinite(s).all() and s.min()>=0 and s.max()<=1
 n=y.sum();order=np.argsort(-s);k=np.r_[s[order][1:]!=s[order][:-1],True]
 pos=y[order].cumsum()[k]
 return [float((rankdata(s)@y-n*(n+1)/2)/(n*(len(y)-n))),float(np.diff(np.r_[0,pos])@(pos/np.arange(1,len(y)+1)[k])/n),float(np.mean((s-y)**2))]
def platt(x,y):
 def obj(b):
  z=b[0]*x+b[1];d=expit(z)-y
  return np.logaddexp(0,z).sum()-y@z,np.array([x@d,d.sum()])
 fit=minimize(obj,[1.,0.],jac=True,method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-8})
 assert fit.success and max(abs(fit.jac))<.001
 return fit.x
def packet(f,i,l):
 a=f['cal'][i] if l=='L5' else f['scores'][i]
 e={'scores':{k:dict(zip(tasks,map(float,v))) for k,v in zip(experts,a)}}
 if l!='L1':e['features']={k:float(v) if math.isfinite(v) else None for k,v in zip(names,f['details'][i])}
 if l=='L3':e['source_validation']=f['reliability']
 return e
def audit():
 params={};rel={};checks={}
 prev=read(H/'test.json')
 assert model==prev['model'] and prompts['L5']==prompts['L2']
 for l in ['L1','L2']:assert hashlib.sha256(prompts[l].encode()).hexdigest()==prev['prompt_hash'][l]
 for sel in read(H/'selection.json'):
  src,dst=sel['source'],sel['target']
  assert sel['task_order']==tasks and sel['expert_order']==experts
  f=dict(np.load(P/f'{src}_test.npz'));idx=f['index'];assert len(set(idx))==len(idx)==300
  target=np.load(W/'p8'/f'{dst}_test.npz')
  assert np.array_equal(target['y'][idx],f['y']) and np.array_equal(target['g'][idx],f['groups'])
  assert not set(target['g'])&set(np.load(W/'p8'/f'{dst}_val.npz')['g'])
  val=np.load(W/'p8'/f'{src}_val.npz')['y'].astype(float)
  def logits(sp):
   def get(k):return np.load(W/'p9'/f'fusion_{src}_{k}.npz')[sp].astype(float)
   t=np.column_stack([np.load(W/'p8'/f'{src}_empty_mlp_global_7_T{k}_0.npz')[sp][:,j] for j,k in enumerate(sel['TDA'])])
   return np.stack([get('N0'),t,get('M')],axis=1)
  x,z=logits('val'),logits(dst)[idx]
  assert np.array_equal(np.round(expit(z),4),f['scores'])
  s=np.round(expit(x),4);cal=np.empty_like(z)
  rel[src]={};params[src]={}
  for i,expert in enumerate(experts):
   rel[src][expert]={};params[src][expert]={}
   for j,task in enumerate(tasks):
    y=val[:,j];v=x[:,i,j]
    ms=metrics(y,s[:,i,j]);assert abs(ms[0]-sel['reliability'][i][j])<1e-10
    rel[src][expert][task]=dict(zip(['AUROC','AUPRC','Brier'],[round(m,6) for m in ms]))
    a,b=platt(v,y)
    params[src][expert][task]=dict(slope=a,intercept=b,n=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum()),prevalence=y.mean(),logit_mean=v.mean(),logit_std=v.std(),input='raw_logit',pool='T'+str(sel['TDA'][j]) if i==1 else None)
    cal[:,i,j]=np.round(expit(a*z[:,i,j]+b),4)
  w=np.maximum(np.array(sel['reliability'])-.5,0);w/=w.sum(0)
  assert np.allclose(w,sel['weights']) and np.array_equal((f['scores']*w).sum(1),f['weighted'])
  f.update(cal=cal,reliability=rel[src])
  old={}
  for l in ['L1','L2']:
   preds=[]
   for i in range(len(idx)):
    c=read(P/f'test_{src}_{i}_{l}.json')
    assert c['hash']==digest([model,prompts[l],packet(f,i,l)]) and c['model']==model
    preds.append(c['pred'])
   old[l]=np.array(preds)
  np.savez(D/f'{src}.npz',cal=cal,W1=(cal*w).sum(1),**old)
  checks[src]=dict(target=dst,n=len(idx),validation_n=len(val),expert_logits_matched=int(z.size),historical_payload_hashes_matched=600,weights=w.tolist(),tda_pool=sel['TDA'])
 save(O/'expert_reliability.json',rel);save(O/'calibration_parameters.json',params);save(O/'audit.json',checks)
 print('PASS',list(checks),sum(len(m) for r in params.values() for m in r.values()),'calibrators')
if __name__=='__main__':audit()
