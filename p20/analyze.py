import numpy as np,json,csv,sys
from pathlib import Path
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.stats import rankdata
O=Path(__file__).resolve().parent;D=Path('work/p20')
sys.path.insert(0,str(O.parent/'p142'))
from prepare import metrics,tasks
def write(name,cols,rows):
 with open(O/(name+'.csv'),'w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(cols.split());w.writerows(rows)
def platt(y,s):
 x=logit(s.clip(1e-6,1-1e-6))
 def loss(p):
  z=p[0]+p[1]*x;e=expit(z)-y
  return np.sum(np.logaddexp(0,z)-y*z),np.array([e.sum(),e@x])
 r=minimize(loss,[0.,1.],jac=True,method='BFGS',tol=1e-5)
 assert max(abs(r.jac))<.001
 return r.x
def cuts(y,s):
 z=np.argsort(-s);v=s[z];p=y[z].cumsum();n=np.arange(1,len(p)+1)-p
 k=np.flatnonzero(np.r_[v[1:]!=v[:-1],True])
 return dict(fixed=.5,youden=v[k[np.argmax(p[k]/p[-1]-n[k]/n[-1])]],sens90=v[k[np.argmax(p[k]>=.9*p[-1])]])
def op(y,s,t):return [(s[y==1]>=t).mean(),(s[y==0]<t).mean()]
def nb(y,s,t):
 q=s>=t
 return ((y*q).sum()-((1-y)*q).sum()*t/(1-t))/len(y)
seedrows=[];cal=[];curve=[];threshold=[];pairs=[];bins=[]
rng=np.random.default_rng(42)
for src,dst in [('PTB','NB'),('NB','PTB')]:
 a=dict(np.load(f'work/p18/{src}_all.npz'));rev=dict(np.load(f'work/p18/{dst}_all.npz'))
 k=rev['split']=='val';idx=rev['i'][k];vs=rev['R2'][k];v=np.load(f'work/p8/{src}_val.npz')
 assert np.array_equal(v['y'][idx],rev['y'][k])
 assert np.array_equal(idx,np.flatnonzero(~np.isin(v['g'],np.load(f'work/p14_llm/{src}_pilot.npz')['groups'])))
 V=v['y'][idx].astype(float);Y=a['y'].astype(float)
 w=np.array(json.loads((O.parent/'p142/audit.json').read_text())[src]['weights']);w[1]=0;w/=w.sum(0)
 h,g=np.unique(a['g'],return_inverse=True);B=np.empty((2000,len(g)),np.int16)
 for i in range(2000):B[i]=np.bincount(rng.integers(len(h),size=len(h)),minlength=len(h))[g]
 boot={}
 for seed in [42,123,2025,3407,7777]:
  def pred(tag):
   old=np.load(D/f'{src}_{seed}_{tag}.npz');new=np.load(D/f'{src}_{seed}_{tag}_new.npz')
   logits=np.vstack([(old[dst] if s=='test' else new[s])[a['i'][a['split']==s]] for s in ['train','val','test']])
   return np.round(expit(np.vstack([old['val'][idx],logits]).astype(float)),4)
  z=pred('N0')*w[0]+pred('M')*w[2]
  for m,scores in [('B8',z),('B9',(z+np.vstack([vs,a['R2']]))/2)]:
   val= scores[:len(V)];test=scores[len(V):]
   if seed==42:np.testing.assert_allclose(test,a['Wminus' if m=='B8' else 'M1'],rtol=0,atol=1e-14)
   res=[]
   for j,t in enumerate(tasks):
    y=Y[:,j];s=test[:,j];u=V[:,j];q=val[:,j]
    r=metrics(y,s);res.append(r);seedrows.append([src,seed,m,t,*r])
    if j==0:
     for method,c in cuts(u,q).items():
      row=[src,seed,m,method,len(u),c,*op(u,q,c),*op(y,s,c)]
      if seed==42:
       b=[]
       for event,correct in [(y==1,s>=c),(y==0,s<c)]:
        b.append(B[:,event&correct].sum(1)/B[:,event].sum(1))
       boot[m,method]=np.array(b);row.extend(np.quantile(b,[.025,.975],axis=1).T.flatten())
      else:row+=['']*4
      threshold.append(row)
    if seed!=42:continue
    intercept,slope=platt(u,q);assert slope>0
    for mode,p in [('raw',s),('platt',expit(intercept+slope*logit(s.clip(1e-6,1-1e-6))))]:
     ci,cs=platt(y,p);ece=0
     for b in range(10):
      mask=np.minimum((p*10).astype(int),9)==b
      if mask.any():
       ece+=mask.mean()*abs(p[mask].mean()-y[mask].mean())
       bins.append([src,t,m,mode,b,mask.sum(),p[mask].mean(),y[mask].mean()])
     cal.append([src,t,m,mode,len(u),intercept,slope,y.mean(),p.mean(),np.mean((p-y)**2),ece,ci,cs])
     for c in np.arange(1,51)/100:curve.append([src,t,m,mode,c,nb(y,p,c),(y.mean()-c)/(1-c),0])
   seedrows.append([src,seed,m,'Macro',*np.mean(res,0)])
 for name in ['youden','sens90']:
  for ref,method in [('B9','fixed'),('B8',name)]:
   diff=boot['B9',name]-boot[ref,method]
   pairs.append([src,name,ref,method,*np.quantile(diff,[.025,.975],axis=1).T.flatten()])
 print(src,flush=True)
write('seeds','source seed model task AUROC AP Brier',seedrows)
write('thresholds','source seed model rule dev_n cutoff dev_sens dev_spec sens spec sens_lo sens_hi spec_lo spec_hi',threshold)
write('threshold_delta_ci','source B9_rule reference ref_rule sens_lo sens_hi spec_lo spec_hi',pairs)
write('calibration','source task model mode dev_n fitted_intercept fitted_slope prevalence mean_score Brier ECE10 external_intercept external_slope',cal)
write('dca','source task model mode threshold net_benefit all none',curve)
write('bins','source task model mode decile_bin n predicted observed',bins)
