import os
os.environ['OPENBLAS_NUM_THREADS']='1'
def curve(y,s):
 j=np.argsort(-s);k=np.r_[s[j][1:]!=s[j][:-1],True]
 p=y[j].cumsum()[k];q=(1-y[j]).cumsum()[k]
 a=p/p[-1];b=q/q[-1]
 return np.trapezoid(np.r_[0,a],np.r_[0,b]),np.diff(np.r_[0,a])@(p/(p+q))
def bootstrap(y,s,w):
 j=s.argsort();v=s[j];k=np.r_[0,np.flatnonzero(np.diff(v))+1]
 p=np.add.reduceat(w[:,j]*y[j],k,axis=1)
 q=np.add.reduceat(w[:,j]*(1-y[j]),k,axis=1)
 return (p*(q.cumsum(1)-.5*q)).sum(1)/(p.sum(1)*q.sum(1))

from model import *
from scipy.optimize import minimize
from scipy.special import expit


out=O/'residual';out.mkdir(exist_ok=True)
cache=D/'residual';cache.mkdir(exist_ok=True)
tasks=['CD','LVH','STD']
grid=[0,.125,.25,.5,.75,1.]
def fit(x,y,s):
 # Fixed logit offset; no intercept. Balance the two classes as in F4.
 w=np.where(y==1,(1-y).sum()/y.sum(),1.)
 def fun(b):
  z=s+x@b
  return np.mean(w*(np.logaddexp(0,z)-y*z))+.005*b@b,x.T@(w*(expit(z)-y))/len(y)+.01*b
 r=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500})
 assert r.success,r.message
 return r.x
def features(db,sp):
 f,y,ids,g=load(db,sp);f,_=transform(f,stats)
 with torch.no_grad():base=m(f['S'],None).cpu().numpy()
 if sp=='test':
  a=np.load(D/f'{src}_{db}.npz')
  assert np.array_equal(ids,a['ids']) and np.allclose(base,a['F4'],atol=1e-6)
  base=a['F4']
 x={k:f[k].cpu().numpy().astype(float) for k in ['T0','T3','RR']}
 x['shuffle']=inputs(f,'F6',db,sp)[1].cpu().numpy().astype(float)
 return x,y.cpu().numpy().astype(int),base.astype(float),ids,g
def write(name,h,rows):
 with open(out/name,'w',newline='') as f:
  w=csv.writer(f);w.writerow(h.split());w.writerows(rows)
selection=[];results=[];paired=[]
old={(r['source'],r['target'],r['task']):float(r['AUROC']) for r in csv.DictReader(open(O/'results.csv')) if r['group']=='all' and r['model']=='F4'}
for src in names:
 stats=torch.load(D/f'{src}_stats.pt',weights_only=True)
 ck=torch.load(D/f'{src}_F4.pt',weights_only=True)
 m=Net('private',0).cuda();m.load_state_dict(ck['state']);m.eval().requires_grad_(False)
 x,Y,S,_,gt=features(src,'train');v,Z,V,_,gv=features(src,'val')
 assert not set(gt)&set(gv)
 models={}
 for j,task in enumerate(tasks):
  for k in x:
   b=fit(x[k],Y[:,j],S[:,j])
   vals=[auc(Z[:,j],V[:,j]+l*(v[k]@b)) for l in grid]
   lam=grid[np.argmax(vals)]
   selection.append([src,task,k,lam,*vals])
   models[j,k]=(b,lam)
 np.savez(cache/f'{src}_params.npz',**{f'{j}_{k}':np.r_[l,b] for (j,k),(b,l) in models.items()})
 for dst in names:
  t,L,A,ids,G=features(dst,'test')
  if src==dst:assert not (set(gt)|set(gv))&set(G)
  u,g=np.unique(G,return_inverse=True);rng=np.random.default_rng(42)
  W=np.stack([np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[g] for _ in range(2000)])
  saved={}
  for j,task in enumerate(tasks):
   y=L[:,j];s=A[:,j];th=ck['thresholds'][j];base=(s>=th)==y
   scores={'F4':s}
   for k in t:
    b,lam=models[j,k];scores[k]=s+lam*(t[k]@b)
   est={};boots={}
   for k,p in scores.items():
    saved[task+'_'+k]=p
    a,ap=curve(y,p);assert abs(auc(y,p)-a)<1e-10
    if k=='F4':assert abs(a-old[src,dst,task])<1e-10
    est[k]=a;boots[k]=np.concatenate([bootstrap(y,p,w) for w in np.split(W,20)])
    pred=p>=th;correct=pred==y;fix=correct&~base;new=base&~correct
    net=W@(correct.astype(int)-base.astype(int))/W.sum(1)
    results.append([src,dst,task,k,len(y),y.sum(),a,ap,pred[y==1].mean(),1-pred[y==0].mean(),th,fix.sum(),new.sum(),fix.sum()-new.sum(),y@fix,y@new,*np.percentile(net,[2.5,97.5])])
   for k,r in [('T0','F4'),('T3','F4'),('RR','F4'),('shuffle','F4'),('T0','RR'),('T0','shuffle'),('T3','T0')]:
    paired.append([src,dst,task,k,r,est[k]-est[r],*np.percentile(boots[k]-boots[r],[2.5,97.5])])
  np.savez(cache/f'{src}_{dst}.npz',ids=ids,**saved)
  print(src,dst,flush=True)
write('selection.csv','source task branch lambda auc0 auc0125 auc025 auc05 auc075 auc1',selection)
write('results.csv','source target task branch n positives AUROC AP sensitivity specificity threshold fixed introduced net_correct fixed_FN new_FN delta_accuracy_low delta_accuracy_high',results)
write('paired.csv','source target task branch reference delta low high',paired)
print('PASS')

