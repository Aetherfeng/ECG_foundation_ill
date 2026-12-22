from fit import *
def curve(y,s,w):
 j=np.argsort(-s);k=np.r_[s[j][1:]!=s[j][:-1],True]
 p=np.cumsum((w*y)[j])[k];q=np.cumsum((w*(1-y))[j])[k]
 return p/p[-1],q/q[-1],p/np.maximum(1,p+q),s[j][k]
def metrics(y,s,w,th):
 a,b,c,d=curve(y,s,w)
 return [np.trapezoid(np.r_[0,a],np.r_[0,b]),np.diff(np.r_[0,a])@c,(w*y)@(s>=th)/(w@y),(w*(1-y))@(s<th)/(w@(1-y))]
def predict(db,mode,x):
 s=np.empty((len(x),3))
 for i in ([0] if mode=='E1' else range(3)):
  ck=torch.load(D/f'{db}_{mode}_{i}.pt',weights_only=True)
  m=head(mode,len(ck['cols']));m.load_state_dict(ck['state']);m.eval()
  with torch.no_grad():s[:,ck['cols']]=m((x-ck['mu'])/ck['sd']).numpy()
 return s
def ci(v):return np.percentile(v,[2.5,97.5])
models=['E0','E1','E2']
tasks=['CD','LVH','STD']
res=[];comparisons=[];summary=[]
for db in ['PTB','NB']:
 val=np.load(D/f'{db}_val.npz')
 th={}
 for mode in models:
  vs=predict(db,mode,torch.tensor(val['X']))
  for t in range(3):
   a,b,c,d=curve(val['Y'][:,t],vs[:,t],np.ones(len(vs)))
   th[mode,t]=d[np.argmax(a-b)]
 for dst in ['PTB','NB']:
  data=np.load(D/f'{dst}_test.npz')
  G,g=np.unique(data['G'],return_inverse=True)
  X=torch.tensor(data['X']);Y=data['Y']
  S={mode:predict(db,mode,X) for mode in models}
  np.savez(D/f'{db}_to_{dst}.npz',**S,ids=data['ids'])
  rng=np.random.default_rng(42)
  weights=[np.ones(len(X))]+[np.bincount(rng.integers(len(G),size=len(G)),minlength=len(G))[g] for _ in range(1000)]
  for t,task in enumerate(tasks):
   scores={}
   for mode in models:
    z=np.array([metrics(Y[:,t],S[mode][:,t],w,th[mode,t]) for w in weights])
    assert np.isfinite(z).all()
    scores[mode]=z[:,0]
    summary.append([db,dst,task,mode,*z[0]])
    for j,key in enumerate(['AUROC','AP','Sensitivity','Specificity']):
     res.append([db,dst,task,mode,len(X),len(G),Y[:,t].sum(),th[mode,t],key,z[0,j],*ci(z[1:,j])])
   for m in ['E0','E2']:
    diff=scores['E1']-scores[m]
    comparisons.append([db,dst,task,'E1-'+m,diff[0],*ci(diff[1:])])
  print('done',db,dst,flush=True)
for f,h,rr in [('results','source target task model n groups positive threshold_logit metric estimate low high',res),('paired','source target task contrast delta_AUROC low high',comparisons),('summary','source target task model AUROC AP sensitivity specificity',summary)]:
 with open(O/(f+'.csv'),'w',newline='') as fp:
  w=csv.writer(fp);w.writerow(h.split());w.writerows(rr)
