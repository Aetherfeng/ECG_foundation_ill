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
import ast
def write(name,h,rows):
 with open(O/f'{name}.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(h.split());w.writerows(rows)
af={i for i,s,c in csv.reader(open('work/CD_V1_LOCK/work/nb.csv')) if '164890007' in c.split(';')}
de={r['ecg_id'] for r in csv.DictReader(open('work/CD_V1_LOCK/work/ptbxl_database.csv')) if 'AFLT' in ast.literal_eval(r['scp_codes'])}
tasks=['CD','LVH','STD']
res=[];diff=[];counts=[]
for src in names:
 th={k:torch.load(D/f'{src}_{k}.pt',weights_only=True,map_location='cpu')['thresholds'] for k in spec}
 for dst in names:
  ids,Y,G=data(dst,'test');a=np.load(D/f'{src}_{dst}.npz')
  mask=np.isin(ids,a['ids']);assert np.array_equal(ids[mask],a['ids'])
  ids,Y,G=ids[mask],Y[mask],G[mask]
  for sp in ['train','val']:assert not set(G)&set(data(dst,sp)[2])
  flag=np.isin(ids,list(af if dst=='NB' else de))
  for group,m in [('all',np.ones(len(Y),bool)),('AFL',flag),('no_AFL',~flag)]:
   if group!='all' and src==dst:continue
   u,g=np.unique(G[m],return_inverse=True)
   for t,task in enumerate(tasks):
    if group!='all' and t:continue
    y=Y[m,t];counts.append([src,dst,group,task,len(y),len(u),y.sum()])
    if min(y.sum(),len(y)-y.sum())<10:continue
    scores={k:a[k][m,t] for k in spec if t<len(th[k])}
    vals={k:np.empty(2000) for k in scores};rng=np.random.default_rng(42)
    for b in range(0,2000,100):
     w=np.stack([np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[g] for _ in range(100)])
     for k,s in scores.items():vals[k][b:b+100]=bootstrap(y,s,w)
    est={}
    for k,s in scores.items():
     v,ap=curve(y,s);est[k]=v
     d=s[y==1,None]-s[y==0][None,:]
     assert abs((np.sum(d>0)+.5*np.sum(d==0))/d.size-v)<1e-9 and np.isfinite(vals[k]).all()
     pred=s>=th[k][t]
     res.append([src,dst,group,task,k,v,*np.percentile(vals[k],[2.5,97.5]),ap,pred[y==1].mean(),1-pred[y==0].mean(),th[k][t]])
    for pair in 'C1:C0 C2:C1 Cmax:C2 C3:C2 C3:C1 C1:R0 F1:F0 F3:F2 F5:F4 F5:F6 F6:F4 FR:F4 F5:FR F5std:F5 F5max:F5 F5adj:F5 F5adj:F5std F5adj:F4'.split():
     k,r=pair.split(':')
     if k in scores and r in scores:diff.append([src,dst,group,task,k,r,est[k]-est[r],*np.percentile(vals[k]-vals[r],[2.5,97.5])])
  print(src,dst,flush=True)
write('results','source target group task model AUROC low high AP sensitivity specificity logit_threshold',res)
write('paired','source target group task model reference delta low high',diff)
write('counts','source target group task n clusters positives',counts)
print('DONE')
