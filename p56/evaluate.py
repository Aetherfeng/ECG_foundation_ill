from train import *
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

def write(name,h,rows):
 with open(O/f'{name}.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(h.split());w.writerows(rows)
def threshold(y,s):
 j=np.argsort(-s);k=np.r_[s[j][1:]!=s[j][:-1],True]
 return s[j][k][np.argmax(y[j].cumsum()[k]/y.sum()-(1-y[j]).cumsum()[k]/(1-y).sum())]
pairs='A1:A0 A2:A0 A3:A1 A4:A2 A4:A3 A5:A4 A5:A2 A5:A3 B1:B0 B2:B0 B2:B1 B2:fixed B2:shuffle B2:no_shared B2:no_private'.split()
res=[];diff=[];gates=[];strata=[];counts=[]
af={i for i,s,c in csv.reader(open('work/CD_V1_LOCK/work/nb.csv')) if '164890007' in c.split(';')}
import ast
de={r['ecg_id'] for r in csv.DictReader(open('work/CD_V1_LOCK/work/ptbxl_database.csv')) if 'AFLT' in ast.literal_eval(r['scp_codes'])}
for src in dbs:
 pca=torch.load(D/f'{src}_pca.pt',weights_only=True)
 val,z=load(src,'val')
 for dst in dbs:
  ids,Y,G=data(dst,'test');x,_=load(dst,'test')
  for sp in ['train','val']:assert not set(G)&set(data(dst,sp)[2])
  flag=np.isin(ids,list(af if dst=='NB' else de))
  P={};T={}
  with torch.inference_mode():
   for n in [*rules,'B0','B1','B2']:
    ck=torch.load(D/f'{src}_{n}.pt',weights_only=True)
    m=make(n).cuda();m.load_state_dict(ck['state']);m.eval()
    f=lambda a:(project(a,ck['rule'],pca)-ck['mu'])/ck['sd']
    v=m(f(val)).cpu().numpy()
    T[n]=[threshold(y,s) for y,s in zip(z.cpu().numpy().T,v.T)]
    a=f(x);P[n]=m(a).cpu().numpy()
    if n in ['B1','B2']:
     for t,task in enumerate(tasks):
      for label,mask in [('all',np.ones(len(Y),bool)),('AFL',flag),('no_AFL',~flag)]:
       if mask.sum()<10:continue
       g=m.alpha[:,t].cpu().numpy()[mask]
       gates.append([src,dst,n,task,label,len(g),g.mean(),g.std(),*np.percentile(g,[5,50,95])])
    if n=='B0':assert np.array_equal(P[n],P[ck['rule']])
    if n=='B2':
     for mode in ['fixed','shuffle','no_shared','no_private']:
      P[mode]=m(a,mode).cpu().numpy();T[mode]=T[n]
  np.savez(D/f'{src}_{dst}.npz',ids=ids,**P)
  for group,mask in [('all',np.ones(len(Y),bool)),('AFL',flag),('no_AFL',~flag)]:
   u,g=np.unique(G[mask],return_inverse=True)
   for t,task in enumerate(tasks):
    if group!='all' and t!=0:continue
    y=Y[mask,t]
    counts.append([src,dst,group,task,len(y),len(u),y.sum()])
    if min(y.sum(),len(y)-y.sum())<10:continue
    rng=np.random.default_rng(42)
    scores={k:v[mask,t] for k,v in P.items()}
    vals={k:np.empty(2000) for k in scores}
    for b in range(0,2000,100):
     w=np.stack([np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[g] for _ in range(100)])
     for k,s in scores.items():vals[k][b:b+100]=bootstrap(y,s,w)
    est={}
    for k,s in scores.items():
     v,ap=curve(y,s);est[k]=v
     assert abs(auc(y,s)-v)<1e-9 and np.isfinite(vals[k]).all()
     pred=s>=T[k][t]
     res.append([src,dst,group,task,k,v,*np.percentile(vals[k],[2.5,97.5]),ap,pred[y==1].mean(),1-pred[y==0].mean(),T[k][t]])
    for pair in pairs:
     k,r=pair.split(':')
     diff.append([src,dst,group,task,k,r,est[k]-est[r],*np.percentile(vals[k]-vals[r],[2.5,97.5])])
  print(src,dst,flush=True)
write('results','source target group task model AUROC low high AP sensitivity specificity logit_threshold',res)
write('paired','source target group task model reference delta low high',diff)
write('gates','source target model task group n mean sd p05 median p95',gates)
write('counts','source target group task n clusters positives',counts)
print('DONE')
