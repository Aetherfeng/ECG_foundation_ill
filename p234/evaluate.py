from hierarchy import *
def write(name,h,rows):
 with open(O/(name+'.csv'),'w',newline='') as f:
  w=csv.writer(f);w.writerow(h.split());w.writerows(rows)
def generate():
 base,state=build();base.cpu();del state
 selection=[]
 for src in dbs:
  store={}
  for dst in dbs:
   ids,y,g=data(dst,'test')
   for sp in ['train','val']:assert not set(g)&set(data(dst,sp)[2])
   old=np.load(f'work/v2/{src}_to_{dst}.npz')
   assert np.array_equal(old['ids'],ids)
   store[dst]={'V2_E0':old['E0'],'V2_E1':old['E1']}
   x,_=pooled(dst,'test')
   for name in ['E0','E1','IND','P2','P4']:
    c=torch.load(D/f'{src}_{name}.pt',map_location='cuda',weights_only=True)
    m=Model(name).cuda();m.load_state_dict(c['state']);m.eval()
    with torch.inference_mode():store[dst][name]=m((x-c['mu'])/c['sd']).cpu().numpy()
  for name in maps:
   m=Hierarchy(base,src,name)
   c=torch.load(D/f'{src}_{name}.pt',map_location='cpu',weights_only=True)
   m.load_state_dict(c['state']);m.cuda()
   selection.append([src,name,c['params'],c['epoch'],*c['validation'],*[v[0] for v in c['history']]])
   del c
   for dst in dbs:store[dst][name]=predict(m,dst,'test')
   del m
   print(src,name,flush=True)
  for dst in dbs:np.savez(D/f'{src}_{dst}_pred.npz',ids=data(dst,'test')[0],**store[dst])
 write('P3_selection','source model parameters epoch CD LVH STD epoch1_cd epoch2_cd',selection)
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
def summarize():
 summary=[];diff=[]
 for src in dbs:
  for dst in dbs:
   ids,Y,g=data(dst,'test')
   u,g=np.unique(g,return_inverse=True)
   a=np.load(D/f'{src}_{dst}_pred.npz')
   assert np.array_equal(a['ids'],ids)
   names=[k for k in a.files if k!='ids']
   assert len(names)==11
   P={k:a[k] for k in names}
   for t,task in enumerate(tasks):
    y=Y[:,t];est={};ap={}
    for k in names:
     s=P[k][:,t]
     est[k],ap[k]=curve(y,s)
     assert abs(auc(y,s)-est[k])<1e-10
    rng=np.random.default_rng(42);B=2000
    boot={k:np.zeros(B) for k in names}
    for b in range(0,B,100):
     w=np.stack([np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[g] for _ in range(100)])
     for k in names:boot[k][b:b+100]=bootstrap(y,P[k][:,t],w)
    for k in names:
     assert np.isfinite(boot[k]).all()
     summary.append([src,dst,task,k,len(y),y.sum(),est[k],*np.percentile(boot[k],[2.5,97.5]),ap[k]])
    refs={'P2':['IND','E0','E1','V2_E0','V2_E1'],'P4':['IND','E0','E1','P2','V2_E0','V2_E1'],
          'H0':['E0','E1','V2_E0','V2_E1'],'H1':['H0','E0','E1','V2_E0','V2_E1'],
          'H2':['H0','H1','E0','E1','V2_E0','V2_E1'],'H3':['H0','H1','H2','E0','E1','V2_E0','V2_E1']}
    for k,baselines in refs.items():
     for r in baselines:diff.append([src,dst,task,k,r,est[k]-est[r],*np.percentile(boot[k]-boot[r],[2.5,97.5])])
   print('bootstrap',src,dst,flush=True)
 assert len(summary)==132
 write('results','source target task model n positive AUROC low high AP',summary)
 write('paired','source target task model reference delta low high',diff)
if __name__=='__main__':
 generate();summarize();print('DONE')
