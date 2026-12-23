from fit import *
torch.serialization.add_safe_globals([np._core.multiarray.scalar])
def bootstrap(y,s,w):
 j=s.argsort();v=s[j];k=np.r_[0,np.flatnonzero(np.diff(v))+1]
 p=np.add.reduceat(w[:,j]*y[j],k,axis=1)
 q=np.add.reduceat(w[:,j]*(1-y[j]),k,axis=1)
 return (p*(q.cumsum(1)-.5*q)).sum(1)/(p.sum(1)*q.sum(1))
def write(fn,h,rr):
 with open(O/(fn+'.csv'),'w',newline='') as f:
  w=csv.writer(f);w.writerow(h.split());w.writerows(rr)
contrasts={f'F{i}':c for i,c in enumerate(np.eye(4))}
for i in range(1,4):
 for j in range(i):contrasts[f'F{i}-F{j}']=np.eye(4)[i]-np.eye(4)[j]
raw=[];summary=[];runs=[]
prior={(r['source'],r['target'],int(r['seed'])):float(r['S7']) for r in csv.DictReader(open(O.parent/'p0_depth/seeds.csv'))}
m,state=build()
for src in sources:
 for dst in sources:
  y,ids,g=get(dst,'test')
  u,g=np.unique(g,return_inverse=True)
  group='internal' if src==dst else 'external'
  scores=np.empty((5,4,len(y)))
  for i,seed in enumerate(seeds):
   h,mu,sd=warm(src,seed)
   with torch.no_grad():
    scores[i,0]=h((torch.tensor(np.load(f'work/v2/{dst}_test.npz')['X'])-mu)/sd).flatten().numpy()
   assert abs(auc(y,scores[i,0])-prior[src,dst,seed])<1e-8
   h=h.cuda();mu=mu.cuda();sd=sd.cuda()
   for arm,layer in [(1,6),(2,5),(3,0)]:
    ck=torch.load(D/f'{src}_F{arm}_{seed}.pt',map_location='cpu',weights_only=True)
    net=nn.Sequential(*([m.first_conv,m.first_activation] if layer==0 else []),*m.stage_list[layer:])
    net.load_state_dict(ck['net']);net.eval()
    h.load_state_dict(ck['head'])
    if src==dst:runs.append([src,seed,arm,ck['params'],ck['steps'],ck['epoch'],*ck['history']])
    del ck
    with torch.inference_mode():
     scores[i,arm]=torch.cat([h((net(a).mean(-1)-mu)/sd).flatten() for x,_ in streams(dst,'test',layer) for a in x.split(32)]).cpu().numpy()
   print(src,dst,seed,flush=True)
  np.savez(D/f'{src}_to_{dst}.npz',scores=scores,ids=ids,seeds=seeds)
  point=np.array([[auc(y,s) for s in z] for z in scores])
  for seed,v in zip(seeds,point):raw.append([src,dst,group,seed,*v])
  B=2000;rng=np.random.default_rng(20261222)
  sw=rng.multinomial(5,[.2]*5,size=B)/5
  boot=np.zeros((B,4))
  for b in range(0,B,100):
   w=np.stack([np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[g] for _ in range(100)])
   for i in range(5):
    for arm in range(4):
     vals=bootstrap(y,scores[i,arm],w)
     if b==0:assert abs(bootstrap(y,scores[i,arm],np.ones((1,len(y))))[0]-point[i,arm])<1e-10
     boot[b:b+100,arm]+=vals*sw[b:b+100,i]
  assert np.isfinite(boot).all()
  for name,c in contrasts.items():
   v=point@c
   row=[src,dst,group,name,v.mean(),v.std(ddof=1),*np.percentile(boot@c,[2.5,97.5]),int((v>0).sum()) if len(name)>2 else '']
   summary.append(row)
  write('results','source target group contrast mean sd low high positive_seeds',summary)
  write('seeds','source target group seed F0 F1 F2 F3',raw)
  write('runs','source seed arm parameters steps best_epoch val1 val2',runs)
assert len(summary)==40 and len(runs)==30
print('DONE')

