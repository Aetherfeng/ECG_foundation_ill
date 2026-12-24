from pathlib import Path
import sys,json
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'p13'))
import lvh
from fusion import *
out=Path('work/p20');out.mkdir(exist_ok=True)
for src,dst in [('PTB','NB'),('NB','PTB')]:
 pools=json.loads((O.parent/'p142/audit.json').read_text())[src]['tda_pool']
 route=choose(src); sets=datasets(src);_,stats=transform(read(src,'train')[0])
 pairs=[(src,'train'),(src,'val'),('PTB','test'),('NB','test'),(dst,'train'),(dst,'val')]
 for d,s in pairs[4:]:
  f,y,ids,g=read(d,s);assert np.array_equal(ids,np.load(f'work/p8/{d}_{s}.npz')['ids'])
  sets.append((transform(f,stats)[0],y))
 meds=measurements(db=src)
 x=np.load(D/f'measure_{src}_train.npz')['x']
 mu=np.nanmean(x,0);sd=np.maximum(np.nanstd(x,0),1e-6)
 for d,s in pairs[4:]:
  x=np.load(D/f'measure_{d}_{s}.npz')['x']
  meds.append(torch.tensor(np.c_[np.nan_to_num((x-mu)/sd),np.isnan(x)],device='cuda',dtype=torch.float32))
 X=[(([f[k] for k in route]+[f['T0'],meds[i]]),y) for i,(f,y) in enumerate(sets)]
 for seed in [42,123,2025,3407,7777]:
  for tag in ['N0','M']:
   target=out/f'{src}_{seed}_{tag}.npz'
   torch.manual_seed(seed)
   m=Fusion([v.size(1) for v in X[0][0][:4]],'000',tag=='M',tag=='N0')
   fit(target,m,X[:4],seed)
   with torch.no_grad():new={s:m(*x).cpu().numpy() for s,(x,y) in zip(['train','val'],X[4:])}
   if seed==42:
    for k in ['val','PTB','NB']:np.testing.assert_array_equal(np.load(target)[k],np.load(f'work/p18/{src}_{tag}.npz')[k])
    for k in new:np.testing.assert_array_equal(new[k],np.load(f'work/p18/{src}_{tag}_new.npz')[k])
   torch.save(m.state_dict(),target.with_suffix('.pt'))
   np.savez(out/f'{src}_{seed}_{tag}_new.npz',**new)
