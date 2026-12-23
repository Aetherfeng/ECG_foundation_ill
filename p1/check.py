"""Check all held-out scores by direct positive-negative comparisons."""
import csv
from pathlib import Path
import numpy as np
O=Path(__file__).parent
def read(filename):
    with open(O/filename) as f:return list(csv.DictReader(f))
runs=read('runs.csv')
assert len(runs)==30 and len({(r['source'],r['arm'],r['seed']) for r in runs})==30
for r in runs:
    assert int(r['best_epoch'])==np.argmax([float(r['val1']),float(r['val2'])])+1
    assert int(r['steps'])=={'PTB':266,'NB':408}[r['source']]
summary=read('results.csv')
assert len(summary)==40
for src in ['PTB','NB']:
    for dst in ['PTB','NB']:
        a=np.load(f'work/p1/{src}_to_{dst}.npz')
        ref=np.load(f'work/v2/{dst}_test.npz')
        assert np.array_equal(a['ids'],ref['ids'])
        y=ref['Y'][:,0]
        s=a['scores']
        assert s.shape==(5,4,len(y)) and np.isfinite(s).all()
        v=np.empty((5,4))
        for i,seed in enumerate(a['seeds']):
            line=next(r for r in read('seeds.csv') if r['source']==src and r['target']==dst and int(r['seed'])==seed)
            for j in range(4):
                d=s[i,j,y==1][:,None]-s[i,j,y==0][None,:]
                v[i,j]=(np.sum(d>0)+0.5*np.sum(d==0))/d.size
                assert abs(v[i,j]-float(line[f'F{j}']))<1e-10
        rr=[r for r in summary if r['source']==src and r['target']==dst]
        assert len(rr)==10
        for r in rr:
            keys=r['contrast'].split('-')
            z=v[:,int(keys[0][1])]
            if len(keys)==2:
                z=z-v[:,int(keys[1][1])]
                assert (z>0).sum()==int(r['positive_seeds'])
            assert abs(z.mean()-float(r['mean']))<1e-10
            assert abs(z.std(ddof=1)-float(r['sd']))<1e-10
            assert float(r['low'])<=float(r['high'])
print('PASS: 30 selected checkpoints, 80 AUROCs, 40 summary rows')
