from prepare import *
prs=list(csv.DictReader(open(O/'predictions.csv')))
assert len(prs)==5400
lookup={(r['source'],r['model'],int(r['sample_position'])):r for r in prs}
assert len(lookup)==5400
for r in csv.DictReader(open(O/'metrics.csv')):
 db=r['source'];m=r['model'];t=r['task']
 if t=='macro':continue
 f=np.load(P/f'{db}_test.npz');y=f['y'][:,tasks.index(t)]
 rows=[lookup[db,m,i] for i in range(300)]
 assert np.array_equal([int(q['test_index']) for q in rows],f['index'])
 s=np.array([float(q[t]) for q in rows]);a=s[y==1,None];b=s[y==0]
 areas=[(a>b).mean()+.5*(a==b).mean(),np.mean([y[s>=p].mean() for p in a[:,0]]),np.mean((y-s)**2)]
 assert np.allclose(areas,[float(r[k]) for k in ('AUROC','AUPRC','Brier')],atol=1e-10,rtol=0)
print('PASS 5400 prediction rows, 162 individual metrics')
