from train import *
def read(p):return list(csv.DictReader(open(p)))
r=read(O/'results.csv')
assert len(r)==234
old={(a['source'],a['target'],a['task'],a['model']):float(a['AUROC']) for a in read(O.parent/'p234/results.csv')}
v={}
for s in dbs:
 for d in dbs:
  ids,y,_=data(d,'test');a=np.load(D/f'{s}_{d}.npz')
  assert np.array_equal(ids,a['ids'])
  for row in r:
   if (row['source'],row['target'])!=(s,d):continue
   t=row['task'];j=tasks.index(t);m=row['model'];k=row['group']
   value=float(row['AUROC'])
   v[s,d,k,t,m]=value
   if k=='all':
    x=a[m][:,j];z=x[y[:,j]==1,None]-x[y[:,j]==0][None,:]
    assert abs((np.sum(z>0)+.5*np.sum(z==0))/z.size-value)<1e-10
    if m in ('A0','A2'):assert abs(value-old[s,d,t,{'A0':'E1','A2':'P4'}[m]])<1e-9
for row in read(O/'paired.csv'):
 key=tuple(row[i] for i in ['source','target','group','task'])
 assert abs(v[key+(row['model'],)]-v[key+(row['reference'],)]-float(row['delta']))<1e-10
print('PASS: 156 overall AUROCs, 24 previous results and all paired differences')
