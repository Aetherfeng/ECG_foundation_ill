from fit import *
afl={i for i,s,d in csv.reader(open('work/CD_V1_LOCK/work/nb.csv')) if '164890007' in d.split(';')}
test=np.load(D/'NB_test.npz')
flag=np.array([i in afl for i in test['ids']])
with open(O/'afl.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('source target task AFL n positive E0 E1 E2'.split())
 for db in ['PTB','NB']:
  a=np.load(D/f'{db}_to_NB.npz')
  assert np.array_equal(a['ids'],test['ids'])
  for j,t in enumerate(['CD','LVH','STD']):
   for b in [0,1]:
    mask=flag==b;y=test['Y'][mask,j]
    assert 0<y.sum()<len(y)
    w.writerow([db,'NB',t,b,len(y),y.sum(),*[auc(y,a[m][mask,j]) for m in ['E0','E1','E2']]])
r=list(csv.DictReader(open(O/'results.csv')))
assert len(r)==144
for row in r:
 for key in ['estimate','low','high']:assert 0<=float(row[key])<=1
 if row['metric']=='AUROC':
  db,dst,t,m=[row[k] for k in ['source','target','task','model']]
  j=['CD','LVH','STD'].index(t)
  y=np.load(D/f'{dst}_test.npz')['Y'][:,j]
  s=np.load(D/f'{db}_to_{dst}.npz')[m][:,j]
  assert abs(auc(y,s)-float(row['estimate']))<1e-9
print('All 36 AUROCs independently matched by rank sums')
