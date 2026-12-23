import csv,numpy as np
from pathlib import Path
O=Path(__file__).parent
def read(name):
 with open(O/name) as f:return list(csv.DictReader(f))
r=read('results.csv');assert len(r)==132
scores={}
for src in ['PTB','NB']:
 for dst in ['PTB','NB']:
  pred=np.load(f'work/p234/{src}_{dst}_pred.npz')
  data=np.load(f'work/v2/{dst}_test.npz')
  assert np.array_equal(data['ids'],pred['ids'])
  for line in r:
   if line['source']!=src or line['target']!=dst:continue
   task=line['task'];model=line['model'];i=['CD','LVH','STD'].index(task)
   y=data['Y'][:,i];x=pred[model][:,i]
   d=x[y==1,None]-x[y==0][None,:]
   auc=(np.sum(d>0)+.5*np.sum(d==0))/d.size
   assert abs(auc-float(line['AUROC']))<1e-10
   assert 0<=float(line['low'])<=float(line['high'])<=1
   scores[src,dst,task,model]=auc
assert len(scores)==132
for line in read('paired.csv'):
 key=(line['source'],line['target'],line['task'])
 delta=scores[key+(line['model'],)]-scores[key+(line['reference'],)]
 assert abs(delta-float(line['delta']))<1e-10
 assert float(line['low'])<=float(line['high'])
for src in ['PTB','NB']:
 a=[z for z in read('P2_selection.csv') if z['source']==src and z['model']=='P2']
 assert len(a)==3 and max(a,key=lambda z:float(z['CD']))['chosen']=='1'
print('PASS: all 132 AUROC values, pair differences and validation selection')
