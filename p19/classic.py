from waves import *
sys.path.insert(0,str(D/'lib'))
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits
import joblib
def raw(d,s):
 a=np.load(f'work/p9/measure_{d}_{s}.npz')
 assert np.array_equal(a['ids'],data(d,s)['ids'])
 return a['x'].astype(float)
with threadpool_limits(limits=4):
 for tag in ['B1','B2','B6']:
  for src,dst in [('PTB','NB'),('NB','PTB')]:
   def feat(d,s):return chunks(d,s,False) if tag=='B6' else raw(d,s)
   x=feat(src,'train');y=data(src,'train')['y']
   mu=np.nanmean(x,0);sd=np.nanstd(x,0).clip(1e-6)
   def prep(x):
    z=np.nan_to_num((x-mu)/sd)
    return z if tag=='B6' else np.c_[z,np.isnan(x)]
   models=[]
   for v in y.T:
    m=XGBClassifier(n_estimators=200,max_depth=4,learning_rate=.05,n_jobs=4,random_state=42,scale_pos_weight=float((1-v).sum()/v.sum())) if tag=='B2' else LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42)
    m.fit(prep(x),v);models.append(m)
   joblib.dump((mu,sd,models),D/f'{src}_{tag}.joblib')
   def pred(sp):
    z=prep(feat(dst,sp));return np.column_stack([m.predict_proba(z)[:,1] for m in models])
   np.savez(D/f'{src}_{tag}.npz',**{s:pred(s) for s in splits})
   print(src,tag,flush=True)
