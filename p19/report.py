from pathlib import Path
import csv,numpy as np
O=Path(__file__).resolve().parent
D=Path('work/p19')
def load(name):
 rows=list(csv.reader(open(O/(name+'.csv'))))
 return {tuple(r[:3]):np.array([float(v) if v else np.nan for v in r[3:]]) for r in rows[1:]}
A=load('metrics');C=load('B9_minus_reference')
assert len(A)==111 and len(C)==99
for (s,m,t),v in A.items():
 if m!='B9':np.testing.assert_allclose(C[s,m,t][::3],A[s,'B9',t][::3]-v[::3],atol=1e-10)
 if s=='mean':np.testing.assert_allclose(v[::3],(A['PTB',m,t][::3]+A['NB',m,t][::3])/2,atol=1e-10)
 if t=='Macro':np.testing.assert_allclose(v[::3],np.mean([A[s,m,j][::3] for j in ['CD','LVH','STD']],0),atol=1e-10)
for src in ['PTB','NB']:
 p=np.load(D/f'{src}_pred.npz')
 for m in ['B'+str(i) for i in range(10)]:
  for j,t in enumerate(['CD','LVH','STD']):
   if m=='B0' and j!=1:continue
   y=p['y'][:,j].astype(bool);s=p[m][:,0 if m=='B0' else j]
   pos=np.sort(s[y]);neg=np.sort(s[~y])
   u=np.searchsorted(neg,pos);v=np.searchsorted(neg,pos,'right')
   auc=(u+v).mean()/(2*len(neg))
   tp=len(pos)-np.searchsorted(pos,pos)
   ap=np.mean(tp/(tp+len(neg)-u))
   np.testing.assert_allclose([auc,ap],A[src,m,t][[0,3]],atol=1e-10)
with open(O/'results.md','w',encoding='utf8') as f:
 def emit(*a):print(*a,file=f)
 emit('# P19 双向外测结果')
 for t in ['LVH','Macro','CD','STD']:
  emit('\n## '+t+'\n')
  emit('|模型|德→中 AUROC|中→德 AUROC|平均 AUROC [95% CI]|AP|Brier|敏感度|特异度|B9 减该模型的平均 AUROC [95% CI]|')
  emit('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
  for i in range(int(t!='LVH'),10):
   m='B'+str(i);a=A['mean',m,t]
   def ci(v):return '%.5f [%.5f, %.5f]'%tuple(v[:3])
   emit('|'+m+'|'+''.join('%.5f|'%A[s,m,t][0] for s in ['PTB','NB'])+ci(a)+'|'+''.join(('%.5f'%v if np.isfinite(v) else '—')+'|' for v in a[3::3])+(ci(C['mean',m,t]) if i!=9 else '—')+'|')
 emit('\n## 按源库验证 Macro-AUROC 选择的轮次\n')
 for src in ['PTB','NB']:
  for m in ['B4','B5']:
   r=np.load(D/f'{src}_{m}.npz');emit('- %s %s 第 %d 轮，验证值 %.5f'%(src,m,r['epoch'],r['auc']))
print('Verified 56 task AUROCs and APs, macro and paired estimates.')
