from audit import audit
from experiment import *
def write(name,header,rows):
 with open(O/name,'w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header.split());w.writerows(rows)
def checked(y,s):
 z=metrics(y,s);p=s[y==1,None];q=s[y==0]
 ref=[(p>q).mean()+.5*(p==q).mean(),np.mean([y[s>=v].mean() for v in p[:,0]]),sum((a-b)**2 for a,b in zip(y,s))/len(y)]
 np.testing.assert_allclose(z,ref,rtol=0,atol=1e-10)
 return z
def report():
 assert read(O/'prompts.json')==dict(**settings,prompts=prompts)
 _,pilot=audit('pilot');pred,usage=audit('test')
 write('api_usage.csv','stage model attempts valid retries input_hit input_miss output total_tokens estimated_USD missing_usage elapsed_s',pilot+usage)
 rows=[];pairs=[];detail=[];quality=[];lines=[]
 old=list(csv.DictReader(open(api.O/'metrics.csv')))
 for db,dst,title in [('PTB','NB','德国 → 宁波'),('NB','PTB','宁波 → 德国')]:
  f=np.load(P/f'{db}_test.npz');y=f['y'];idx=f['index']
  assert np.array_equal(np.load(D/f'test_{db}.npz')['ix'],idx)
  assert np.array_equal(np.load(W/'p8'/f'{dst}_test.npz')['y'][idx],y)
  res={}
  for l in levels:
   s=np.array([pred[db,i,l] for i in range(300)])
   assert s.shape==y.shape==(300,3)
   z=np.array([checked(a,b) for a,b in zip(y.T,s.T)])
   res[l]=np.vstack([z,z.mean(0)])
   for j,t in enumerate(tasks+['macro']):rows.append([db,dst,l,t,*res[l][j]])
   for j,t in enumerate(tasks):
    vals,c=np.unique(s[:,j],return_counts=True)
    quality.append([db,dst,l,t,len(vals),int(max(c)),int(y[:,j].sum())])
   detail.extend([db,dst,i,int(idx[i]),l,*v] for i,v in enumerate(s))
   print(db,l,res[l].round(5).tolist())
  for l,b in [('R3','R2'),('R4','R3'),('R6','R3'),('R6','R4')]:
   for j,t in enumerate(tasks+['macro']):pairs.append([db,dst,l,b,t,*(res[l][j]-res[b][j])])
  lines.extend(['','## '+title,'',f'300 条记录，CD、LVH、STD 阳性分别为 {int(y[:,0].sum())}、{int(y[:,1].sum())}、{int(y[:,2].sum())} 条。'])
  for j,k in enumerate(['AUROC','AUPRC','Brier']):
   lines.extend(['','### '+k+(' ↓' if j==2 else ' ↑'),'','|组别|CD|LVH|STD|等权平均|','|---|---:|---:|---:|---:|'])
   for l in levels:lines.append('|'+l+'|'+'|'.join(f'{v:.5f}' for v in res[l][:,j])+'|')
   for l in ['W0','L3']:
    vs=[next(float(r[k]) for r in old if r['source']==db and r['model']==l and r['task']==t) for t in tasks+['macro']]
    lines.append('|历史 '+l+'|'+'|'.join(f'{v:.5f}' for v in vs)+'|')
 assert len(rows)==32 and len(detail)==2400 and len(pairs)==32
 write('metrics.csv','source target model task AUROC AUPRC Brier',rows)
 write('comparisons.csv','source target model reference task delta_AUROC delta_AUPRC delta_Brier',pairs)
 write('quality.csv','source target model task distinct_scores largest_tie_group positives',quality)
 write('predictions.csv','source target position test_index model CD LVH STD',detail)
 (D/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 print(usage[-1])
if __name__=='__main__':report()
