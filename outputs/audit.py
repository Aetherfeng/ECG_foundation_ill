import csv,ast,collections,pathlib
W=pathlib.Path('work')
codes=dict(zip('1AVB CRBBB IRBBB CLBBB LAFB IVCD'.split(),'270492004 713427006 713426002 733534002 445118002 698252002'.split()))
dx={r['SNOMEDCTCode']:r for r in csv.DictReader(open(W/'dx.csv'))}
scp=list(csv.DictReader(open(W/'scp.csv',encoding='utf8')))
diag={r[''] for r in scp if r['diagnostic']=='1.0'}
cd={r[''] for r in scp if r['diagnostic_class']=='CD'}
assert set(codes)<=cd
rows=list(csv.DictReader(open(W/'ptbxl_database.csv',encoding='utf8')))
patients={}; counts=collections.Counter(); freq=collections.Counter()
for r in rows:
 s=ast.literal_eval(r['scp_codes']); f=int(r['strat_fold']); p=r['patient_id']
 assert p and patients.setdefault(p,f)==f and 1<=f<=10
 k=set(s)&codes.keys()
 freq.update(k)
 y=1 if k else -1 if cd.intersection(s) or not diag.intersection(s) else 0
 r['split']='train' if f<9 else 'val' if f==9 else 'test'
 r['CD']=y
 counts[r['split'],y]+=1
print(len(rows),len(patients),counts)
for c,v in codes.items():print(c,freq[c],v,dx[v]['Dx'],dx[v]['Ningbo'])
with open(W/'index.csv','w',newline='') as h:
 w=csv.DictWriter(h,fieldnames='ecg_id patient_id filename_hr split CD'.split(),extrasaction='ignore');w.writeheader();w.writerows(rows)

