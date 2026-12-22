"""Descriptive task audit. Never overwrite the historical CD target."""
import csv,ast,collections,itertools
from pathlib import Path
W=Path('work')
def read(n):return csv.DictReader(open(W/n,encoding='utf-8-sig'))
def write(p,header,rows):
 with open(p,'w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
def S(t):return set(t.split())
mapping={
'CD':('1AVB CRBBB IRBBB CLBBB LAFB IVCD','270492004 713427006 713426002 733534002 445118002 698252002'),
'HYP':('LVH RVH','164873001 89792004'),
'MI':('IMI ASMI ILMI AMI ALMI LMI IPLMI IPMI PMI','164865005 54329005 57054005 164867002'),
'STTC':('STD_ STE_ TAB_ INVT','429622005 164931005 164934002 59931005'),
'AF':('AFIB','164889003'),
'NORM':('NORM',''),
'LVH':('LVH','164873001'),'RVH':('RVH','89792004'),'septal':('SEHYP',''),
'MI_anterior':('AMI','54329005'),'MI_acute':('','57054005'),'MI_old':('','164867002'),'MI_unspecified':('','164865005'),
'injury':('INJAS INJAL INJIN INJLA INJIL',''),'Q_abnormal':('QWAVE','164917005'),
'ST_depression':('STD_','429622005'),'ST_elevation':('STE_','164931005'),'T_inversion':('INVT','59931005'),'T_abnormal':('TAB_','164934002'),
'AFL':('AFLT','164890007'),'sinus':('SR','426783006')}
tasks=list(mapping)[:6]
scp=list(read('scp.csv'));diag={r[''] for r in scp if r['diagnostic']=='1.0'}
for c in ['HYP','MI','STTC']:
 mapping[c+'_broad']=(' '.join(sorted(r[''] for r in scp if r['diagnostic_class']==c)),'')
pt={r['ecg_id']:r for r in read('index.csv')}
nb={r[0]:r for r in csv.reader(open(W/'nb_split.csv'))}
def stream(j):
 if not j:
  for r in read('ptbxl_database.csv'):
   i=r['ecg_id'];q=pt[i];yield i,ast.literal_eval(r['scp_codes']),q['split'],int(q['CD']),r
 else:
  for i,s,c in csv.reader(open(W/'nb.csv')):
   q=nb[i];yield i,dict.fromkeys(c.split(';'),None),q[4],int(q[2]),{}
summary=[];pairs=[];details=[];aud=[]
for j,name in enumerate(['PTB-XL','Ningbo']):
 rules={t:S(v[j]) for t,v in mapping.items()}
 counts=collections.Counter();sub=collections.Counter();co=collections.Counter();audit=collections.Counter();private=[]
 for i,d,split,y,r in stream(j):
  k=set(d);hits={t for t,v in rules.items() if v&k}
  assert ('CD' in hits)==(y==1)
  normal=not j and d.get('NORM')==100 and (k-{'NORM','SR'}==set()) and r['validated_by_human']=='True'
  # Only explicit, isolated normal statements with human validation serve as negative proxies.
  vals={t:1 if t in hits else 0 if normal and t!='NORM' else -1 for t in tasks}
  if not j and 'NORM' not in hits and any(d[c]==100 for c in k&diag) and r['validated_by_human']=='True':vals['NORM']=0
  private.append([i,split,y]+list(vals.values()))
  for g in ['all',split]:
   for t,v in vals.items():counts[g,t,v]+=1
   for t in hits:sub[g,t]+=1
   for a,b in itertools.combinations(tasks,2):co[g,a,b]+=int(a in hits and b in hits)
  audit['CD_V1_'+str(y)]+=1
  if y==0:
   audit['CD_V1_neg_no_strict_proxy']+=int(not normal)
   if j:audit['CD_V1_neg_sinus_only']+=int(k=={'426783006'})
   else:audit['CD_V1_neg_not_human_validated']+=int(r['validated_by_human']!='True')
  if not j:
   if y==1:
    m=max(d[c] for c in k&rules['CD']);audit['CD_max_likelihood_'+str(m)]+=1
   if 'MI' in hits:audit['MI_stage1_'+(r['infarction_stadium1'] or 'missing')]+=1
   audit['NORM_plus_other_diagnostic']+=int('NORM' in k and len(k&diag)>1)
  else:audit['sinus_plus_other_code']+=int('sinus' in hits and len(k)>1)
  audit['HYP_LVH_RVH_both']+=int({'LVH','RVH'}<=hits)
  audit['CD_AFL']+=int({'CD','AFL'}<=hits)
 for g in ['all','train','val','test','excluded']:
  if not sum(counts[g,'CD',v] for v in [-1,0,1]):continue
  for t in tasks:summary.append([name,g,t,*[counts[g,t,v] for v in [1,0,-1]]])
  for t,v in rules.items():details.append([name,g,t,mapping[t][j],sub[g,t] if v else 'NA'])
  for a,b in itertools.combinations(tasks,2):pairs.append([name,g,a,b,co[g,a,b] if rules[a] and rules[b] else 'NA'])
 aud.extend([name,t,n] for t,n in sorted(audit.items()))
 write(W/(name+'_labels.csv'),'id split CD_V1 '+' '.join(tasks),private)
write('label_counts.csv','source split task positive negative_proxy unknown',summary)
write('cooccurrence.csv','source split task1 task2 both_positive',pairs)
write('subtypes.csv','source split task codes positive',details)
write('checks.csv','source check count',aud)

