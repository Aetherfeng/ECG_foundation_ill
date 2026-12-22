import numpy as np,io,csv,hashlib,zipfile,collections,json
from scipy.io import loadmat
from pathlib import Path
p=Path('work')
z=zipfile.ZipFile(p/'ecg-arrhythmia-1.0.0.zip')
rows=list(csv.reader(open(p/'nb_split.csv')))
assert len(set(r[0] for r in rows))==len(rows)==34905
pt=zipfile.ZipFile(p/'ptb.zip')
root=next(s[:-len('ptbxl_database.csv')] for s in pt.namelist() if s.endswith('ptbxl_database.csv'))
def digest(x):return hashlib.sha256(x.astype('<i4').tobytes()).digest()
ptkeys={digest(np.frombuffer(pt.read(root+r['filename_hr']+'.dat'),'<i2').reshape(5000,12).T) for r in csv.DictReader(open(p/'index.csv'))}
counts=collections.Counter();seen=[{}, {},{}];tags=set()
for i,s,y,reason,split in rows:
 h=z.read(s).decode()
 tags.update(l.split(':')[0] for l in h.splitlines() if l.startswith('#'))
 x=loadmat(io.BytesIO(z.read(s[:-3]+'mat')))['val'].astype('int32')
 k=digest(x)
 if k in ptkeys:counts['cross_db']+=1
 if k in seen[0]:counts['raw_repeated']+=1
 seen[0][k]=split
 if split=='excluded':continue
 counts['included']+=1
 for j,key in [(1,k),(2,digest(x-x[:,:1]))]:
  if key in seen[j]:
   counts[str(j)+'_repeated']+=1
   if seen[j][key]!=split:counts[str(j)+'_cross_split']+=1
  seen[j][key]=split
out={k:counts[k] for k in ['included','raw_repeated','cross_db','1_repeated','1_cross_split','2_repeated','2_cross_split']}
out['fields']=sorted(tags);print(out)
Path('duplicate_summary.json').write_text(json.dumps(out,indent=2))
