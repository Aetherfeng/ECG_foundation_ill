import zipfile,csv,hashlib,collections,random,io,re
import numpy as np
from scipy.io import loadmat
z=zipfile.ZipFile('work/ecg-arrhythmia-1.0.0.zip')
root=z.namelist()[0].split('/')[0]+'/'
sha={s.split()[-1]:s.split()[0] for s in z.read(root+'SHA256SUMS.txt').decode().splitlines()}
def read(s):
 b=z.read(s)
 assert hashlib.sha256(b).hexdigest()==sha[s[len(root):]],s
 return b
core=set('270492004 713427006 713426002 733534002 445118002 698252002'.split())
other=set('195042002 54016002 28189009 27885002 233917008 164909002 59118001 74390002 6374002 426183003 251120003 445211001 65778007'.split())
rows=[];seen={};cnt=collections.Counter()
for i,s,c in csv.reader(open('work/nb.csv')):
 d=set(c.split(';'))
 y=1 if core&d else -1 if other&d or not c else 0
 h=[l.split() for l in read(s).decode().splitlines() if l.strip()]
 b=read(s[:-3]+'mat')
 if not (h[0][1:]==['12','500','5000'] and [l[-1].upper() for l in h[1:13]]=='I II III AVR AVL AVF V1 V2 V3 V4 V5 V6'.split() and all(l[2]=='1000/mV' for l in h[1:13])):
  cnt[y,'header']+=1;rows.append([i,s,y,'header','excluded']);print(i,h[0]);continue
 x=loadmat(io.BytesIO(b))['val']
 assert x.shape==(12,5000)
 dup=hashlib.sha256(x.tobytes()).hexdigest()
 reason='ok'
 if not np.isfinite(x).all() or (x== -32768).any() or (np.ptp(x.astype(float),axis=1)==0).any():reason='invalid_or_flat'
 elif dup in seen:reason='duplicate'
 seen[dup]=i
 cnt[y,reason]+=1
 rows.append([i,s,y,reason,'excluded'])
 if len(rows)%5000==0:print(len(rows))
rng=random.Random(42)
for y in (1,0):
 a=[r for r in rows if r[2]==y and r[3]=='ok'];rng.shuffle(a)
 for j,r in enumerate(a):r[4]='test' if j<round(len(a)*.1) else 'val' if j<round(len(a)*.2) else 'train'
print(cnt,collections.Counter((r[2],r[4]) for r in rows))
assert len(rows)==34905
with open('work/nb_split.csv','w',newline='') as f:csv.writer(f).writerows(rows)
