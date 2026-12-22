import zipfile,csv,re,collections,hashlib
z=zipfile.ZipFile('work/ecg-arrhythmia-1.0.0.zip')
a=z.namelist();root=a[0].split('/')[0]+'/'
print(z.read(root+'SHA256SUMS.txt')[:140])
print([s for s in z.read(root+'ConditionNames_SNOMED-CT.csv').decode('latin1').splitlines() if re.search('block|conduc|fascic|pre.exc|WPW',s,re.I)])
h={int(s[-9:-4]):s for s in a if s.endswith('.hea')}
print(len(h),len(set(range(10647,45552))-h.keys()))
freq=collections.Counter();rr=[]
for i,s in sorted(h.items()):
 if i<10647:continue
 t=z.read(s).decode();d=set(re.search('#Dx: *(.*)',t)[1].strip().split(','))
 freq.update(d);rr.append((i,s,';'.join(sorted(d))))
print([(r['Abbreviation'],freq[r['SNOMEDCTCode']],r['Ningbo']) for r in csv.DictReader(open('work/dx.csv'))])
print(freq)
csv.writer(open('work/nb.csv','w',newline='')).writerows(rr)
