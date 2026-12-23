from extract import *
import extract
for db,sub in [('PTB','ptbxl'),('NB','ningbo')]:
 init(db,sys.argv[1])
 extract.vr=VietorisRipsPersistence(metric='euclidean',homology_dimensions=(1,),n_jobs=1)
 a=np.load(D/sub/'pilot.npz')
 loc={r['ecg_id']:r['filename_hr'] for r in csv.DictReader(open(W/'index.csv'))} if db=='PTB' else {r[0]:r[1][:-4] for r in csv.reader(open(W/'nb_split.csv'))}
 t=time.perf_counter()
 for j,r in enumerate(json.loads(str(a['meta']))[:12]):
  meta,b=extract.extract((db,r[0],'train',loc[r[0]]))
  assert np.array_equal(a['b'][j],b)
 print(db,(time.perf_counter()-t)/12)

