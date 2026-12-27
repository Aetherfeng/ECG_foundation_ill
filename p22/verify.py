"""Require frozen source-only selection before running external inference."""
from train22 import *
from scipy.special import expit

def write(file,cols,rows):
    with open(O/file,'w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(cols.split());w.writerows(rows)

def hist(src,dst,seed,tag,a):
    old=np.load(f'work/p20/{src}_{seed}_{tag}.npz')
    new=np.load(f'work/p20/{src}_{seed}_{tag}_new.npz')
    return np.vstack([(old[dst] if sp=='test' else new[sp])[a['i'][a['split']==sp]]
                      for sp in ['train','val','test']])

def main():
    lock=json.loads((D/'lock.json').read_text())
    (O/'selection.json').write_text(json.dumps(lock,indent=2)+'\n')
    audit=json.loads((O.parent/'p142/audit.json').read_text())
    rows=[];curves=[]
    for src,dst in [('PTB','NB'),('NB','PTB')]:
        a=dict(np.load(f'work/p18/{src}_all.npz'))
        assert len(a['y'])==(32281 if src=='PTB' else 20805)
        w=np.array(audit[src]['weights']);w[1]=0;w/=w.sum(0)
        allpred={s:{} for s in seeds}
        for tag in ['M','N0']:
            route=routes[src]
            entry=lock[src+'_'+tag];win=entry['winner']
            configs=entry['configs']
            x,y,stats=data(src,'train',tag,route)
            v,z,_=data(src,'val',tag,route,stats)
            sets=((x,y),(v,z.cpu().numpy()))
            for seed in seeds:
                for k in (configs if seed==42 else dict.fromkeys(['base',win])):
                    row=fit(src,tag,k,configs[k],seed,sets)
                    rows.append(row+[int(k==win)])
                    saved=torch.load(D/f'{src}_{tag}_{k}_{seed}.pt',map_location='cpu',weights_only=False)
                    curves.extend([row[:4]+t for t in saved['history']])
            test=[]
            for sp in ['train','val','test']:
                f,yy,_=data(dst,sp,tag,route,stats)
                mask=a['split']==sp;idx=a['i'][mask]
                p=np.load(f'work/p8/{dst}_{sp}.npz')
                np.testing.assert_array_equal(yy.cpu().numpy()[idx],a['y'][mask])
                np.testing.assert_array_equal(p['g'][idx],a['g'][mask])
                test.append((f,idx))
            for seed in seeds:
                old=hist(src,dst,seed,tag,a)
                pred=allpred[seed]
                pred[tag]=np.round(expit(old.astype(float)),4)
                for k,arm in [('base','matched'),(win,'plus')]:
                    model=Model([u.shape[1] for u in x],configs[k]).cuda()
                    state=torch.load(D/f'{src}_{tag}_{k}_{seed}.pt',map_location='cpu',weights_only=False)
                    model.load_state_dict(state['state']);model.eval()
                    with torch.no_grad():raw=np.vstack([model(*f).cpu().numpy()[idx] for f,idx in test])
                    pred[tag+arm]=np.round(expit(raw.astype(float)),4)
                    if k=='base':
                        print('replay',src,tag,seed,np.max(abs(raw-old)),flush=True)
                if seed==42:
                    assert abs(next(r[6] for r in rows if r[:4]==[src,tag,'base',42])-np.load(f'work/p18/{src}_{tag}.npz')['info'][1])<1e-5
            del test,x,v,sets
        for seed,pred in allpred.items():
            for suffix in ['','matched','plus']:
                b=pred['N0'+suffix]*w[0]+pred['M'+suffix]*w[2]
                pred['B8'+suffix]=b
                pred['B9'+suffix]=(b+a['R2'])/2
            if seed==42:
                for k,ref in [('B8','Wminus'),('B9','M1')]:
                    np.testing.assert_allclose(pred[k],a[ref],atol=1e-14,rtol=0)
            np.savez(D/f'{src}_{seed}.npz',**pred)
    write('validation.csv','source expert config seed best_epoch stopped_epoch val_macro params seconds selected',rows)
    write('curves.csv','source expert config seed epoch lr train_loss macro CD LVH STD',curves)
if __name__=='__main__':main()
