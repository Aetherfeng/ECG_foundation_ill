"""Run only after the two source validation contrasts pass."""
from pilot import *
from train22 import seeds
import evaluate as ev

def run():
    assert json.loads((D/'gate.json').read_text()) is True
    fits=[];traces=[]
    for src,dst in [('PTB','NB'),('NB','PTB')]:
        a=np.load(f'work/p18/{src}_all.npz')
        predictions={s:{} for s in seeds}
        for tag in ['M','N0']:
            x,y,stats=data(src,'train',tag,routes[src])
            v,z,_=data(src,'val',tag,routes[src],stats)
            for seed in seeds[1:]:
                _,row,trace=fit(src,tag,seed,x,y,v,z.cpu().numpy())
                fits.append(row);traces.extend(trace)
            for sp in ['train','val','test']:
                xx,yy,_=data(dst,sp,tag,routes[src],stats)
                mask=a['split']==sp;idx=a['i'][mask]
                meta=np.load(f'work/p8/{dst}_{sp}.npz')
                np.testing.assert_array_equal(yy.cpu().numpy()[idx],a['y'][mask])
                np.testing.assert_array_equal(meta['g'][idx],a['g'][mask])
                for seed in seeds:
                    m=make([t.shape[1] for t in xx],tag,seed)
                    m.load_state_dict(torch.load(D/f'{src}_{tag}_{seed}.pt',weights_only=True))
                    m.eval()
                    with torch.no_grad():
                        pred=m(*xx).cpu().numpy()[idx]
                    predictions[seed].setdefault(tag+'R',np.empty_like(a['y'],dtype=float))[mask]=np.round(expit(pred.astype(float)),4)
        for seed,p in predictions.items():
            prev=np.load(f'work/p22/{src}_{seed}.npz')
            for tag in ['M','N0','Mplus','N0plus']:p[tag]=prev[tag]
            fuse(p,weights(src),a['R2'])
            for tag in ['B8','B9','B8plus','B9plus']:
                np.testing.assert_array_equal(p[tag],prev[tag])
            np.savez(D/f'{src}_{seed}.npz',**p)
    write('repeat_fits.csv','source tag seed scale best_epoch stopped_epoch full_val_macro aux_rms',fits)
    write('repeat_curves.csv','source tag seed epoch full_val_macro aux_rms',traces)

if __name__=='__main__':
    run()
