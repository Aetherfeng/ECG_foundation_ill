"""P23 source-only pilot. No evaluation of target records."""
import sys
from pathlib import Path
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'p22'))
from train22 import torch,nn,np,json,copy,csv,data,Model,base,routes,auc
from scipy.special import expit
D=Path('work/p23');D.mkdir(exist_ok=True)
def metrics(y,s):
    ix=np.argsort(-s);end=np.r_[np.diff(s[ix])!=0,True]
    tp=y[ix].cumsum()[end]
    return [auc(y,s),np.diff(np.r_[0,tp])@(tp/np.arange(1,len(y)+1)[end])/tp[-1],np.mean((s-y)**2)]
def write(file,cols,rows):
    with open(O/file,'w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(cols.split());w.writerows(rows)
def macro(y,p):
    return np.mean([auc(t,s) for t,s in zip(y.T,p.T)])
def make(dims,tag,seed):
    torch.manual_seed(812 if tag=='M' else seed)
    model=Model(dims,base(tag))
    model.aux=nn.Linear(base(tag)['width'],1)
    return model.cuda()
def fit(src,tag,seed,x,y,v,z):
    model=make([u.shape[1] for u in x],tag,seed)
    activation=[]
    hook=model.blocks[0].register_forward_hook(lambda m,i,o:activation.append(o))
    def losses(xx,yy):
        activation.clear()
        main=loss(model(*xx),yy).mean(0).sum()
        logits=model.aux(activation.pop())
        aux=nn.functional.binary_cross_entropy_with_logits(logits,torch.full_like(logits,.5))
        return main,aux
    loss=nn.BCEWithLogitsLoss(pos_weight=(1-y).sum(0)/y.sum(0),reduction='none')
    model.eval()
    with torch.no_grad():
        main,aux=losses(x,y)
        scale=(main/aux).item()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True)
    torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
    best=-1;trace=[]
    for epoch in range(1,51):
        model.train()
        for ix in torch.randperm(len(y),generator=gen).cuda().split(2048):
            opt.zero_grad(set_to_none=True)
            a,b=losses([t[ix] for t in x],y[ix])
            (a+scale*b).backward();opt.step()
        model.eval();activation.clear()
        with torch.no_grad():
            p=model(*v).cpu().numpy()
            rms=(model.aux(activation.pop()).sigmoid()-.5).square().mean().sqrt().item()
        score=macro(z,p)
        trace.append([src,tag,seed,epoch,score,rms])
        if score>best:
            at=epoch;best=score;state=copy.deepcopy(model.state_dict());pred=p
        if epoch-at>=8:break
    hook.remove()
    torch.save(state,D/f'{src}_{tag}_{seed}.pt')
    np.save(D/f'{src}_{tag}_{seed}.npy',pred)
    print(src,tag,seed,at,best,flush=True)
    return pred,[src,tag,seed,scale,at,epoch,best,trace[at-1][-1]],trace
def weights(src):
    w=np.array(json.loads((O.parent/'p142/audit.json').read_text())[src]['weights'])
    w[1]=0
    return w/w.sum(0)
def fuse(p,w,r2):
    for suf in ['','plus','R']:
        b=p['N0'+suf]*w[0]+p['M'+suf]*w[2]
        p['B8'+suf]=b
        p['B9'+suf]=(b+r2)/2
def pilot():
    rows=[];fits=[];curves=[];scores={}
    lock=json.loads((O.parent/'p22/selection.json').read_text())
    for src,dst in [('PTB','NB'),('NB','PTB')]:
        rev=np.load(f'work/p18/{dst}_all.npz')
        mask=rev['split']=='val';idx=rev['i'][mask];r2=rev['R2'][mask]
        meta=np.load(f'work/p8/{src}_val.npz')
        np.testing.assert_array_equal(idx,np.flatnonzero(~np.isin(meta['g'],np.load(f'work/p14_llm/{src}_pilot.npz')['groups'])))
        np.testing.assert_array_equal(meta['y'][idx],rev['y'][mask])
        np.testing.assert_array_equal(meta['g'][idx],rev['g'][mask])
        Y=meta['y'][idx].astype(float);p={}
        for tag in ['M','N0']:
            x,y,stats=data(src,'train',tag,routes[src])
            v,z,_=data(src,'val',tag,routes[src],stats)
            pred,row,trace=fit(src,tag,42,x,y,v,z.cpu().numpy())
            fits.append(row);curves.extend(trace)
            def prob(logits):return np.round(expit(logits[idx].astype(float)),4)
            p[tag+'R']=prob(pred)
            p[tag]=prob(np.load(f'work/p20/{src}_42_{tag}.npz')['val'])
            winner=lock[src+'_'+tag]['winner']
            state=torch.load(f'work/p22/{src}_{tag}_{winner}_42.pt',map_location='cpu',weights_only=False)
            net=Model([t.shape[1] for t in v],state['config']).cuda()
            net.load_state_dict(state['state']);net.eval()
            with torch.no_grad():logits=net(*v).cpu().numpy()
            assert abs(macro(z.cpu().numpy(),logits)-state['row'][6])<1e-8
            p[tag+'plus']=prob(logits)
        fuse(p,weights(src),r2)
        for k,a in p.items():
            values=np.array([metrics(t,s) for t,s in zip(Y.T,a.T)])
            scores[src,k]=np.vstack([values,values.mean(0)])
    for k in p:
        scores['mean',k]=(scores['PTB',k]+scores['NB',k])/2
    for (src,k),arr in scores.items():
        for t,r in zip(['CD','LVH','STD','Macro'],arr):rows.append([src,k,t,*r])
    write('validation.csv','source model task AUROC AP Brier',rows)
    write('fits.csv','source tag seed scale best_epoch stopped_epoch full_val_macro aux_rms',fits)
    write('curves.csv','source tag seed epoch full_val_macro aux_rms',curves)
    passed=all(scores['mean',k+'R'][-1,0]>scores['mean',k][-1,0] for k in ('B8','B9'))
    print('Gate:',passed)
    (D/'gate.json').write_text(json.dumps(bool(passed)))
if __name__=='__main__':pilot()
