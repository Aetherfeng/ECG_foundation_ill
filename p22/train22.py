"""P22 source-only development. No external predictions in this process."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,copy,json,time,csv
from pathlib import Path
import numpy as np, torch
from torch import nn
from scipy.stats import rankdata
O=Path(__file__).resolve().parent
D=Path('work/p22');D.mkdir(exist_ok=True)
torch.set_num_threads(2)
seeds=[42,123,2025,3407,7777]
routes={'PTB':['S7','S7','S5','S7'],'NB':['S7','S7','S3','S7']}
def auc(y,s):
    n=y.sum()
    return (rankdata(s)[y==1].sum()-n*(n+1)/2)/n/(len(y)-n)

def data(db,sp,tag,route,stats=None):
    a=np.load(f'work/p8/{db}_{sp}.npz')
    if tag=='M':
        m=np.load(f'work/p9/measure_{db}_{sp}.npz')
        np.testing.assert_array_equal(m['ids'],a['ids'])
        x=m['x']
        if stats is None:stats=(np.nanmean(x,0),np.maximum(np.nanstd(x,0),1e-6))
        f=[torch.tensor(np.c_[np.nan_to_num((x-stats[0])/stats[1]),np.isnan(x)],device='cuda',dtype=torch.float32)]
    else:
        ids=np.load(f'work/v2/{db}_{sp}.npz')['ids']
        keep=np.isin(ids,a['ids'])
        np.testing.assert_array_equal(ids[keep],a['ids'])
        parts={k:[] for k in set(route)}
        for i in range(0,len(ids),1024):
            with np.load(f'work/layers/{db}_{sp}_{i}.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids[i:i+1024])
                for k in parts:parts[k].append(z[k])
        x={k:torch.tensor(np.concatenate(v)[keep],device='cuda') for k,v in parts.items()}
        if stats is None:stats={k:(v.nanmean(0),v.std(0).clamp_min(1e-6)) for k,v in x.items()}
        x={k:(v-stats[k][0])/stats[k][1] for k,v in x.items()}
        f=[x[k] for k in route]
    assert all(t.isfinite().all() for t in f)
    return f,torch.tensor(a['y'],device='cuda',dtype=torch.float32),stats

class Block(nn.Module):
    def __init__(self,d,c):
        super().__init__()
        w=c['width']
        def layer(n):
            op=[nn.Linear(n,w)]
            if c['norm']!='none':op.append(dict(BN=nn.BatchNorm1d,LN=nn.LayerNorm)[c['norm']](w))
            return nn.Sequential(*op,getattr(nn,c['act'])(),nn.Dropout(c['drop']))
        self.first=layer(d)
        self.extra=nn.ModuleList(layer(w) for _ in range(c['depth']-1))
        self.res=c['res']
    def forward(self,x):
        x=self.first(x)
        for layer in self.extra:x=x+layer(x) if self.res else layer(x)
        return x

class Model(nn.Module):
    def __init__(self,dims,c):
        super().__init__()
        self.blocks=nn.ModuleList(Block(d,c) for d in dims)
        self.head=nn.Linear(c['width']*(2 if len(dims)>1 else 1),3)
        if len(dims)==1:nn.init.zeros_(self.head.bias)
    def forward(self,*x):
        h=self.blocks[0](x[0])
        if len(x)==1:return self.head(h)
        z=torch.stack([self.blocks[i](x[i]) for i in range(1,4)],1)
        return (torch.cat([h[:,None].expand(-1,3,-1),z],2)*self.head.weight).sum(-1)+self.head.bias

def base(tag):
    return dict(width=64 if tag=='M' else 128,depth=1,res=False,norm='none',drop=0. if tag=='M' else .2,
                act='GELU',opt='AdamW',schedule='fixed',epochs=50)

def fit(src,tag,name,c,seed,sets):
    path=D/f'{src}_{tag}_{name}_{seed}.pt'
    if path.exists():
        saved=torch.load(path,weights_only=False,map_location='cpu')
        assert saved['config']==c
        return saved['row']
    (x,y),(v,z)=sets
    torch.manual_seed(812 if tag=='M' and seed==42 else seed)
    model=Model([u.size(1) for u in x],c).cuda()
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    opt=(torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True) if c['opt']=='AdamW'
         else torch.optim.NAdam(model.parameters(),lr=.001,weight_decay=.01,decoupled_weight_decay=True))
    schedule=c['schedule']
    if schedule=='cos':sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,c['epochs'],eta_min=1e-5)
    if schedule=='plateau':sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=3,threshold=0)
    loss=nn.BCEWithLogitsLoss(pos_weight=(1-y).sum(0)/y.sum(0),reduction='none')
    best=-1;history=[];start=time.monotonic()
    for e in range(1,c['epochs']+1):
        model.train()
        total=torch.zeros((),device='cuda')
        for b in torch.randperm(len(y),generator=gen).cuda().split(2048):
            opt.zero_grad(set_to_none=True)
            l=loss(model(*(t[b] for t in x)),y[b]).mean(0).sum()
            total+=l.detach()*len(b)
            l.backward();opt.step()
        model.eval()
        with torch.no_grad():pred=model(*v).cpu().numpy()
        scores=[auc(r,s) for r,s in zip(z.T,pred.T)]
        val=float(np.mean(scores))
        assert np.isfinite(val)
        history.append([e,opt.param_groups[0]['lr'],total.item()/len(y),val,*scores])
        if val>best:
            best=val;at=e;state=copy.deepcopy(model.state_dict())
        if schedule=='cos':sched.step()
        if schedule=='plateau':sched.step(val)
        if e-at>=8:break
    row=[src,tag,name,seed,at,e,best,sum(p.numel() for p in model.parameters()),round(time.monotonic()-start,2)]
    torch.save(dict(config=c,state=state,row=row,history=history),path)
    print(*row,flush=True)
    return row

def develop(src,tag):
    route=routes[src]
    x,y,stats=data(src,'train',tag,route)
    v,z,_=data(src,'val',tag,route,stats)
    sets=((x,y),(v,z.cpu().numpy()))
    default=base(tag)
    std=default|dict(epochs=200 if tag=='M' else 50)
    groups=[{'cos':dict(schedule='cos'),'plateau':dict(schedule='plateau')},
            {'wide':dict(width=std['width']*2),'deep':dict(depth=2),'residual':dict(depth=2,res=True)},
            {'BN':dict(norm='BN'),'LN':dict(norm='LN')},
            {f'drop{d}':dict(drop=d) for d in [0.,.1,.2,.4] if d!=std['drop']},
            {'ReLU':dict(act='ReLU'),'PReLU':dict(act='PReLU')},
            {'NAdam':dict(opt='NAdam')}]
    configs={'base':default}
    if tag=='M':configs['extended']=std
    results={k:fit(src,tag,k,c,42,sets) for k,c in configs.items()}
    bestref=results['extended' if tag=='M' else 'base'][6]
    combo=std.copy()
    for group in groups:
        for k,change in group.items():
            configs[k]=std|change
            results[k]=fit(src,tag,k,configs[k],42,sets)
        winner=max(group,key=lambda k:results[k][6])
        if results[winner][6]>bestref:combo.update(group[winner])
    if combo not in configs.values():
        configs['combo']=combo
        results['combo']=fit(src,tag,'combo',combo,42,sets)
    win=max(results,key=lambda k:results[k][6])
    return dict(configs=configs,winner=win)

if __name__=='__main__':
    lock={}
    for tag in ['M','N0']:
        for src in routes:
            lock[src+'_'+tag]=develop(src,tag)
    path=D/'lock.json'
    if path.exists():assert json.loads(path.read_text())==lock
    path.write_text(json.dumps(lock,indent=2))
