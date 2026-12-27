"""Paired bootstrap across frozen fits, resampling the same target groups for every seed."""
from verify import write
from train22 import *
from scipy.stats import rankdata
tasks=['CD','LVH','STD','Macro']
models=['B8','B9','B8matched','B9matched','B8plus','B9plus']
comparisons=[('B9','B8'),('B8plus','B8'),('B9plus','B9'),('B9plus','B8plus'),
             ('B8plus','B8matched'),('B9plus','B9matched'),('B9matched','B8matched')]

def stats(y,s):
    ix=np.argsort(-s);end=np.r_[np.diff(s[ix])!=0,True]
    tp=y[ix].cumsum()[end]
    return [auc(y,s),np.diff(np.r_[0,tp])@(tp/np.arange(1,len(y)+1)[end])/tp[-1],
            np.mean((s-y)**2),np.mean(s[y==1]>=.5),np.mean(s[y==0]<.5)]

def boot(y,s,B):
    # Sort once, use weighted counts at the end of each distinct score.
    ix=np.argsort(s)
    end=np.flatnonzero(np.r_[np.diff(s[ix])!=0,True])
    def tensor(z):return torch.as_tensor(z,device='cuda')
    iy=tensor(y[ix].astype(np.int32))
    idx=tensor(ix);k=tensor(end)
    out=[]
    for batch in B.split(200):
        w=batch.index_select(1,idx).int()
        p=(w*iy).cumsum(1,dtype=torch.int32).index_select(1,k)
        n=w.cumsum(1,dtype=torch.int32).index_select(1,k)-p
        dp=torch.diff(p,dim=1,prepend=torch.zeros_like(p[:,:1]))
        dn=torch.diff(n,dim=1,prepend=torch.zeros_like(n[:,:1]))
        out.append(((2*n-dn).long()*dp).sum(1).double()/(2*p[:,-1].double()*n[:,-1]))
    z=torch.cat(out).cpu().numpy()
    assert np.isfinite(z).all() and abs(z[0]-auc(y,s))<1e-12
    return z

def main():
    rng=np.random.default_rng(42)
    hist={(r['source'],int(r['seed']),r['model'],r['task']):[float(r[k]) for k in ['AUROC','AP','Brier']]
          for r in csv.DictReader(open(O.parent/'p20/seeds.csv'))}
    results={};draws={};raw=[];summary=[];contrasts=[]
    for src in ['PTB','NB']:
        a=np.load(f'work/p18/{src}_all.npz')
        y=a['y'].astype(float)
        groups,g=np.unique(a['g'],return_inverse=True)
        weights=np.ones((2001,len(y)),np.int16)
        for i in range(1,len(weights)):
            weights[i]=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[g]
        B=torch.tensor(weights,device='cuda')
        for seed in seeds:
            p=np.load(D/f'{src}_{seed}.npz')
            for m in p.files:
                if m not in models+['M','Mplus','N0','N0plus']:continue
                scores=p[m]
                r=np.array([stats(t,s) for t,s in zip(y.T,scores.T)])
                results[src,seed,m]=np.vstack([r,r.mean(0)])
                if m in ['B8','B9']:
                    for t,row in zip(tasks,results[src,seed,m]):
                        np.testing.assert_allclose(row[:3],hist[src,seed,m,t],atol=1e-12,rtol=0)
                if m in models:
                    b=np.array([boot(t,s,B) for t,s in zip(y.T,scores.T)])
                    draws[src,seed,m]=np.vstack([b,b.mean(0)])
            print('evaluated',src,seed,flush=True)
        del B
    for table in [results,draws]:
        for (s,k,m),v in list(table.items()):
            if s=='PTB':table['mean',k,m]=(v+table['NB',k,m])/2
    for (s,k,m),v in results.items():
        for task,r in zip(tasks,v):raw.append([s,k,m,task,*r])
    for src in ['PTB','NB','mean']:
        for m in models+['M','Mplus','N0','N0plus']:
            z=np.array([results[src,k,m] for k in seeds])
            for j,t in enumerate(tasks):
                summary.append([src,m,t,*z[:,j].mean(0),z[:,j,0].std(ddof=1)])
        for m,ref in comparisons:
            diff=np.array([results[src,k,m]-results[src,k,ref] for k in seeds])
            ds=np.mean([draws[src,k,m]-draws[src,k,ref] for k in seeds],0)
            np.testing.assert_allclose(ds[:,0],diff.mean(0)[:,0],atol=1e-12)
            for j,t in enumerate(tasks):
                contrasts.append([src,m,ref,t,*diff[:,j].mean(0),*np.quantile(ds[j,1:],[.025,.975]),
                                  sum(diff[:,j,0]>0),diff[:,j,0].min(),diff[:,j,0].max()])
    fields=' AUROC AP Brier sens50 spec50'
    write('runs.csv','source seed model task'+fields,raw)
    write('summary.csv','source model task'+fields+' sd_AUROC',summary)
    write('paired.csv','source model ref task dAUROC dAP dBrier dSens50 dSpec50 low high wins min max',contrasts)

if __name__=='__main__':main()
