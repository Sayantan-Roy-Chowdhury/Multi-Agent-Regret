"""Same initial policies and function class; fixed parameter-coordinate geometry.

P0 is positive definite and can be written LL^T. Ordinary gradient ascent in
u with theta=theta0+Lu is exactly theta <- theta+eta*P0*grad_theta J.
This control separates an adaptive state-metric intervention from a genuine
fixed invertible reparameterization of the same MLP class.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/mpl-fixed-pd')
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass
from repeated_pd import init,field,metrics,policy,D
from kernel_mechanism import logits_and_jac

OUT=Path(__file__).parent/'results'/'14_geometry_mechanisms'/'fixed_metric'


def fixed_metric(w):
    _,jac=logits_and_jac(w)
    k=jac@jac.transpose(-1,-2)
    dual=torch.linalg.solve(k,jac)
    projector=jac.transpose(-1,-2)@dual
    diag=torch.diag_embed(torch.diagonal(k,dim1=-2,dim2=-1))
    p=dual.transpose(-1,-2)@diag@dual+torch.eye(D)-projector
    assert float(torch.linalg.eigvalsh(p).min())>0
    assert torch.allclose(jac@p@jac.transpose(-1,-2),diag,atol=1e-10)
    return p


def run(steps=30000,eta=.03,seeds=range(6),discounts=(.9,.98),out_dir=None):
    out=Path(out_dir) if out_dir is not None else OUT
    out.mkdir(parents=True,exist_ok=True)
    meta=[dict(method=m,discount=d,seed=s) for m in ['ordinary','fixed_full','fixed_parameter_diagonal'] for d in discounts for s in seeds]
    w=torch.stack([init(m['seed'],'reciprocal') for m in meta]);w0=w.clone()
    p=fixed_metric(w)
    for i,m in enumerate(meta):
        if m['method']=='ordinary': p[i]=torch.eye(D).expand(2,D,D)
        if m['method']=='fixed_parameter_diagonal': p[i]=torch.diag_embed(torch.diagonal(p[i],dim1=-2,dim2=-1))
    ds=torch.tensor([m['discount'] for m in meta])
    rows=[];tic=time.time()
    for step in range(steps+1):
        if step%500==0:
            j,b,r,occ=metrics(w,ds)
            pol=policy(w)
            for i,m in enumerate(meta):
                row=dict(**m,step=step,J1=float(j[i,0]),J2=float(j[i,1]),nashconv=float(r[i].sum()),cc=float(occ[i,0]))
                for player in range(2):
                    for state in range(5): row[f'p{player+1}_s{state}']=float(pol[i,player,state])
                rows.append(row)
        if step==steps:break
        grad=field(w.detach().requires_grad_(True),ds).detach()
        w=(w+eta*(p@grad[...,None]).squeeze(-1)).detach()
        if step%5000==0:print('fixed metric',step,round(time.time()-tic,1),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'training.csv',index=False)
    np.savez_compressed(out/'weights.npz',initial=w0.numpy(),final=w.numpy(),metric=p.numpy())
    config=dict(steps=steps,eta=eta,metadata=meta,affinity=sorted(os.sched_getaffinity(0)),threads=1,
                description='Fixed invertible parameter-coordinate control; identical initial MLPs.')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    summary=df[df.step==steps].groupby(['method','discount']).agg(cc_mean=('cc','mean'),mean_regret=('nashconv','mean'),max_regret=('nashconv','max'),cooperative=('cc',lambda x:int((x>.8).sum())))
    summary.to_csv(out/'summary.csv');print(summary.to_string())
    return df


if __name__=='__main__':
    available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{0 if 0 in available else available[0]})
    run()
