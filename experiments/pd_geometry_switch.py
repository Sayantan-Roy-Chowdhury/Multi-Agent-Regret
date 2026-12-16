"""Does repairing cross-history geometry late undo early strategic damage?"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass
from repeated_pd import init,metrics,policy
from kernel_mechanism import direction
OUT=Path(__file__).parent/'results'/'14_geometry_mechanisms'/'switch'


def run(seeds=range(6),switches=(0,25,50,100,200,500,3000,30000),out_dir=None):
    out=Path(out_dir) if out_dir is not None else OUT
    out.mkdir(parents=True,exist_ok=True)
    meta=[dict(switch=s,seed=k) for s in switches for k in seeds]
    w=torch.stack([init(m['seed'],'reciprocal') for m in meta])
    sw=torch.tensor([m['switch'] for m in meta]);rows=[];tic=time.time()
    for step in range(30001):
        if step%500==0 or step in switches:
            j,b,r,occ=metrics(w,.9);pol=policy(w)
            for i,m in enumerate(meta):
                rows.append(dict(**m,step=step,cc=float(occ[i,0]),nashconv=float(r[i].sum()),J1=float(j[i,0]),J2=float(j[i,1]),
                                 threat1=float(pol[i,0,2]+pol[i,0,4]-(2-1/.9)),
                                 threat2=float(pol[i,1,3]+pol[i,1,4]-(2-1/.9))))
        if step==30000:break
        rho=(step<sw).double()
        update=direction(w,.9,rho)[0]
        w=(w+.03*update).detach()
        if step%5000==0:print('switch',step,round(time.time()-tic,1),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'training.csv',index=False)
    np.savez_compressed(out/'final_weights.npz',theta=w.numpy())
    summary=df[df.step==30000].groupby('switch').agg(cc_mean=('cc','mean'),regret_mean=('nashconv','mean'),regret_max=('nashconv','max'),vulnerable=('nashconv',lambda x:int((x>.01).sum())))
    summary.to_csv(out/'summary.csv')
    (out/'config.json').write_text(json.dumps(dict(discount=.9,eta=.03,steps=30000,seeds=list(seeds),switches=list(switches),
            rho_before=1,rho_after=0,metadata=meta,threads=1,affinity=sorted(os.sched_getaffinity(0))),indent=2))
    print(summary.to_string());return df


if __name__=='__main__':
    available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{0 if 0 in available else available[0]});run()
