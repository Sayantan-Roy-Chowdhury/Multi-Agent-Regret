"""Summaries and figures for the deeper geometry/behavior experiments."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/mpl-geometry-mechanisms')
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).parent/'results'/'14_geometry_mechanisms'


def phase_table():
    d=pd.read_csv(OUT/'discount_phase'/'training.csv')
    d=d[d.step==30000].copy()
    d['forgive_exploitation']=(d.p1_s2+d.p2_s3)/2
    d['repair_DD']=(d.p1_s4+d.p2_s4)/2
    s=pd.read_csv(OUT/'discount_phase'/'shock_response.csv')
    d=d.merge(s[['rho','discount','seed','mean_rounds_to_recover']],on=['rho','discount','seed'])
    result=d.groupby(['rho','discount']).agg(cc=('cc','mean'),regret=('nashconv','mean'),
        forgive_exploitation=('forgive_exploitation','mean'),repair_DD=('repair_DD','mean'),
        repair_rounds=('mean_rounds_to_recover','mean')).reset_index()
    result.to_csv(OUT/'phase_summary.csv',index=False)
    return result


def heldout_table():
    s=pd.read_csv(OUT/'kernel'/'heldout'/'shock_response.csv')
    rows=[]
    for (rho,discount),d in s.groupby(['rho','discount']):
        rows.append(dict(metric='ordinary' if rho==1 else 'decoupled',discount=discount,n=len(d),
                         cooperation=d.cc.mean(),mean_regret=d.nashconv.mean(),median_regret=d.nashconv.median(),
                         max_regret=d.nashconv.max(),vulnerable=int((d.nashconv>.01).sum()),repair_rounds=d.mean_rounds_to_recover.mean()))
    neg=OUT/'kernel'/'negative_heldout'/'shock_response.csv'
    if neg.exists():
        for discount,d in pd.read_csv(neg).groupby('discount'):
            rows.append(dict(metric='negative coupling',discount=discount,n=len(d),cooperation=d.cc.mean(),
                mean_regret=d.nashconv.mean(),median_regret=d.nashconv.median(),max_regret=d.nashconv.max(),
                vulnerable=int((d.nashconv>.01).sum()),repair_rounds=d.mean_rounds_to_recover.mean()))
    df=pd.DataFrame(rows).sort_values(['discount','metric']);df.to_csv(OUT/'heldout_summary.csv',index=False)
    return df


def checks():
    from kernel_mechanism import validate
    from fixed_metric_pd import fixed_metric
    from repeated_pd import init,field,returns,policy
    import torch
    validation=validate()
    w=init(0,'reciprocal');p=fixed_metric(w);l=torch.linalg.cholesky(p)
    u=torch.zeros_like(w,requires_grad=True);theta=w+(l@u[...,None]).squeeze(-1)
    js=returns(policy(theta[0]),policy(theta[1]),.9)
    g1,=torch.autograd.grad(js[0],u,retain_graph=True);g2,=torch.autograd.grad(js[1],u)
    ug=torch.stack([g1[0],g2[1]])
    expected=w+.03*(p@field(w.clone().requires_grad_(True),.9)[...,None]).squeeze(-1)
    actual=w+(l@(.03*ug)[...,None]).squeeze(-1)
    validation['fixed_coordinate_update_error']=float((actual-expected).detach().abs().max())
    validation['fixed_metric_min_eigenvalue']=float(torch.linalg.eigvalsh(p).min())
    validation['fixed_metric_max_eigenvalue']=float(torch.linalg.eigvalsh(p).max())
    assert validation['fixed_coordinate_update_error']<1e-12
    # Every intervention starts with identical weights for a matched seed.
    for folder in ['kernel','fixed_metric']:
        f=OUT/folder
        if folder=='kernel':
            m=json.loads((f/'metadata.json').read_text());weights=np.load(f/'checkpoints.npz')['0']
        else:
            m=json.loads((f/'config.json').read_text())['metadata'];weights=np.load(f/'weights.npz')['initial']
        for seed in range(6):
            selection=weights[[i for i,x in enumerate(m) if x['seed']==seed]]
            assert np.array_equal(selection,np.broadcast_to(selection[0],selection.shape))
    validation['matched_initial_weights']='exactly identical'
    (OUT/'validation.json').write_text(json.dumps(validation,indent=2))
    return validation


def make_figures():
    out=OUT/'figures';out.mkdir(parents=True,exist_ok=True)
    phase=phase_table();held=heldout_table()
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    h=pd.read_csv(OUT/'kernel'/'heldout'/'training.csv');h=h[(h.step==30000)&(h.discount==.9)]
    f=pd.read_csv(OUT/'fixed_metric'/'heldout'/'training.csv');f=f[(f.step==30000)&(f.discount==.9)]
    groups=[('Ordinary',h[h.rho==1].nashconv),('Decoupled',h[h.rho==0].nashconv),('Fixed coordinates',f[f.method=='fixed_full'].nashconv)]
    for i,(name,values) in enumerate(groups):
        jitter=np.linspace(-.16,.16,len(values))
        ax[0,0].scatter(i+jitter,values,s=22,alpha=.7)
        ax[0,0].plot([i-.22,i+.22],[values.mean()]*2,'k-',lw=2)
    ax[0,0].set(xticks=range(3),xticklabels=[x[0] for x in groups],yscale='log',ylabel='Exact NashConv (raw stage-payoff units)',title='Same initial MLPs: 20 fresh seeds, discount .9')
    g=phase[phase.rho==0]
    ax[0,1].plot(g.discount,g.repair_DD,'o-',label='Cooperate after mutual defection')
    ax[0,1].plot(g.discount,g.forgive_exploitation,'s-',label='Cooperate after being exploited')
    ax[0,1].set(xlabel='Discount factor',ylabel='Conditional cooperation probability',title='Selective repair emerges; retaliation remains')
    ax[0,1].legend(fontsize=8)
    for rho,label in [(0.,'Decoupled'),(1.,'Ordinary')]:
        g=phase[phase.rho==rho]
        ax[1,0].plot(g.discount,g.repair_rounds,'o-',label=label)
    ax[1,0].set(yscale='log',xlabel='Discount factor',ylabel='Expected rounds to first CC after a forced defection',title='Different behavior hidden behind peaceful play')
    ax[1,0].legend(fontsize=8)
    sw=pd.read_csv(OUT/'switch'/'heldout'/'training.csv');sw=sw[sw.step==30000]
    for i,(step,g) in enumerate(sw.groupby('switch')):
        ax[1,1].scatter(i+np.linspace(-.16,.16,len(g)),g.nashconv,s=20,alpha=.7)
        ax[1,1].plot([i-.22,i+.22],[g.nashconv.mean()]*2,'k-',lw=2)
    ax[1,1].set(xticks=range(4),xticklabels=['0','50','200','3000'],yscale='log',xlabel='Ordinary updates before switching to decoupled',ylabel='Final NashConv, after 30,000 total updates',title='Early geometry leaves persistent off-path effects')
    fig.savefig(out/'causal_geometry_behavior.png',dpi=170);plt.close(fig)
    # A clear display of the verified shock-response contrast, with all seed points.
    folders=[('Ordinary',OUT/'kernel'/'heldout',1.),('Decoupled',OUT/'kernel'/'heldout',0.)]
    neg=OUT/'kernel'/'negative_heldout'
    if (neg/'shock_response.csv').exists():folders.append(('Negative coupling',neg,-.2))
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for axis,delta in zip(axes,[.9,.98]):
        for i,(label,folder,rho) in enumerate(folders):
            s=pd.read_csv(folder/'shock_response.csv');s=s[(s.discount==delta)&(s.rho==rho)]
            axis.scatter(i+np.linspace(-.13,.13,len(s)),s.mean_rounds_to_recover,s=24,alpha=.7)
            axis.plot([i-.2,i+.2],[s.mean_rounds_to_recover.mean()]*2,'k-',lw=2)
        axis.set(xticks=range(len(folders)),xticklabels=[x[0] for x in folders],yscale='log',
                 ylabel='Expected rounds to repair one forced defection',title=f'Discount {delta}: twenty fresh seeds')
    fig.savefig(out/'punishment_duration.png',dpi=170);plt.close(fig)
    return [out/'causal_geometry_behavior.png',out/'punishment_duration.png']


if __name__=='__main__':
    available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{available[0]})
    print(checks());print(heldout_table().to_string(index=False));make_figures()
