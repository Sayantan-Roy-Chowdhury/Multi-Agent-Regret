"""Causal test of cross-state tangent geometry in repeated PD learning.

All variants start with identical MLP parameters and keep all parameters trainable.
Metric coupling rho=1 is ordinary parameter gradient ascent. rho=0 replaces the
instantaneous logit tangent kernel K=JJ^T by diag(K), preserving its diagonal.
This is implemented as parameter update J^T K^{-1} K_rho grad_z J_i.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/mpl-kernel-mechanism')
import json,time,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass
from repeated_pd import init,returns,metrics,policy,field,outcome,D

OUT=Path(__file__).parent/'results'/'14_geometry_mechanisms'/'kernel'


def logits_and_jac(theta):
    """Analytic logit Jacobian (...,5,43), including every trainable parameter."""
    w=theta[...,:30].reshape(*theta.shape[:-1],6,5)
    h=torch.tanh(w.transpose(-1,-2)+theta[...,30:36,None].transpose(-1,-2))
    d=(1-h.square())*theta[...,None,36:42]
    logits=(h*theta[...,None,36:42]).sum(-1)+theta[...,-1,None]
    jw=(d[..., :, :, None]*torch.eye(5)[..., :,None,:]).reshape(*theta.shape[:-1],5,30)
    jac=torch.cat([jw,d,h,torch.ones_like(logits[...,None])],-1)
    return logits,jac


def logit_field(z,discount):
    leaf=z.detach().requires_grad_(True)
    p=leaf.sigmoid()
    js=returns(p[...,0,:],p[...,1,:],discount)
    g1,=torch.autograd.grad(js[...,0].sum(),leaf,retain_graph=True)
    g2,=torch.autograd.grad(js[...,1].sum(),leaf)
    return torch.stack([g1[...,0,:],g2[...,1,:]],-2).detach()


def direction(theta,discount,rho):
    z,jac=logits_and_jac(theta)
    g=logit_field(z,discount)
    k=jac@jac.transpose(-1,-2)
    diagonal=torch.diag_embed(torch.diagonal(k,dim1=-2,dim2=-1))
    rho=torch.as_tensor(rho)
    while rho.ndim<k.ndim:rho=rho.unsqueeze(-1)
    keff=rho*k+(1-rho)*diagonal
    target=(keff@g[...,None]).squeeze(-1)
    dual=torch.linalg.solve(k,target[...,None]).squeeze(-1)
    theta_update=(jac.transpose(-1,-2)@dual[...,None]).squeeze(-1)
    return theta_update,z,g,k,target


def validate():
    w=init(2,'reciprocal')
    z,jac=logits_and_jac(w)
    assert torch.allclose(z.sigmoid(),policy(w),atol=1e-14)
    autodiff=torch.autograd.functional.jacobian(lambda x:torch.logit(policy(x)),w[0])
    jacerr=float((autodiff-jac[0]).abs().max())
    original=field(w.detach().requires_grad_(True),.9).detach()
    new=direction(w,.9,1.)[0]
    ferr=float((original-new).abs().max())
    d0,_,g,k,target=direction(w,.9,0.)
    predicted=(jac@d0[...,None]).squeeze(-1)
    diagerr=float((predicted-torch.diagonal(k,dim1=-2,dim2=-1)*g).abs().max())
    prob=torch.rand(40,2,5,generator=torch.Generator().manual_seed(51))
    ds=torch.linspace(.1,.99,40)
    x=torch.stack([prob[:,0,2],prob[:,1,3]],-1);y=prob[:,:,4];a=prob[:,:,0]
    formula=1+4*((1-ds[:,None])*a+ds[:,None]*y)/(1-ds[:,None]*(x-y))
    actual=torch.stack([returns(prob[:,0],torch.zeros(40,5),ds)[:,1],returns(torch.zeros(40,5),prob[:,1],ds)[:,0]],-1)
    threaterr=float((formula-actual).abs().max())
    assert max(jacerr,ferr,diagerr,threaterr)<1e-10
    return dict(jacobian_error=jacerr,ordinary_field_error=ferr,diagonal_kernel_error=diagerr,allD_formula_error=threaterr)


def shock_response(out_dir=OUT):
    """Exact first-CC recovery after forcing CD or DC, then freezing both policies.

    Discounted recovery is E[delta**tau_CC] averaged over CD/DC starting states.
    Mean rounds counts transitions after the forced outcome. No retraining.
    """
    base=Path(out_dir);spec=json.loads((base/'config.json').read_text())
    meta=json.loads((base/'metadata.json').read_text())
    w=torch.tensor(np.load(base/'checkpoints.npz')[str(spec['steps'])]);prob=policy(w)
    trans=outcome(prob[:,0,1:],prob[:,1,1:]);delta=torch.tensor([m['discount'] for m in meta])
    q=trans[:,1:,1:]
    h=torch.linalg.solve(torch.eye(3)-delta[:,None,None]*q,delta[:,None]*trans[:,1:,0])
    mean_time=torch.linalg.solve(torch.eye(3)-q,torch.ones(len(meta),3))
    transient_radius=torch.linalg.eigvals(q).abs().max(-1).values.real
    escape_gap=1-transient_radius
    occs=(1-delta[:,None,None])*torch.linalg.inv(torch.eye(4)-delta[:,None,None]*trans)
    _,_,r,occ=metrics(w,delta)
    assert h.min()>=-1e-10 and h.max()<=1+1e-10 and mean_time.min()>=0
    rows=[]
    for k,m in enumerate(meta):
        rows.append(dict(**m,cc=float(occ[k,0]),nashconv=float(r[k].sum()),discounted_recovery=float(h[k,:2].mean()),
                         mean_rounds_to_recover=float(mean_time[k,:2].mean()),shock_CC_occupancy=float(occs[k,1:3,0].mean()),
                         transient_spectral_radius=float(transient_radius[k]),escape_spectral_gap=float(escape_gap[k]),
                         gap_times_mean_recovery=float(escape_gap[k]*mean_time[k,:2].mean())))
    df=pd.DataFrame(rows);df.to_csv(base/'shock_response.csv',index=False)
    return df


def transfer_summary(out_dir=OUT):
    base=Path(out_dir);meta=json.loads((base/'metadata.json').read_text())
    saved=np.load(base/'integrated_transfer.npz')
    start=policy(torch.tensor(saved['initial'])).numpy();end=policy(torch.tensor(saved['final'])).numpy()
    c=saved['threat_contribution'];rows=[]
    for n,m in enumerate(meta):
        for player,s in [(0,2),(1,3)]:
            actual=end[n,player,s]+end[n,player,4]-start[n,player,s]-start[n,player,4]
            rows.append(dict(**m,player=player+1,actual_score_change=actual,predicted_score_change=c[n,player].sum(),
                             from_initial_CC=c[n,player,:2].sum(),from_other_histories=c[n,player,2:].sum(),
                             discretization_residual=actual-c[n,player].sum()))
    df=pd.DataFrame(rows);df.to_csv(base/'transfer_summary.csv',index=False);return df


def analyze(out_dir=OUT):
    """Refresh exact behavioral responses and local two-coordinate geometry."""
    base=Path(out_dir);meta=json.loads((base/'metadata.json').read_text())
    config=json.loads((base/'config.json').read_text());saved=np.load(base/'checkpoints.npz')
    data=pd.read_csv(base/'training.csv');rows=[]
    for step in saved.files:
        w=torch.tensor(saved[step]);z,jac=logits_and_jac(w);prob=z.sigmoid();k=jac@jac.transpose(-1,-2)
        indices=data.index[data.step==int(step)]
        assert len(indices)==len(meta)
        for n,m in enumerate(meta):
            idx=indices[n]
            for player,state in [(0,2),(1,3)]:
                matrix=m['rho']*k[n,player]+(1-m['rho'])*torch.diag(k[n,player].diagonal())
                # Correct legacy onpath columns for target initial/CC coordinates;
                # all off-path columns and integrated attribution were already exact.
                g=torch.tensor([data.loc[idx,f'g{player+1}_s{s}'] for s in range(5)])
                for target in range(5):
                    data.loc[idx,f'onpath_transfer{player+1}_s{target}']=float((matrix[target,:2]*g[:2]).sum())
                if int(step) not in [0,config['steps']]:continue
                select=[state,4];local=matrix[select][:,select]
                sens=prob[n,player,select]*(1-prob[n,player,select]);pg=sens[:,None]*local*sens[None,:]
                eigenvalues,eigenvectors=torch.linalg.eigh(local)
                together=torch.tensor([1.,1.]);selective=torch.tensor([-1.,1.])
                rows.append(dict(**m,step=int(step),player=player+1,x=float(prob[n,player,state]),y=float(prob[n,player,4]),
                    logit_correlation=float(local[0,1]/torch.sqrt(local[0,0]*local[1,1])),
                    largest_eigenvalue=float(eigenvalues[1]),smallest_eigenvalue=float(eigenvalues[0]),
                    eigenvector_x=float(eigenvectors[0,1]),eigenvector_y=float(eigenvectors[1,1]),
                    together_mobility=float(together@pg@together/2),selective_mobility=float(selective@pg@selective/2)))
    data.to_csv(base/'training.csv',index=False)
    geometry=pd.DataFrame(rows);geometry.to_csv(base/'punishment_repair_geometry.csv',index=False)
    crossings=pd.read_csv(base/'threat_crossings.csv')
    crossings['crossing_definition']='allD_return_exceeds_cooperative_benchmark_3'
    crossings.to_csv(base/'threat_crossings.csv',index=False)
    shock=shock_response(base);transfer=transfer_summary(base)
    return geometry,shock,transfer


def figures(out_dir=OUT):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base=Path(out_dir);data=pd.read_csv(base/'training.csv')
    temporal=base/'temporal'/'training.csv'
    fine=pd.read_csv(temporal) if temporal.exists() else data
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    palette={-.2:'#2ca02c',0.:'#1f77b4',.5:'#9467bd',1.:'#d62728'}
    for ax,delta,seed in [(axes[0],.9,2),(axes[1],.98,0)]:
        d=(fine if delta==.9 else data)
        for rho,g in d[(d.discount==delta)&(d.seed==seed)].groupby('rho'):
            g=g.sort_values('step')
            ax.plot(g.p1_s2,g.p1_s4,'.-',ms=2,lw=1.2,color=palette[rho],label=f'coupling {rho:g}')
            ax.scatter(g.p1_s2.iloc[-1],g.p1_s4.iloc[-1],s=40,color=palette[rho])
        grid=np.linspace(0,1,100);boundary=2-1/delta-grid
        ax.plot(grid,boundary,'k--',lw=.9,label='All-D = ideal CC')
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Cooperate after being exploited (x)',ylabel='Cooperate after mutual defection (y)',title=f'Discount {delta}, seed {seed}, player 1')
        ax.legend(fontsize=7)
    held=pd.read_csv(base/'heldout'/'shock_response.csv')
    if (base/'negative_heldout'/'shock_response.csv').exists():
        held=pd.concat([held,pd.read_csv(base/'negative_heldout'/'shock_response.csv')],ignore_index=True)
    for (rho,delta),g in held.groupby(['rho','discount']):
        axes[2].scatter(g.mean_rounds_to_recover,g.nashconv,s=25,alpha=.7,color=palette[rho],marker={.6:'s',.9:'o',.98:'^'}[delta],label=f'rho={rho:g}, delta={delta}')
    axes[2].set(xscale='log',yscale='log',xlabel='Expected rounds to repair one forced defection',ylabel='Exact NashConv',title='Held-out behavior after an accident')
    axes[2].legend(fontsize=6)
    fig.savefig(base/'behavioral_geometry.png',dpi=170);plt.close(fig)


def run(steps=30000,eta=.03,seeds=range(6),discounts=(.6,.9,.98),rhos=(0.,.5,1.),out_dir=None,record_every=None):
    out=Path(out_dir) if out_dir is not None else OUT
    out.mkdir(parents=True,exist_ok=True)
    config=dict(steps=steps,eta=eta,seeds=list(seeds),discounts=list(discounts),rhos=list(rhos),
                normalization='raw normalized-discounted stage payoff',validation=validate(),
                cpu_affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads())
    config['record_every']=record_every
    (out/'config.json').write_text(json.dumps(config,indent=2))
    meta=[dict(rho=rho,discount=delta,seed=seed) for rho in rhos for delta in discounts for seed in seeds]
    w=torch.stack([init(m['seed'],'reciprocal') for m in meta]);wstart=w.clone()
    ds=torch.tensor([m['discount'] for m in meta]);rs=torch.tensor([m['rho'] for m in meta])
    rows=[];snapshots={};integral=torch.zeros(len(meta),2,5,5)
    threat_integral=torch.zeros(len(meta),2,5)
    crossed=torch.zeros(len(meta),2,dtype=torch.bool);crossing_rows=[]
    checkpoints=sorted(set([0,100,300,1000,3000,10000,steps])&set(range(steps+1)))
    if record_every is not None:checkpoints=sorted(set(checkpoints)|set(range(0,steps+1,record_every)))
    tic=time.time()
    for step in range(steps+1):
        update,z,g,k,target=direction(w,ds,rs)
        prob=z.sigmoid()
        keff=rs[:,None,None,None]*k+(1-rs[:,None,None,None])*torch.diag_embed(torch.diagonal(k,dim1=-2,dim2=-1))
        signal_grad=torch.zeros_like(prob)
        signal_grad[:,0,2]=prob[:,0,2]*(1-prob[:,0,2]);signal_grad[:,0,4]=prob[:,0,4]*(1-prob[:,0,4])
        signal_grad[:,1,3]=prob[:,1,3]*(1-prob[:,1,3]);signal_grad[:,1,4]=prob[:,1,4]*(1-prob[:,1,4])
        source_transfer=(signal_grad[..., :,None]*keff*g[...,None,:]).sum(-2)
        x=torch.stack([prob[:,0,2],prob[:,1,3]],-1);y=prob[:,:,4];a=prob[:,:,0]
        margin=x+y-(2-1/ds[:,None])
        alld_return=1+4*((1-ds[:,None])*a+ds[:,None]*y)/(1-ds[:,None]*(x-y))
        new_cross=(alld_return>3)&(~crossed)
        if new_cross.any():
            jj,bb,rr,oo=metrics(w,ds)
            for n,player in new_cross.nonzero().tolist():
                crossing_rows.append(dict(**meta[n],opponent_player=player+1,step=step,learning_time=eta*step,
                    allD_return=float(alld_return[n,player]),cc=float(oo[n,0]),nashconv=float(rr[n].sum()),
                    crossing_definition='allD_return_exceeds_cooperative_benchmark_3',
                    deviator_current_return=float(jj[n,1-player]),actual_allD_gain=float(alld_return[n,player]-jj[n,1-player]),
                    geometric_score=float(margin[n,player]),score_rate=float(source_transfer[n,player].sum()),
                    rate_from_initial_CC=float(source_transfer[n,player,:2].sum()),rate_from_other_histories=float(source_transfer[n,player,2:].sum()),
                    integrated_from_initial_CC=float(threat_integral[n,player,:2].sum()),integrated_from_other_histories=float(threat_integral[n,player,2:].sum())))
            crossed|=new_cross
        if step in checkpoints:
            with torch.no_grad():j,b,r,occ=metrics(w,ds)
            snapshots[str(step)]=w.numpy()
            for n,m in enumerate(meta):
                base=dict(**m,step=step,J1=float(j[n,0]),J2=float(j[n,1]),R1=float(r[n,0]),R2=float(r[n,1]),
                          nashconv=float(r[n].sum()),cc=float(occ[n,0]),field_norm=float(update[n].norm()))
                for player in range(2):
                    base[f'threat_margin{player+1}']=float(margin[n,player])
                    base[f'allD_against{player+1}']=float(alld_return[n,player])
                    base[f'threat_rate_onpath{player+1}']=float(source_transfer[n,player,:2].sum())
                    base[f'threat_rate_offpath{player+1}']=float(source_transfer[n,player,2:].sum())
                    for state in range(5):
                        base[f'p{player+1}_s{state}']=float(z[n,player,state].sigmoid())
                        base[f'g{player+1}_s{state}']=float(g[n,player,state])
                        base[f'dz{player+1}_s{state}']=float(target[n,player,state])
                        base[f'onpath_transfer{player+1}_s{state}']=float((keff[n,player,state,:2]*g[n,player,:2]).sum())
                rows.append(base)
            if record_every is None or step % 1000 == 0:
                print('step',step,'seconds',round(time.time()-tic,2),flush=True)
        if step==steps:break
        integral+=eta*keff*g[...,None,:]
        threat_integral+=eta*source_transfer
        w=(w+eta*update).detach()
        assert torch.isfinite(w).all()
    data=pd.DataFrame(rows);data.to_csv(out/'training.csv',index=False)
    np.savez_compressed(out/'checkpoints.npz',**snapshots)
    np.savez_compressed(out/'integrated_transfer.npz',contribution=integral.numpy(),threat_contribution=threat_integral.numpy(),initial=wstart.numpy(),final=w.numpy())
    crossing_table=pd.DataFrame(crossing_rows)
    if crossing_table.empty:
        crossing_table=pd.DataFrame(columns=['rho','discount','seed','opponent_player','step','learning_time',
            'allD_return','cc','nashconv','crossing_definition','geometric_score','score_rate',
            'rate_from_initial_CC','rate_from_other_histories','integrated_from_initial_CC','integrated_from_other_histories'])
    crossing_table.to_csv(out/'threat_crossings.csv',index=False)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    final=data[data.step==steps]
    summary=final.groupby(['rho','discount']).agg(cc_mean=('cc','mean'),cooperative=('cc',lambda x:int((x>.8).sum())),
                mean_regret=('nashconv','mean'),median_regret=('nashconv','median'),max_regret=('nashconv','max'))
    summary.to_csv(out/'summary.csv');print(summary.to_string(),flush=True)
    return data,summary


if __name__=='__main__':
    available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{1 if 1 in available else available[0]})
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=30000);parser.add_argument('--eta',type=float,default=.03)
    a=parser.parse_args();run(a.steps,a.eta)
