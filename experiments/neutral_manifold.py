"""Neutral forgiveness directions and hidden exploitation in repeated PD.

The opponent policy fixes a fully observed discounted MDP. We compare isolated
defection with a coordinated (multi-history) best response, without assuming that
local policy stability implies global Nash equilibrium. All values are exact.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl-neutral-pd')
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from . import repeated_pd as game
except ImportError:
    import repeated_pd as game

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
OUT = Path(__file__).parent / 'results' / '14_geometry_mechanisms' / 'neutral'


def family(a, b):
    """Shared relative policy: cooperate except after being suckered; forgive DD.

    a is P(C|was suckered), b is P(C|DD). Both cooperate following their own
    successful defection. a=0 produces the exact tractable forgiveness family.
    State order is initial, CC, CD, DC, DD in globally shared player order.
    """
    a, b = torch.broadcast_tensors(torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64))
    one = torch.ones_like(a)
    p = torch.stack([one, one, a, one, b], -1)
    q = torch.stack([one, one, one, a, b], -1)
    return p, q


def normal_gradient(p, q, discount):
    pp = p.clone().requires_grad_(True)
    qq = q.clone().requires_grad_(True)
    j = game.returns(pp, qq, discount)
    gp, = torch.autograd.grad(j[..., 0].sum(), pp, retain_graph=True)
    gq, = torch.autograd.grad(j[..., 1].sum(), qq)
    return gp.detach(), gq.detach()


def exact_formula(discount, forgiveness):
    d, b = np.broadcast_arrays(discount, forgiveness)
    # Three optimal behaviors: cooperate; alternate D/C; persistently defect.
    alt = 5 / (1 + d)
    persistent = 5 - 4 * d / (1 + d * b)
    return np.maximum.reduce([np.zeros_like(d) + 3, alt, persistent])


def general_br_formula(discount, a, b):
    """Exact four behavioral branches of the reduced three-state MDP."""
    d,a,b=np.broadcast_arrays(discount,a,b)
    s=1-a
    alt=(5+3*d*a)/(1+d)
    persistent=5-4*d*s/(1-d*a+d*b)
    reset_cycle=(5+d*s+3*d*d*b*s)/(1+d*s+d*d*s)
    return np.maximum.reduce([np.zeros_like(d)+3,alt,persistent,reset_cycle])


def embed(probabilities):
    """Exact finite-MLP realization of an interior five-state policy."""
    target = torch.as_tensor(probabilities)
    theta = torch.zeros(*target.shape[:-1], game.D)
    theta[..., :30].reshape(*target.shape[:-1], 6, 5)[..., :5, :] = torch.eye(5)
    theta[..., 36:41] = torch.logit(target) / np.tanh(1.)
    assert torch.allclose(game.policy(theta), target, atol=1e-14)
    return theta


def run(out_dir=None):
    out = Path(out_dir) if out_dir is not None else OUT
    for sub in ('data', 'figures'):
        (out/sub).mkdir(parents=True, exist_ok=True)
    d = .9

    # Exhaust all deterministic policies that cooperate on the equilibrium path.
    policies = torch.tensor([[1., 1., *x] for x in itertools.product([0., 1.], repeat=3)])
    p = policies[:, None, :].expand(8, 8, 5).reshape(64, 5)
    q = policies[None, :, :].expand(8, 8, 5).reshape(64, 5)
    gp, gq = normal_gradient(p, q, d)
    j = game.returns(p, q, d)
    r = game.best_response(p, q, d) - j
    enumeration = pd.DataFrame([dict(
        p=json.dumps(p[k].tolist()), q=json.dumps(q[k].tolist()),
        R1=float(r[k,0]), R2=float(r[k,1]), entrycost1=float(gp[k,0]),
        entrycost2=float(gq[k,0]), cc_cost1=float(gp[k,1]), cc_cost2=float(gq[k,1]),
        locally_stable=bool(torch.cat([gp[k,:2],gq[k,:2]]).min()>1e-10),
        exploitable=bool(r[k].max()>1e-10)) for k in range(64)])
    enumeration.to_csv(out/'data'/'deterministic_cooperative_profiles.csv', index=False)

    # Exact three-branch formula is checked against all 32 stationary BR policies.
    b_grid, d_grid = np.meshgrid(np.linspace(0,1,101), np.linspace(.05,.99,95))
    bb, dd = b_grid.reshape(-1), d_grid.reshape(-1)
    checked = []
    max_error = 0.
    for start in range(0, len(bb), 400):
        b = torch.tensor(bb[start:start+400]); ds = torch.tensor(dd[start:start+400])
        p, q = family(torch.zeros_like(b),b)
        br = game.best_response(p,q,ds)[:,0].numpy()
        formula = exact_formula(ds.numpy(),b.numpy())
        max_error = max(max_error,float(np.max(abs(br-formula))))
        checked.extend(dict(discount=float(x),forgiveness=float(y),best_response=float(z),formula=float(f))
                       for x,y,z,f in zip(ds,b,br,formula))
    assert max_error < 2e-12
    pd.DataFrame(checked).to_csv(out/'data'/'exact_formula_check.csv',index=False)

    # A densely sampled phase diagram at fixed high discount.
    aa, bb = np.meshgrid(np.linspace(0,1,81), np.linspace(0,1,81))
    rows = []
    for start in range(0,aa.size,400):
        a = torch.tensor(aa.reshape(-1)[start:start+400])
        b = torch.tensor(bb.reshape(-1)[start:start+400])
        p,q=family(a,b)
        gp,gq=normal_gradient(p,q,d)
        br=game.best_response(p,q,d)
        rows.extend(dict(a=float(a[k]),b=float(b[k]),entrycost=float(gp[k,0]),
                         regret=float(br[k,0]-3),stable=bool(gp[k,0]>1e-10),
                         exploitable=bool(br[k,0]>3+1e-10)) for k in range(len(a)))
    phase=pd.DataFrame(rows)
    phase['entrycost_formula']=(1-d)*(3*d*(1-phase.a)-2)/(1-d*d*(1-phase.a)**2)
    phase['regret_formula']=general_br_formula(d,phase.a,phase.b)-3
    phase['nash_formula']=(phase.a<=1-2/(3*d)+1e-12)&(phase.a+phase.b<=2-1/d+1e-12)
    assert np.max(abs(phase.entrycost-phase.entrycost_formula))<1e-12
    assert np.max(abs(phase.regret-phase.regret_formula))<1e-12
    assert (phase.nash_formula==~phase.exploitable).all()
    phase.to_csv(out/'data'/'forgiveness_phase.csv',index=False)
    general_checks=[]
    for audit_discount in [.3,.6,.9,.98]:
        error=0.
        for start in range(0,aa.size,400):
            a=torch.tensor(aa.reshape(-1)[start:start+400]);b=torch.tensor(bb.reshape(-1)[start:start+400])
            p,q=family(a,b)
            br=game.best_response(p,q,audit_discount)[:,0].numpy()
            pred=general_br_formula(audit_discount,a.numpy(),b.numpy())
            error=max(error,float(np.max(abs(br-pred))))
        assert error<1e-12
        general_checks.append(dict(discount=audit_discount,profiles=aa.size,max_error=error))
    pd.DataFrame(general_checks).to_csv(out/'data'/'general_formula_check.csv',index=False)

    # Direct interpolation falls through a value valley. A neutral detour does not.
    p,q=family(torch.tensor(0.),torch.tensor(1.))
    all_d=torch.zeros(5)
    repaired=p.clone();repaired[2:]=0
    t=torch.linspace(0,1,501)
    direct=(1-t[:,None])*p+t[:,None]*all_d
    neutral=(1-t[:,None])*p+t[:,None]*repaired
    exit_path=(1-t[:,None])*repaired+t[:,None]*all_d
    vals = [game.returns(x,q.expand_as(x),d)[:,0].numpy() for x in (direct,neutral,exit_path)]
    path=pd.concat([pd.DataFrame(dict(path=name,t=t.numpy(),return1=v)) for name,v in zip(
        ['direct_to_allD','neutral_offpath_rewrite','defect_after_rewrite'],vals)],ignore_index=True)
    path.to_csv(out/'data'/'flat_detour.csv',index=False)
    assert np.max(abs(vals[1]-3))<1e-12
    assert np.min(vals[2])>3-1e-12 and np.min(np.diff(vals[2]))>-1e-12

    # Exact onpath derivatives remain unchanged as forgiveness crosses the BR kink.
    b = torch.linspace(0,1,201);p,q=family(torch.zeros_like(b),b)
    gp,gq=normal_gradient(p,q,d);br=game.best_response(p,q,d)
    line=pd.DataFrame(dict(b=b.numpy(),return1=game.returns(p,q,d)[:,0].numpy(),
                          regret1=(br[:,0]-3).numpy(),entrycost=gp[:,0].numpy(),cc_cost=gp[:,1].numpy(),
                          alternating_value=np.full(len(b),5/(1+d)),
                          allD_value=(5-4*d/(1+d*b)).numpy()))
    line.to_csv(out/'data'/'neutral_forgiveness_line.csv',index=False)
    assert np.ptp(line.entrycost)<1e-12 and np.ptp(line.cc_cost)<1e-11
    threshold=2-1/d; finite_h=1e-6
    right_slope=2*(exact_formula(d,threshold+finite_h)-exact_formula(d,threshold))/finite_h
    left_slope=2*(exact_formula(d,threshold)-exact_formula(d,threshold-finite_h))/finite_h
    assert abs(right_slope-2)<2e-6 and abs(left_slope)<1e-8

    # A uniform local box in three neutral offpath coordinates. Positive normal
    # coefficients imply f-f* ~= c0*u0 + cCC*uCC. Its integrated volume is
    # (epsilon^2/2) * integral 1/(c0*cCC) d(offpath). This is a boundary-chart
    # exponent, not a finite-logit neural LLC. Monte Carlo computes the prefactor.
    gen=torch.Generator().manual_seed(401)
    localrows=[]
    for bval in [.5,1.]:
        p0,q0=family(torch.tensor(0.),torch.tensor(bval))
        pp=p0.expand(20000,-1).clone()
        pp[:,2]=.02*torch.rand(20000,generator=gen)
        pp[:,3]=1-.02*torch.rand(20000,generator=gen)
        pp[:,4]=bval-.02*torch.rand(20000,generator=gen)
        qq=q0.expand_as(pp)
        g,_=normal_gradient(pp,qq,d)
        assert float(g[:,:2].min())>0
        prefactor=float((1/(2*g[:,0]*g[:,1])).mean()) * .02**3
        for epsilon in [1e-3,3e-4,1e-4,3e-5,1e-5]:
            localrows.append(dict(b=bval,epsilon=epsilon,leading_volume=prefactor*epsilon**2,
                                  prefactor=prefactor,min_normal_cost=float(g[:,:2].min()),
                                  reference_regret=float(game.best_response(p0,q0,d)[0]-3),
                                  local_boundary_exponent=2.))
    local=pd.DataFrame(localrows)
    local.to_csv(out/'data'/'boundary_volume_exponent.csv',index=False)

    # Finite, fully trainable MLP realizations approach the exact neutral picture.
    neuralrows=[]
    for bval in [.5,.95]:
        for eps in [1e-2,1e-4,1e-6,1e-8]:
            p,q=family(torch.tensor(0.),torch.tensor(bval))
            targets=torch.stack([p.clamp(eps,1-eps),q.clamp(eps,1-eps)])
            theta=embed(targets)
            j,br,r,occ=game.metrics(theta,d)
            field=game.field(theta.clone().requires_grad_(True),d).detach()
            neuralrows.append(dict(b=bval,tremble=eps,return1=float(j[0]),regret1=float(r[0]),
                                   cc_occupancy=float(occ[0]),field_norm=float(field.norm()),
                                   parameter_norm=float(theta.norm())))
    neural=pd.DataFrame(neuralrows)
    neural.to_csv(out/'data'/'finite_mlp_realizations.csv',index=False)

    # Plot the geometric connection to behavior without interpolating sparse runs.
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    axes[0].plot(line.b,line.regret1,label='Exact unilateral regret')
    axes[0].plot(line.b,line.entrycost,'--',label='Cost of isolated defection')
    axes[0].axvline(2-1/d,color='k',ls=':',label='Persistent-defection threshold')
    axes[0].set(xlabel='Forgiveness after DD',ylabel='Raw payoff units',title='Hidden exploitability along a neutral direction')
    axes[0].legend(fontsize=7)
    for name,g in path.groupby('path'):axes[1].plot(g.t,g.return1,label=name)
    axes[1].axhline(3,color='grey',lw=.7)
    axes[1].set(xlabel='Path coordinate',ylabel='Own return against frozen opponent',title='An apparent barrier has a flat detour')
    axes[1].legend(fontsize=7)
    label=(phase.stable.astype(int)+2*phase.exploitable.astype(int)).to_numpy().reshape(81,81)
    im=axes[2].imshow(label,origin='lower',extent=[0,1,0,1],aspect='auto',vmin=0,vmax=3,cmap='viridis')
    axes[2].set(xlabel='Forgiveness after being suckered',ylabel='Forgiveness after DD',title='Local stability and global exploitability')
    axes[2].axvline(1-2/(3*d),color='white',ls='--',lw=1)
    line_a=np.linspace(0,1,201);line_b=2-1/d-line_a
    valid=(line_b>=0)&(line_b<=1)
    axes[2].plot(line_a[valid],line_b[valid],color='white',ls=':',lw=1)
    cb=fig.colorbar(im,ax=axes[2],ticks=[0,1,2,3]);cb.ax.set_yticklabels(['neutral/unstable, Nash','entry-deterring, Nash','neutral/unstable, exploitable','entry-deterring, exploitable'],fontsize=6)
    fig.savefig(out/'figures'/'neutral_manifold.png',dpi=180);plt.close(fig)

    summary=dict(discount=d,deterministic_profiles=64,locally_stable=int(enumeration.locally_stable.sum()),
                 locally_stable_exploitable=int((enumeration.locally_stable&enumeration.exploitable).sum()),
                 formula_profiles=len(checked),formula_error=max_error,forgiveness_threshold=2-1/d,
                 nashconv_right_slope_fd=float(right_slope),nashconv_left_slope_fd=float(left_slope),
                 slope_fd_step=finite_h,nashconv_right_slope_exact=2.,
                 isolated_defection_value=5/(1+d),allD_value_at_b1=5-4*d/(1+d),
                 direct_path_min=float(np.min(vals[0])),direct_path_min_t=float(t[int(np.argmin(vals[0]))]),
                 flat_detour_min=float(min(np.min(vals[1]),np.min(vals[2]))),
                 phase_profiles=len(phase),stable_exploitable_phase_count=int((phase.stable&phase.exploitable).sum()),
                 general_formula_profiles=int(sum(x['profiles'] for x in general_checks)),
                 general_formula_max_error=max(x['max_error'] for x in general_checks),
                 numpy=np.__version__,torch=torch.__version__,threads=torch.get_num_threads(),
                 affinity=sorted(os.sched_getaffinity(0)))
    (out/'data'/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    print(neural.to_string(index=False,float_format=lambda x:f'{x:.8g}'))
    return summary


if __name__=='__main__':
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,[2 if 2 in allowed else allowed[0]])
    run()
