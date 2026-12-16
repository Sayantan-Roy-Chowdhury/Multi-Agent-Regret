"""Exact two-action MLP games and localized regret geometry, experiment 12.

All policies have independent trainable 1 -> width tanh -> 1 sigmoid networks.
The single input is 1; all weights and biases train. Regret is a one-profile
deviation gap, normalized by a COMMON payoff range for the two players.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl-pd-geometry')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass  # An existing VS Code/Jupyter session may have initialized this pool.
torch.set_default_dtype(torch.float64)
WIDTH = 8
D = 3 * WIDTH + 1
OUT = Path(__file__).resolve().parent / 'results' / '12_pd_regret_geometry'
GAMES = {
    'prisoners_dilemma': ([[3, 0], [5, 1]], [[3, 5], [0, 1]]),
    'donation_pd': ([[2, -1], [3, 0]], [[2, 3], [-1, 0]]),
    'coordination': ([[1, 0], [0, 1]], [[1, 0], [0, 1]]),
    'matching_pennies': ([[1, -1], [-1, 1]], [[-1, 1], [1, -1]]),
    'asymmetric_pd': ([[3, 0], [5, 1]], [[3, 6], [0, 1]]),
}


def init(seed, width=WIDTH):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(2 * (3 * width + 1), generator=gen) * .35


def policy(theta, width=WIDTH):
    h = torch.tanh(theta[..., :width] + theta[..., width:2 * width])
    z = (h * theta[..., 2 * width:3 * width]).sum(-1) / width ** .5 + theta[..., -1]
    return torch.sigmoid(z)


def matrices(name):
    a, b = (torch.tensor(x, dtype=torch.float64) for x in GAMES[name])
    scale = max(float(a.max()), float(b.max())) - min(float(a.min()), float(b.min()))
    return a, b, scale


def from_probs(p, q, name):
    a, b, scale = matrices(name)
    pp, qq = torch.stack([p, 1-p], -1), torch.stack([q, 1-q], -1)
    j = torch.stack([torch.einsum('...i,ij,...j->...', pp, u, qq) for u in (a, b)], -1)
    br = torch.stack([(qq @ a.T).max(-1).values, (pp @ b).max(-1).values], -1)
    return j, br, (br-j) / scale


def values(theta, name):
    return from_probs(policy(theta[..., :D]), policy(theta[..., D:]), name)


def field(theta, name, create_graph=False):
    j = values(theta, name)[0] / matrices(name)[2]
    g1, = torch.autograd.grad(j[..., 0].sum(), theta, retain_graph=True, create_graph=create_graph)
    g2, = torch.autograd.grad(j[..., 1].sum(), theta, create_graph=create_graph)
    return torch.cat([g1[..., :D], g2[..., D:]], -1)


def with_probs(theta, p, q):
    w = theta.clone()
    for start, target in [(0, p), (D, q)]:
        z = torch.logit(policy(w[start:start+D]))
        w[start+D-1] += float(np.log(target/(1-target))) - z
    return w


def validate():
    errs = []
    for name in GAMES:
        w = init(11).requires_grad_(True)
        r = values(w, name)[2]
        assert float(r.detach().min()) >= -1e-12
        g = field(w, name).detach()
        a, b, scale = matrices(name)
        p, q = policy(w[:D]), policy(w[D:])
        dp, = torch.autograd.grad(p, w, retain_graph=True)
        dq, = torch.autograd.grad(q, w)
        advantage1 = q*(a[0,0]-a[1,0]) + (1-q)*(a[0,1]-a[1,1])
        advantage2 = p*(b[0,0]-b[0,1]) + (1-p)*(b[1,0]-b[1,1])
        errs.append(float((g-(dp*advantage1+dq*advantage2)/scale).detach().abs().max()))
        eps = 1e-5
        for k in [0,D-1,D,2*D-1]:
            v = torch.zeros_like(w); v[k] = eps
            player = int(k >= D)
            fd = (values(w+v,name)[0][player]-values(w-v,name)[0][player])/(2*eps*scale)
            errs.append(float(abs(fd-g[k]).detach()))
    pd_r = from_probs(torch.tensor(.3),torch.tensor(.7),'prisoners_dilemma')[2]
    assert torch.allclose(pd_r, torch.tensor([.3*1.7,.7*1.3])/5)
    assert float(from_probs(torch.tensor(0.),torch.tensor(0.),'prisoners_dilemma')[2].sum()) == 0
    assert max(errs) < 1e-9
    return {'max_gradient_error':max(errs), 'parameters_per_agent':D, 'games':len(GAMES)}


def train_one(name, seeds=range(8), steps=4000, eta=.2, method='simultaneous'):
    w = torch.stack([init(s) for s in seeds])
    rows, checkpoints = [], {}
    for t in range(steps+1):
        if t % 100 == 0:
            j, br, r = [x.detach() for x in values(w,name)]
            f = field(w.detach().requires_grad_(True),name).detach()
            for k, seed in enumerate(seeds):
                rows.append(dict(game=name,method=method,seed=seed,step=t,p=float(policy(w[k,:D])),q=float(policy(w[k,D:])),
                                 J1=float(j[k,0]),J2=float(j[k,1]),R1=float(r[k,0]),R2=float(r[k,1]),
                                 nashconv=float(r[k].sum()),field_norm=float(f[k].norm())))
            if t in [0,1000,4000]: checkpoints[t] = w.clone()
        if t == steps: break
        f = field(w.detach().requires_grad_(True),name).detach()
        if method == 'extragradient':
            f = field((w+eta*f).detach().requires_grad_(True),name).detach()
        w = w + eta*f
    return pd.DataFrame(rows), checkpoints


def training():
    all_rows, states = [], {}
    for name in GAMES:
        df, ck = train_one(name)
        all_rows.append(df); states[name] = ck
        print(name, 'median final NashConv',df[df.step==4000].nashconv.median(),flush=True)
    df, ck = train_one('matching_pennies',method='extragradient')
    all_rows.append(df); states['matching_pennies_extragradient'] = ck
    df = pd.concat(all_rows,ignore_index=True)
    df.to_csv(OUT/'data'/'training.csv',index=False)
    torch.save(states,OUT/'data'/'checkpoints.pt')
    return df, states


def geometry_one(w, name):
    w = w.detach().requires_grad_(True)
    jac = torch.autograd.functional.jacobian(lambda x:field(x,name,True),w,vectorize=True).detach().numpy()
    hs = torch.autograd.functional.hessian(lambda x:values(x,name)[2].sum(),w,vectorize=True).detach().numpy()
    hd = torch.autograd.functional.hessian(lambda x:values(x,name)[2][0]-values(x,name)[2][1],w,vectorize=True).detach().numpy()
    sym, anti = (jac+jac.T)/2,(jac-jac.T)/2
    p = policy(w[:D]); q = policy(w[D:])
    gp, = torch.autograd.grad(p,w,retain_graph=True)
    gq, = torch.autograd.grad(q,w)
    a,b,scale = matrices(name)
    c1,c2 = [float(u[0,0]-u[0,1]-u[1,0]+u[1,1]) for u in (a,b)]
    expected = -(c1+c2)/scale * np.outer(gp[:D].numpy(),gq[D:].numpy())
    e = np.linalg.eigvalsh(hs)
    return dict(c1=c1,c2=c2,c_sum=c1+c2,c_diff=c1-c2,sym_norm=np.linalg.norm(sym),anti_norm=np.linalg.norm(anti),
                rotation_fraction=np.linalg.norm(anti)/(np.linalg.norm(jac)+1e-30),
                cross_sum=np.linalg.norm(hs[:D,D:]),cross_diff=np.linalg.norm(hd[:D,D:]),
                cross_identity_error=np.max(np.abs(hs[:D,D:]-expected)),
                hessian_min=e.min(),hessian_max=e.max(),hessian_positive=int((e>1e-8).sum()),
                hessian_negative=int((e < -1e-8).sum()),hessian_nearzero=int((abs(e)<=1e-8).sum()),
                policy_sensitivity=float(torch.sqrt(gp.square().sum()+gq.square().sum())),
                field_norm=float(np.linalg.norm(field(w,name).detach().numpy())))


def geometry(states):
    rows=[]
    for name in GAMES:
        for step in [0,1000,4000]:
            for seed in range(8):
                rows.append(dict(game=name,step=step,seed=seed,**geometry_one(states[name][step][seed],name)))
    df=pd.DataFrame(rows); df.to_csv(OUT/'data'/'geometry.csv',index=False)
    assert df.cross_identity_error.max()<1e-12
    return df


def langevin(wstar,name,nb=100.,gamma=100.,eps=.001,burn=1000,draws=3000,chains=8,seed=20261215):
    """Notebook-11-style CRN joint/frozen-block ULA; signed finite-resolution proxy.

    Each chain has its own noise, reused across configurations. Standard errors
    are across independent chains, not across autocorrelated time steps.
    """
    configs=[(f,b) for f in ['sum','diff'] for b in ['joint','p1','p2']]+[('R1','p1'),('R2','p2')]
    coefs={'sum':(1.,1.),'diff':(1.,-1.),'R1':(1.,0.),'R2':(0.,1.)}
    coeff=torch.tensor([coefs[f] for f,b in configs]).repeat_interleave(chains,0)
    masks=torch.tensor([[float(b!='p2')]*D+[float(b!='p1')]*D for f,b in configs]).repeat_interleave(chains,0)
    w=wstar.expand(len(configs)*chains,-1).clone()
    f0=(values(wstar,name)[2]*coeff).sum(-1).detach()
    gen=torch.Generator().manual_seed(seed)
    total=torch.zeros(len(w)); first=total.clone(); second=total.clone(); maxgap={'sum':0.,'diff':0.}
    block_sums=[]; running=torch.zeros(len(w))
    for t in range(burn+draws):
        leaf=w.detach().requires_grad_(True)
        f=(values(leaf,name)[2]*coeff).sum(-1)
        grad,=torch.autograd.grad(f.sum(),leaf)
        if t==0: grad0=(grad*masks).norm(dim=1).reshape(-1,chains)[:,0]
        if t>=burn:
            v=f.detach(); total+=v; running+=v
            if t-burn<draws//2: first+=v
            else: second+=v
            if (t-burn+1)%100==0: block_sums.append(running/100);running=torch.zeros(len(w))
            tr=v.reshape(-1,chains); base=f0.reshape(-1,chains)
            for j,func in [(0,'sum'),(3,'diff')]:
                gap=(tr[j]-tr[j+1]-tr[j+2]+base[j]).abs().max()
                maxgap[func]=max(maxgap[func],float(gap))
        noise=torch.randn(chains,2*D,generator=gen).repeat(len(configs),1)
        w=w.detach()-.5*eps*masks*(nb*grad.detach()+gamma*(w.detach()-wstar))+eps**.5*masks*noise
        if not torch.isfinite(w).all(): raise FloatingPointError('ULA diverged')
    lam=(nb*(total/draws-f0)).reshape(-1,chains).numpy()
    halves=(nb*(second/(draws-draws//2)-first/(draws//2))).reshape(-1,chains).numpy()
    rows=[]
    for k,(func,block) in enumerate(configs):
        rows.append(dict(f=func,block=block,proxy=float(lam[k].mean()),se=float(lam[k].std(ddof=1)/chains**.5),
                         f_star=float(f0.reshape(-1,chains)[k,0]),grad_norm=float(grad0[k]),
                         half_shift=float(halves[k].mean()),nb=nb,gamma=gamma,eps=eps,burn=burn,draws=draws,chains=chains))
    interaction=[]
    for j,func in [(0,'sum'),(3,'diff')]:
        v=lam[j]-lam[j+1]-lam[j+2]
        interaction.append(dict(f=func,I=float(v.mean()),I_se=float(v.std(ddof=1)/chains**.5),
                                I_max_abs=float(abs(v).max()),step_gap=maxgap[func]))
    return rows,interaction


def llc_experiments(states):
    rows,inter=[] ,[]
    for name in GAMES:
        for step in [0,4000]:
            a,b=langevin(states[name][step][0],name)
            rows.extend(dict(game=name,step=step,setting='main',**r) for r in a)
            inter.extend(dict(game=name,step=step,setting='main',**r) for r in b)
            print('Langevin',name,step,flush=True)
    for name in ['prisoners_dilemma','donation_pd','matching_pennies']:
        for setting,nb,gamma,eps,burn,draws in [('half_step',100.,100.,.0005,2000,6000),('finer_local',1000.,1000.,.0001,1000,3000)]:
            a,b=langevin(states[name][0][0],name,nb,gamma,eps,burn,draws)
            rows.extend(dict(game=name,step=0,setting=setting,**r) for r in a)
            inter.extend(dict(game=name,step=0,setting=setting,**r) for r in b)
    df=pd.DataFrame(rows); ints=pd.DataFrame(inter)
    df.to_csv(OUT/'data'/'localized_energy.csv',index=False)
    ints.to_csv(OUT/'data'/'interactions.csv',index=False)
    return df,ints


def saturation(states):
    saturated=with_probs(init(0),1-1e-7,1-1e-7)
    flattened=saturated.clone()
    for start in [0,D]: flattened[start+2*WIDTH:start+D]*=.1
    rows=[]
    for label,w0 in [('saturated_cooperation',saturated),('flattened_restart',flattened),('trained_defection',states['prisoners_dilemma'][4000][0])]:
        w=w0.clone()
        for t in range(1501):
            if t in [0,100,500,1500]:
                _,_,r=values(w,'prisoners_dilemma')
                f=field(w.detach().requires_grad_(True),'prisoners_dilemma').detach()
                rows.append(dict(condition=label,step=t,p=float(policy(w[:D])),q=float(policy(w[D:])),nashconv=float(r.sum()),field_norm=float(f.norm())))
            if t<1500: w+=.2*field(w.detach().requires_grad_(True),'prisoners_dilemma').detach()
    df=pd.DataFrame(rows);df.to_csv(OUT/'data'/'saturation.csv',index=False)
    energies=[]
    for label,w in [('saturated_cooperation',saturated),('trained_defection',states['prisoners_dilemma'][4000][0])]:
        a,_=langevin(w,'prisoners_dilemma')
        energies.extend(dict(condition=label,**r) for r in a)
    e=pd.DataFrame(energies);e.to_csv(OUT/'data'/'saturation_energy.csv',index=False)
    return df,e


def quadratic_predictions(states):
    """Exact local quadratic prediction, including ULA discretization covariance.

    This diagnoses drift vs curvature, not asymptotic LLC. Q must be positive
    definite and eps*lambda_max(Q)<4. Nonsmooth branch crossings invalidate it.
    """
    rows=[]
    for name in ['prisoners_dilemma','donation_pd','asymmetric_pd']:
        for step in [0,4000]:
            w=states[name][step][0].detach().requires_grad_(True)
            f=lambda x: values(x,name)[2].sum()
            g=torch.autograd.functional.jacobian(f,w).numpy()
            h=torch.autograd.functional.hessian(f,w,vectorize=True).numpy()
            nb,gamma,eps=100.,100.,.001
            eig,vec=np.linalg.eigh(h); precision=nb*eig+gamma
            assert precision.min()>0 and eps*precision.max()<4
            ge=vec.T@g; mu=-nb*ge/precision
            drift=nb*(ge@mu+.5*np.sum(eig*mu**2))
            curvature=.5*nb*np.sum(eig/precision)
            ula_curvature=.5*nb*np.sum(eig/(precision*(1-eps*precision/4)))
            rows.append(dict(game=name,step=step,quadratic_gibbs=drift+curvature,quadratic_ula=drift+ula_curvature,
                             drift=drift,curvature=curvature,linear_drift=-nb**2*np.sum(g*g)/gamma,
                             min_precision=precision.min(),max_precision=precision.max()))
    df=pd.DataFrame(rows);df.to_csv(OUT/'data'/'quadratic_predictions.csv',index=False)
    return df


def figures(train,geom,energy,interaction,sat):
    fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for (name,method),d in train.groupby(['game','method']):
        med=d.groupby('step').nashconv.median();axs[0].plot(med.index,med,label=name+(' EG' if method=='extragradient' else ''))
    axs[0].set(yscale='log',xlabel='Updates',ylabel='NashConv / payoff range',title='Behavior across eight seeds');axs[0].legend(fontsize=6)
    for name,d in geom[geom.step==0].groupby('game'):
        axs[1].scatter(d.cross_sum,d.anti_norm,label=name,s=25)
    axs[1].set(xlabel='Cross-player curvature of NashConv',ylabel='Antisymmetric learning-field norm',title='Regret interaction versus rotation');axs[1].legend(fontsize=6)
    for name,d in sat.groupby('condition'):
        axs[2].plot(d.step,d.nashconv,'o-',label=name)
    axs[2].set(yscale='log',xlabel='Additional updates',ylabel='NashConv / payoff range',title='Flat cooperation can be highly exploitable');axs[2].legend(fontsize=6)
    fig.savefig(OUT/'figures'/'behavior_geometry.png',dpi=170);plt.close(fig)
    grid=np.linspace(.001,.999,200);p,q=np.meshgrid(grid,grid)
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,name in zip(axs,['prisoners_dilemma','donation_pd','matching_pennies']):
        r=from_probs(torch.tensor(p),torch.tensor(q),name)[2].sum(-1).numpy()
        im=ax.contourf(p,q,r,30,cmap='viridis');fig.colorbar(im,ax=ax)
        ax.set(xlabel='P1 probability of action 0',ylabel='P2 probability of action 0',title=name)
        d=train[(train.game==name)&(train.seed==0)&(train.method=='simultaneous')]
        if name == 'matching_pennies':
            ax.scatter(d.p,d.q,c=d.step,cmap='autumn',s=12,edgecolors='white',linewidths=.25)
            ax.set_title('matching_pennies: recorded checkpoints')
        else:
            ax.plot(d.p,d.q,'w.-',lw=.8,ms=2)
    fig.savefig(OUT/'figures'/'regret_landscapes.png',dpi=170);plt.close(fig)


def setup():
    for sub in ['data','figures']: (OUT/sub).mkdir(parents=True,exist_ok=True)
    spec=dict(width=WIDTH,parameters_per_agent=D,activation='tanh',policy='sigmoid',dtype='float64',
              torch_threads=1,affinity=sorted(os.sched_getaffinity(0)),seeds=list(range(8)),steps=4000,eta=.2,
              games=GAMES,normalization='common payoff range per game',
              llc=dict(nb=100,gamma=100,eps=.001,burn=1000,draws=3000,chains=8,seed=20261215),
              caveat='Finite-temperature localized excess-loss proxies; not asymptotic LLCs at nonminima.')
    (OUT/'data'/'spec.json').write_text(json.dumps(spec,indent=2))
    return spec
