"""Exact discounted memory-one Prisoner's Dilemma with trainable tanh MLP policies.

State order: initial, CC, CD, DC, DD; actions C,D; rewards (3,3), (0,5),
(5,0), (1,1). Returns are (1-discount)*discounted reward, in stage-payoff units.
Best responses enumerate all 32 deterministic Markov policies; the opponent's
memory-one policy makes this a finite fully observed discounted MDP, so a
stationary deterministic best response is sufficient even against history-dependent
unilateral deviations. Regret is a one-profile deviation gap, not online regret.
"""
import itertools
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
WIDTH = 6
D = 5 * WIDTH + WIDTH + WIDTH + 1
PAY = torch.tensor([[3., 3.], [0., 5.], [5., 0.], [1., 1.]])
DETERMINISTIC = torch.tensor(list(itertools.product([0., 1.], repeat=5)))
X = torch.eye(5)


def policy(theta):
    w = theta[..., :30].reshape(*theta.shape[:-1], 6, 5)
    b = theta[..., 30:36]
    v = theta[..., 36:42]
    c = theta[..., 42:43]
    return ((torch.tanh(w.transpose(-1,-2) + b[...,None,:]) * v[...,None,:]).sum(-1) + c).sigmoid()


def init(seed, kind='random'):
    g = torch.Generator().manual_seed(seed)
    t = .15 * torch.randn(2, D, generator=g)
    if kind == 'reciprocal':
        # Exact embedding of a soft grim trigger; all 43 parameters remain trainable.
        target = torch.tensor([.95, .95, .05, .05, .05])
        logits = torch.logit(target)
        t.zero_()
        for i in range(2):
            t[i,:30].reshape(6,5)[:5,:] = torch.eye(5)
            t[i,36:41] = logits / np.tanh(1.)
            # small seeded asymmetry, explicitly part of the initialization
            t[i] += .015 * torch.randn(D, generator=g)
    return t


def outcome(p, q):
    return torch.stack((p*q, p*(1-q), (1-p)*q, (1-p)*(1-q)), -1)


def returns(p, q, discount):
    t = outcome(p[...,1:], q[...,1:])
    start = outcome(p[...,0], q[...,0])
    discount = torch.as_tensor(discount)
    mat = torch.eye(4) - discount[...,None,None]*t
    val = torch.linalg.solve(mat, PAY.expand(*t.shape[:-2],4,2))
    return (1-discount)[...,None]*(start[...,None,:]@val).squeeze(-2)


def occupancy(p,q,discount):
    t = outcome(p[...,1:],q[...,1:])
    start = outcome(p[...,0],q[...,0])
    discount = torch.as_tensor(discount)
    return (1-discount)[...,None]*torch.linalg.solve((torch.eye(4)-discount[...,None,None]*t).transpose(-1,-2),start[...,None]).squeeze(-1)


def best_response(p,q,discount):
    batch=p.shape[:-1]
    ds=DETERMINISTIC.expand(*batch,32,5)
    de=torch.as_tensor(discount).expand(batch)[...,None]
    j1=returns(ds,q[...,None,:].expand_as(ds),de)[...,0]
    j2=returns(p[...,None,:].expand_as(ds),ds,de)[...,1]
    return torch.stack((j1.max(-1).values,j2.max(-1).values),-1)


def metrics(theta,discount):
    p,q=policy(theta[...,0,:]),policy(theta[...,1,:])
    j=returns(p,q,discount)
    b=best_response(p,q,discount)
    occ=occupancy(p,q,discount)
    return j,b,b-j,occ


def field(theta,discount,create_graph=False):
    p,q=policy(theta[...,0,:]),policy(theta[...,1,:])
    j=returns(p,q,discount)
    g1,=torch.autograd.grad(j[...,0].sum(),theta,create_graph=create_graph,retain_graph=True)
    g2,=torch.autograd.grad(j[...,1].sum(),theta,create_graph=create_graph)
    return torch.stack((g1[...,0,:],g2[...,1,:]),-2)


def geometry(theta,discount):
    theta=theta.detach().reshape(-1).requires_grad_(True)
    fun=lambda t: field(t.reshape(2,D),discount,True).reshape(-1)
    jac=torch.autograd.functional.jacobian(fun,theta,vectorize=True).detach().numpy()
    f=lambda t: metrics(t.reshape(2,D),discount)[2].sum()/5
    h=torch.autograd.functional.hessian(f,theta,vectorize=True).detach().numpy()
    grad,=torch.autograd.grad(f(theta),theta)
    sy=(jac+jac.T)/2; an=(jac-jac.T)/2
    cross=h[:D,D:]
    vals=np.linalg.eigvalsh(h)
    ev=np.linalg.eigvals(jac)
    return dict(field_norm=float(np.linalg.norm(fun(theta).detach().numpy())),regret_grad_norm=float(grad.norm()),
                jac_sym_norm=float(np.linalg.norm(sy)),jac_anti_norm=float(np.linalg.norm(an)),
                rotation_fraction=float(np.linalg.norm(an)/(np.linalg.norm(jac)+1e-30)),
                regret_hessian_norm=float(np.linalg.norm(h)),regret_cross_norm=float(np.linalg.norm(cross)),
                hessian_min=float(vals.min()),hessian_max=float(vals.max()),
                jac_max_real=float(ev.real.max()),jac_max_imag=float(abs(ev.imag).max()))


def local_energy(theta,discount,seed=721,chains=4,burn=600,draws=1400,nb=100.,gamma=500.,eps=1e-4):
    """Finite-resolution localized energy diagnostic, not an asymptotic LLC claim.
    Exact-regret ULA with common random numbers across sum joint/p1/p2 configurations.
    Returns chain-wise estimates, window drift and initial gradients for diagnostics.
    """
    names=['sum_joint','sum_p1','sum_p2','own_p1','own_p2']
    coeff=torch.tensor([[1,1],[1,1],[1,1],[1,0],[0,1]]).repeat_interleave(chains,0)
    mask=torch.tensor([[1,1],[1,0],[0,1],[1,0],[0,1]]).repeat_interleave(chains,0)[...,None].expand(-1,2,D)
    center=theta.detach().expand(len(names)*chains,2,D)
    t=center.clone()
    gen=torch.Generator().manual_seed(seed)
    with torch.no_grad(): f0=(metrics(center,discount)[2]/5*coeff).sum(-1)
    trace=[]; distance=[]
    for step in range(burn+draws):
        t=t.detach().requires_grad_(True)
        r=metrics(t,discount)[2]/5
        f=(r*coeff).sum(-1)
        grad,=torch.autograd.grad(f.sum(),t)
        if step==0: gn=(grad*mask).reshape(len(names),chains,-1).norm(dim=-1)[:,0].detach().numpy()
        if step>=burn:
            trace.append(f.detach().numpy()); distance.append(((t-center)*mask).detach().reshape(len(names),chains,-1).norm(dim=-1).numpy())
        noise=torch.randn(chains,2,D,generator=gen).repeat(len(names),1,1)
        t=t-eps/2*mask*(nb*grad+gamma*(t-center))+eps**.5*mask*noise
    tr=np.array(trace).reshape(draws,len(names),chains)
    baseline=f0.reshape(len(names),chains).numpy()
    lam=nb*(tr.mean(0)-baseline)
    early=nb*(tr[:draws//2].mean(0)-baseline)
    late=nb*(tr[draws//2:].mean(0)-baseline)
    rows=[]
    for i,n in enumerate(names):
        rows.append(dict(config=n,estimate=float(lam[i].mean()),chain_se=float(lam[i].std(ddof=1)/chains**.5),
                         initial_gradient=float(gn[i]),window_change=float((late[i]-early[i]).mean()),
                         perturbation_rms=float(np.mean(np.array(distance)[:,i])),chain_values=lam[i].tolist()))
    return dict(settings=dict(chains=chains,burn_in=burn,draws=draws,n_beta=nb,gamma=gamma,eps=eps,noise_seed=seed),
                rows=rows,interaction_chain_values=(lam[0]-lam[1]-lam[2]).tolist())
