"""Builds experiments/18_sharpness_and_step_size.ipynb (cells only; execute with nbconvert afterwards)."""
import nbformat as nbf
from pathlib import Path

OUT = Path('/home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/18_sharpness_and_step_size.ipynb')
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r'''
# 18 · A learner cannot hold an exploit sharper than 2/η

**Question.** In the grid Prisoner's Dilemma, a learner facing an unconditional cooperator defects when its D cell is
on a wall, and stops defecting when D is an interior cell, as soon as there is weight decay (notebooks 16–17). Both
layouts have the same payoffs and the same regret for every canonical behaviour. Without noise, the interior runs
are also *non-monotone* in the decay: with step $\eta = 0.3$ the learner ends on C at decay 0.01 but on D at 0.03.
Two mechanisms could remove defection:

* **(M) Morse.** The regularised landscape $V = -J_1 + \tfrac a2\lVert\theta\rVert^2$ has no minimum left in the defecting
  region. Then gradient *flow* also loses D, and the step size is irrelevant.
* **(S) Stability.** The minimum survives, but it is too sharp for the step. Gradient descent
  $\theta \leftarrow \theta - \eta\nabla V$ linearised at a minimum with Hessian $H$ is $\delta \leftarrow (I - \eta H)\delta$, which is
  stable only if $\eta\,\lambda_{\max}(H) < 2$ (Wu, Ma & E 2018; the "edge of stability" of Cohen et al. 2021). A
  learner with step $\eta$ cannot stay in a basin whose sharpness exceeds $2/\eta$, however good it is.

The two are told apart by the step size. Under (M) the outcome does not depend on $\eta$; under (S) a smaller step
holds D at larger decays, and the decay where it stops is where the sharpness of the D minimum crosses $2/\eta$.

**Link to the Witten Laplacian.** With noise, $\theta \leftarrow \theta - \eta\nabla V + \sqrt{2\eta T}\,\xi$, the continuum
stationary law $e^{-V/T}$ is the ground state of the Witten Laplacian $-T^2\Delta + W$, with $W = \tfrac14\lVert\nabla V\rVert^2 - \tfrac T2\Delta V$,
and it does not depend on $\eta$. To first order in $\eta$ the stationary law of the actual update is
$$\rho_\eta \propto \exp\!\Big[-\frac{V - \eta\,W}{T}\Big],$$
so the step size enters through the Witten potential itself. Integrated over a quadratic basin, the correction
multiplies the basin's weight by $e^{-\eta\,\mathrm{tr}H/4}$: a finite step drains sharp basins, and at $\eta\lambda_{\max} > 2$ the
basin cannot hold the learner at all. §1 checks the formula on a one-dimensional double well.
''')

code(r'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from core import set_style, results_dir, save_figure, GREY
from gridpd import *
from gridpd import MOVES, regularised_sharpness

set_style()
E = settings()
OUT = results_dir('15_grid_pd')                 # runs live with notebook 15's
FIG = results_dir('18_sharpness_and_step_size')
WALL = {'zone_pd': 'wall', 'zone_pd_wall_d1': 'wall', 'zone_pd_d1': 'interior', 'zone_pd_mid_d2': 'interior'}
DIST = {'zone_pd': 2, 'zone_pd_wall_d1': 1, 'zone_pd_d1': 1, 'zone_pd_mid_d2': 2}
NET = {'zone_pd': 'wall, d=2', 'zone_pd_wall_d1': 'wall, d=1', 'zone_pd_d1': 'interior, d=1', 'zone_pd_mid_d2': 'interior, d=2',
       'zone_pd_d1_dbit': 'interior + on-D bit', 'zone_pd_d1_cbit': 'interior + on-C bit', 'zone_pd_d1_fbit': 'interior + far-cell bit'}

def labels_of(d):
    return np.select([d.C1 > .5, d.D1 > .5, d.N1 > .5], ['C', 'D', 'N'], '-')
''')

md(r'''
## 1. The step size enters through the Witten potential (a one-dimensional check)

An asymmetric double well $V(x) = (x^2 - 1)^2(1 + 0.6\tanh x) + 0.05x$ at $T = 0.08$, with curvature 4.4 at the left
minimum and 11.5 at the right one. The exact stationary law of the discretised chain is computed on a grid of 1201
points and compared with the continuum law $e^{-V/T}$, the first-order formula above, and the basin rule
$\Delta\log(p_R/p_L) = -\eta(k_R - k_L)/4$.
''')

code(r'''
x = np.linspace(-2.4, 2.4, 1201)
V1 = lambda x: (x**2 - 1)**2 * (1 + 0.6 * np.tanh(x)) + 0.05 * x
dV1 = lambda x, h=1e-6: (V1(x + h) - V1(x - h)) / (2 * h)
d2V1 = lambda x, h=1e-4: (V1(x + h) - 2 * V1(x) + V1(x - h)) / h**2
T1 = 0.08

def chain_stationary(eta):
    mu, s2 = x - eta * dV1(x), 2 * eta * T1
    logK = -(x[None, :] - mu[:, None])**2 / (2 * s2)
    K = np.exp(logK - logK.max(1, keepdims=True))     # stable when a large step flings a point off the grid
    K /= K.sum(1, keepdims=True)
    A = K.T - np.eye(len(x))
    A[-1] = 1.0
    b = np.zeros(len(x)); b[-1] = 1.0
    return np.linalg.solve(A, b)

right = x > 0
cont = np.exp(-V1(x) / T1); cont /= cont.sum()
lo0 = np.log(cont[right].sum() / cont[~right].sum())
xm = [x[~right][np.argmin(V1(x[~right]))], x[right][np.argmin(V1(x[right]))]]
k = [d2V1(xm[0]), d2V1(xm[1])]
rows = []
for eta in [0.0025, 0.005, 0.01, 0.02, 0.04]:
    p = chain_stationary(eta)
    f = dV1(x)**2 / (4 * T1) - 0.5 * d2V1(x)
    first = cont * (1 + eta * f); first /= first.sum()
    rows.append(dict(eta=eta, exact_shift=np.log(p[right].sum() / p[~right].sum()) - lo0,
                     witten_first_order=np.log(first[right].sum() / first[~right].sum()) - lo0,
                     basin_rule=-eta * (k[1] - k[0]) / 4))
print(f'curvature at the minima: left {k[0]:.2f}, right {k[1]:.2f}; continuum log-odds right/left {lo0:.3f}')
pd.DataFrame(rows).round(4)
''')

md(r'''
**Reading.** The finite step shifts weight away from the sharper basin, and for small $\eta$ by the predicted amount
(at $\eta = 0.0025$: $-0.0044$ exact, $-0.0042$ from the first-order formula, $-0.0044$ from the basin rule). The exact shift grows faster than linearly once $\eta k$
is no longer small ($\eta k_R = 0.46$ at $\eta = 0.04$), as the second-order terms take over on the way to the
instability at $\eta k = 2$.
''')

md(r'''
### The same term moves the curvature, and that is the edge of stability

The weight factor $e^{-\eta\,\mathrm{tr}H/4}$ is the small, smooth part of the correction. The same term also changes
the curvature. At a critical point of $V$, $\nabla\lVert\nabla V\rVert^2 = 2H\nabla V = 0$ and
$\nabla^2\big(\tfrac14\lVert\nabla V\rVert^2\big) = \tfrac12 H^2$. So as $T \to 0$ the critical point is still critical for
$V - \eta W$, with Hessian
$$H - \tfrac\eta2 H^2 = H\big(I - \tfrac\eta2 H\big),$$
whose eigenvalues $\lambda(1 - \eta\lambda/2)$ vanish at $\eta\lambda = 2$. On a quadratic basin this holds exactly, at
every $\eta$. Along an eigen-direction with curvature $\lambda$, the update $x \leftarrow (1 - \eta\lambda)x + \sqrt{2\eta T}\,\xi$
has stationary variance $T/\big(\lambda(1 - \eta\lambda/2)\big)$, which is the Gibbs law of $V - \eta W$. So:

* a minimum of $V$ can hold the learner only if it is also a minimum of the Witten-corrected regret $V - \eta W$;
* the edge of stability $\eta\lambda_{\max} = 2$ is where that minimum turns into a saddle, a Morse transition of
  $V - \eta W$ rather than of $V$.

In the double well, the right basin (curvature 11.5) reaches the edge at $\eta = 2/11.5 = 0.174$, while the left one
(4.4) is still far from it. Here are the exact stationary laws as $\eta$ approaches 0.174. The table gives the spread
of the chain inside the right basin against the Witten-corrected prediction, and the right basin's share of the
mass.
''')

code(r'''
xr = xm[1]
odds0 = cont[right].sum() / cont[~right].sum()
rows = []
for eta in [0.02, 0.05, 0.08, 0.1, 0.12, 0.14]:
    p = chain_stationary(eta)
    inner = right & (np.abs(x - xr) < 0.5)                  # the right well, away from the barrier
    q = p[inner] / p[inner].sum()
    var = float((q * (x[inner] - (q * x[inner]).sum())**2).sum())
    odds1 = odds0 * np.exp(-eta * (k[1] - k[0]) / 4)
    rows.append(dict(eta=eta, eta_k_right=eta * k[1], var_right=var,
                     witten_prediction=T1 / (k[1] * (1 - eta * k[1] / 2)), continuum=T1 / k[1],
                     share_right=p[right].sum(), share_first_order=odds1 / (1 + odds1), share_continuum=cont[right].sum()))
pd.DataFrame(rows).round(4)
''')

md(r'''
**Reading.** Inside the sharp basin the spread follows the Witten-corrected curvature $k(1 - \eta k/2)$, not the
continuum one: within about 10 % up to $\eta k_R \approx 1.6$, where it is 4.5 times the continuum value. The
continuum predicts no change at all. Closer to the edge the well's finite width caps the spread.

The basin's share of the mass collapses much earlier and much further than the first-order weight rule says: 0.4 %
instead of 13 % at $\eta k_R = 1.15$, although $V$ itself has not changed. The flatter left basin absorbs it. At
this temperature the large steps on the sharp well's steep walls fling the chain over the barrier, so the expansion
in $\eta$ only describes the start of the drain. This is the one-dimensional cartoon of the grid game: interior
defection is the sharp basin and cooperation the flat one.
''')

md(r'''
## 2. The step size decides whether a noiseless learner holds interior defection

One learner, pretrained to walk to its D cell and stay (300 updates on a "go to D" payoff), faces the frozen
stay-home player 2. There is no noise; the learner descends $V = -J_1 + \tfrac a2\lVert\theta\rVert^2$ for flow time
$\eta t = 450$ (1500 updates at $\eta = 0.3$, 4500 at 0.1, 15 000 at 0.03). Every $15/\eta$ updates the run records the
shares, $J_1$, $\lVert\theta\rVert$ and the sharpness $S = \lambda_{\max}(\nabla^2 V)$, computed by Lanczos on exact
Hessian-vector products. It also counts the updates on which $V$ *rose*. Gradient flow never raises $V$, so a rise
means the step overshot.
''')

code(r'''
SH = {'C': 'C', 'D': 'D', 'N': 'N', '-': '-'}
ETA_COLORS = {0.03: '#84b9f3', 0.05: '#519ced', 0.1: '#257de0', 0.3: '#0f4a96'}

def stability_runs(folder='stability', seeds=(0,), games=None, decay_lists=False):
    """Runs of `folder`; by default only the sweep runs (not those with their own decay list, `_a...`)."""
    out = []
    for f in sorted((OUT / 'runs' / folder).glob('*/metrics.csv')):
        if (('_a' in f.parent.name.split('_eta')[1]) != decay_lists) and folder == 'stability':
            continue
        if games is not None and f.parent.name.split('_eta')[0] not in games:
            continue
        m = pd.read_csv(f)
        if 'seed' not in m:
            m['seed'] = 0
        if m.seed.iloc[0] not in seeds:
            continue
        m['game'] = f.parent.name.split('_eta')[0]
        m['run'] = f.parent.name
        out.append(m)
    return pd.concat(out, ignore_index=True)

def stability_table(runs):
    rows = []
    for (run, name, seed, eta, a), d in runs.groupby(['run', 'game', 'seed', 'eta', 'decay']):
        d = d.sort_values('step')
        inD = d[d.D1 > .5]
        rows.append(dict(game=name, D_cell=WALL.get(name, 'interior + bit'), seed=seed, eta=eta, decay=a, D_held=bool((d.D1 > .5).all()),
                         D_final=d.D1.iloc[-1], C_final=d.C1.iloc[-1], S_final=d.sharpness.iloc[-1],
                         eta_S_final=eta * d.sharpness.iloc[-1], S_max_in_D=inD.sharpness.max() if len(inD) else np.nan,
                         V_rises=int(d.V_rises.sum()), norm_final=d.norm.iloc[-1],
                         behaviour=''.join(labels_of(d))))
    return pd.DataFrame(rows).sort_values(['D_cell', 'game', 'decay', 'eta'])

stab = stability_runs(games=list(WALL))
st = stability_table(stab)
st.drop(columns='behaviour').round(3)
''')

code(r'''
interior = ['zone_pd_d1', 'zone_pd_mid_d2']
decays = sorted(stab[stab.game.isin(interior)].decay.unique())
fig, axes = plt.subplots(2, len(decays), figsize=(15, 6.4), sharex=True)
for col, a in enumerate(decays):
    for eta in sorted(stab.eta.unique()):
        d = stab[(stab.game == 'zone_pd_d1') & (stab.decay == a) & (stab.eta == eta)].sort_values('step')
        if not len(d):
            continue
        c = ETA_COLORS.get(eta, GREY)
        axes[0, col].plot(eta * d.step, d.sharpness, color=c, lw=1.6, label=f'η = {eta:g}')
        axes[0, col].axhline(2 / eta, color=c, ls='--', lw=1)
        axes[1, col].plot(eta * d.step, d.D1, color=c, lw=1.6)
    axes[0, col].set(yscale='log', title=f'weight decay a = {a:g}')
    axes[1, col].set(xlabel='flow time η · updates', ylim=(-0.03, 1.03))
axes[0, 0].set_ylabel('sharpness λmax(∇²V)\n(dashed: 2/η)')
axes[1, 0].set_ylabel('share of steps on D')
axes[0, 0].legend(fontsize=8)
fig.suptitle('zone_pd_d1 (D interior, distance 1): one learner, no noise, frozen stay-home opponent')
fig.tight_layout()
save_figure(fig, FIG, 'sharpness_trajectories')
plt.show()
''')

md(r'''
**Reading (seed 0).** The defecting minimum does not disappear when $\eta = 0.3$ loses it: with the smaller step
$\eta = 0.1$ the same learner, from the same start, holds D at weight decay 0.003, 0.01 and 0.03 in both interior
layouts. What changes with the decay is the sharpness of that minimum. In `zone_pd_d1` it is 2.6, 7.2 and 15.3 at
$a = 0.003$, 0.01 and 0.03 (`zone_pd_mid_d2`: 2.9, 8.2, 18.6). The weight decay pulls the weights in, and staying on an
interior cell with small weights puts the policy on the steep part of the softmax. The step $\eta = 0.3$ is stable
only below $2/0.3 = 6.7$. It holds D throughout exactly where the minimum is flatter than that, at $a = 0.003$ in
`zone_pd_d1`. In `zone_pd_mid_d2` the pretrained defector itself has sharpness 22.7, so $\eta = 0.3$ throws it out of D
at the first update at every decay. It comes back to D, and stays, only at $a = 0.003$, where the minimum is flat
(2.9). At $a = 0.01$ and 0.03 the $\eta = 0.3$ learner falls into C and stays there, or wanders between D and C (or N)
with $V$ rising on 780–1038 updates. The C basin it falls into is flat: sharpness 0.19–0.21, some 40–80 times flatter
than the D minimum at the same decay. At $a = 0.1$ every step leaves D within the first measurements, although the
sharpness in D is only 1.3. Nothing is unstable there; the minimum itself has gone (mechanism M).
''')

md(r'''
### The wall: flat at every decay

The same runs with D on a wall ($\eta = 0.3$). Both layouts in one table, with the sharpness divided by the decay.
''')

code(r'''
both = st[st.eta.isin([0.1, 0.3]) & ~((st.D_cell == 'interior') & (st.eta == 0.3))].copy()
both = both[both.D_held]
both['S / a'] = both.S_final / both.decay
both.pivot_table(index='decay', columns='game', values='S / a').round(0)
''')

md(r'''
**Reading.** With D on the wall, the defecting minimum has sharpness 0.07, 0.20, 0.48 and 1.1 at $a = 0.003$ … 0.1.
That is far below $2/0.3$, $V$ never rises, and the learner holds D at every decay. In both layouts the sharpness
grows roughly in proportion to the decay, $S \approx \kappa a$. Here $\kappa \approx 11$–23 on the wall and 500–850 in the
interior (`zone_pd_d1`), about 35 times more. So a learner can hold exploitation roughly when

$$\eta\,\kappa\,a < 2 .$$

The step size, the weight decay (with a prior, $a = cT$: the temperature) and a constant of the representation together
decide the behaviour.

A proportional law is what saturation gives. At a regularised optimum $\nabla J = a\theta$, so the probability of the
wrong action is of order $a$, and the curvature of $J$ there is that probability times the squared rate at which the
decisive logit margin moves with the weights. $\kappa$ is that squared rate. The next section shows why it is so much
larger in the interior.
''')

md(r'''
### Why the interior minimum is sharp: two adjacent decisions pull on the same weights

Along the top eigenvector $v$ of $\nabla^2 V$ at the D minimum, how do the two decisive choices change? The two choices
are "move towards D" at home (time 0) and "stay" on D (time 1 and later), with player 2 at its home cell. The table
shows the directional derivatives of their log-probabilities along $v$ (unit length), and for comparison along the
radial direction, which scales all weights up and so makes the policy more confident everywhere.
''')

code(r'''
from scipy.sparse.linalg import LinearOperator, eigsh

def decisive_directions(name, run, decays):
    g = game(name, E)
    z = np.load(OUT / 'runs' / 'stability' / run / 'final.npz')
    index = {tuple(map(int, c)): i for i, c in enumerate(g.cells)}
    home, dcell, home2, Nc = index[tuple(g.start[0])], index[tuple(g.goals[0]['D'][0])], index[tuple(g.start[1])], g.n_cells
    step = np.array(g.goals[0]['D'][0]) - np.array(g.start[0])
    to_D = int(np.argmin([np.abs(MOVES[k] - step).sum() for k in range(5)]))
    stay = [k for k in range(5) if g.next_cell[dcell, k] == dcell]     # actions that keep player 1 on D
    opp = torch.as_tensor(z['opponent'][0])
    rows = []
    for j, a in enumerate(z['decays']):
        if a not in decays:
            continue
        w0 = torch.as_tensor(z['theta'][j])
        w = w0.clone().requires_grad_(True)
        gJ, = torch.autograd.grad(g.returns(g.policy(w[None], 0), g.policy(opp[None], 1))[0, 0], w, create_graph=True)
        def hv(u):
            out, = torch.autograd.grad(gJ, w, grad_outputs=torch.as_tensor(u, dtype=torch.float64), retain_graph=True)
            return a * u - out.detach().numpy()
        S, vec = eigsh(LinearOperator((g.n_params,) * 2, matvec=hv, dtype=np.float64), k=1, which='LA', tol=1e-6)
        def logp(x):
            p = g.policy(x[None], 0)[0]
            return p[:, home * Nc + home2, to_D].log(), p[:, dcell * Nc + home2, stay].sum(-1).log()
        for label, u in [('top eigenvector', torch.as_tensor(vec[:, 0])), ('radial (all weights scaled)', w0 / w0.norm())]:
            (hp, dp), (hm, dm) = logp(w0 + 1e-4 * u), logp(w0 - 1e-4 * u)
            rows.append(dict(game=name, D_cell=WALL[name], decay=a, direction=label,
                             sharpness=S[0] if label == 'top eigenvector' else np.nan,
                             d_logp_go_at_home=float((hp - hm)[0] / 2e-4), d_logp_stay_on_D=float((dp - dm)[1] / 2e-4),
                             p_go_at_home=float(logp(w0)[0][0].exp()), p_stay_on_D=float(logp(w0)[1][1:].exp().mean())))
    return rows

dd = pd.DataFrame(decisive_directions('zone_pd_d1', 'zone_pd_d1_eta0.1', [0.01, 0.03])
                  + decisive_directions('zone_pd_wall_d1', 'zone_pd_wall_d1_eta0.3', [0.01, 0.03]))
dd.round(4)
''')

md(r'''
**Reading.** In the interior, the sharpest direction **trades one decision against the other**: along it, the
log-probability of leaving home rises (+1.05 at $a = 0.01$, +2.54 at 0.03) while that of staying on D falls (−0.18,
−0.48). The two cells are adjacent inputs that need different actions (up, then stay), so they compete for the same
weights. Under weight decay the optimum is a compromise: the learner leaves home with probability only 0.94
($a = 0.01$) and 0.81 ($a = 0.03$). The curvature across this compromise is the sharpness. On the wall, the sharpest
direction is the radial one: the two rows agree to two digits. Along it both decisions become more confident
together and about 30 times more slowly, because "always go up" serves both cells, so there is nothing to trade. Notebook 14 found the same kind of coupling through shared weights across the histories of a
repeated game, where it decided how agents punish.
''')

md(r'''
**Tension.** The same compromise, seen through the two decisions' log-odds margins $m_{\rm home}$ (move towards D at
home, time 0) and $m_D$ (stay on D, mean over times ≥ 1). At the minimum the pulls of the two decisions and the
weight decay balance. The table gives the cosine between the two margin gradients, and each decision's pull
(probability of the wrong action times $\lVert\nabla m\rVert$) relative to the decay force $a\lVert\theta\rVert$. The D-bit
network of notebook 17 is included.
''')

code(r'''
def tension(name, run, decays):
    g = game(name, E)
    z = np.load(OUT / 'runs' / 'stability' / run / 'final.npz')
    index = {tuple(map(int, c)): i for i, c in enumerate(g.cells)}
    home, dcell, home2, Nc = index[tuple(g.start[0])], index[tuple(g.goals[0]['D'][0])], index[tuple(g.start[1])], g.n_cells
    step = np.array(g.goals[0]['D'][0]) - np.array(g.start[0])
    to_D = int(np.argmin([np.abs(MOVES[k] - step).sum() for k in range(5)]))
    stay = [k for k in range(5) if g.next_cell[dcell, k] == dcell]
    rows = []
    for j, a in enumerate(z['decays']):
        if a not in decays:
            continue
        w0 = torch.as_tensor(z['theta'][j])
        w = w0.clone().requires_grad_(True)
        p = g.policy(w[None], 0)[0]
        ph, pD = p[0, home * Nc + home2, to_D], p[1:, dcell * Nc + home2, stay].sum(-1).mean()
        gh, = torch.autograd.grad(torch.log(ph) - torch.log1p(-ph), w, retain_graph=True)
        gD, = torch.autograd.grad(torch.log(pD) - torch.log1p(-pD), w)
        force = a * float(w0.norm())
        rows.append(dict(network=NET[name], decay=a, cos_margin_gradients=float(gh @ gD / (gh.norm() * gD.norm())),
                         grad_m_home=float(gh.norm()), grad_m_D=float(gD.norm()),
                         pull_home_over_decay=float((1 - ph) * gh.norm()) / force,
                         pull_D_over_decay=float((1 - pD) * gD.norm()) / force))
    return rows

pd.DataFrame(tension('zone_pd_d1', 'zone_pd_d1_eta0.03', [0.003, 0.01, 0.03])
             + tension('zone_pd_d1_dbit', 'zone_pd_d1_dbit_eta0.3', [0.003, 0.01, 0.03])
             + tension('zone_pd_wall_d1', 'zone_pd_wall_d1_eta0.3', [0.003, 0.01, 0.03])).round(3)
''')

md(r'''
**Reading.** In the interior the two margin gradients point in almost **opposite** directions (cosine −0.95):
whatever makes the network surer to leave home makes it less sure to stay on D. At the minimum the two pulls
therefore nearly cancel, and the home decision pulls about 20 times harder than the weight decay that balances
what is left over. The minimum is held by a taut rope, and the curvature across a taut rope is large. On the wall
the gradients are **aligned** (cosine +0.9), the decay balances the pulls directly (1.1–1.5 times), and the minimum is
slack and flat. The D-bit network lies in between (cosine −0.6, pull about 10 times the decay), and so does its
sharpness (50–90 $a$ against 500–850 $a$ and 11–23 $a$). The step size can then only follow a rope that is not too
taut: $\eta\,S < 2$.
''')

md(r'''
### One sharp direction, and how large the Witten correction is

The trace of $\nabla^2 V$ at the same minima (Hutchinson's estimator, 60 Rademacher probes), minus the part $Pa$ that
the weight decay alone contributes. The first-order step correction of §1 shifts the log-odds of D against C by
$-\tfrac\eta4(\mathrm{tr}H_D - \mathrm{tr}H_C)$.
''')

code(r'''
def hessian_trace(g, w0, opp, a, probes=60, seed=0):
    w = w0.clone().requires_grad_(True)
    gJ, = torch.autograd.grad(g.returns(g.policy(w[None], 0), g.policy(opp[None], 1))[0, 0], w, create_graph=True)
    gen = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(probes):
        v = (torch.randint(0, 2, w.shape, generator=gen) * 2 - 1).double()
        hv, = torch.autograd.grad(gJ, w, grad_outputs=v, retain_graph=True)
        vals.append(float(a * (v @ v) - v @ hv))
    return np.mean(vals), np.std(vals) / np.sqrt(probes)

rows = []
for name, run, decays_ in [('zone_pd_d1', 'zone_pd_d1_eta0.1', [0.01, 0.03]), ('zone_pd_d1', 'zone_pd_d1_eta0.3', [0.01]),
                           ('zone_pd_wall_d1', 'zone_pd_wall_d1_eta0.3', [0.01, 0.03])]:
    g = game(name, E)
    z = np.load(OUT / 'runs' / 'stability' / run / 'final.npz')
    m = pd.read_csv(OUT / 'runs' / 'stability' / run / 'metrics.csv')
    for j, a in enumerate(z['decays']):
        if a in decays_:
            fin = m[(m.decay == a) & (m.step == m.step.max())].iloc[0]
            tr, se = hessian_trace(g, torch.as_tensor(z['theta'][j]), torch.as_tensor(z['opponent'][0]), float(a))
            rows.append(dict(game=name, D_cell=WALL[name], decay=a, behaviour='D' if fin.D1 > .5 else ('C' if fin.C1 > .5 else 'N'),
                             trace=tr, se=se, trace_minus_Pa=tr - g.n_params * a, sharpness_minus_a=fin.sharpness - a))
traces = pd.DataFrame(rows)
d01 = traces[(traces.game == 'zone_pd_d1') & (traces.decay == 0.01)].set_index('behaviour').trace
print(f'first-order step correction to log(p_D / p_C) at a = 0.01, eta = 0.3: {-0.3 / 4 * (d01["D"] - d01["C"]):+.2f} nats')
traces.round(3)
''')

md(r'''
**Reading.** At every minimum, the curvature of $J$ sits almost entirely in **one direction**: the trace in excess
of $Pa$ (8.0 and 16.8 for interior defection) is close to the top eigenvalue (7.2 and 15.3). So interior defection is a
thin ridge with a single sharp direction, the tug-of-war direction above. The cooperative minimum and the wall's
defecting minimum are flat in every direction (excess trace 0.2–0.5).

The first-order Witten correction is therefore small: at $a = 0.01$ and $\eta = 0.3$ it moves the log-odds of D
against C by about $-0.6$ nats, nothing against the energy advantage of D (about $0.3/T$, roughly 1000 nats at the
temperatures of §4). What removes defection is not this perturbative drain but the instability itself. The
expansion in $\eta$ is in powers of $\eta\lambda$, and it breaks down where the top eigenvalue of the harmonic
approximation at the D minimum reaches $2/\eta$.
''')

md(r'''
### One criterion across layouts and networks

The same noiseless test at $\eta = 0.3$ for the input-bit networks of notebook 17 (`zone_pd_d1` plus one input: on-D,
on-C, or the far-cell null bit). For each network and decay, the sharpness of its defecting minimum $S$ is taken from
the smallest step that holds D ($\eta = 0.03$ for the plain interior networks, otherwise $\eta = 0.3$ itself), and the
prediction is: $\eta = 0.3$ holds D if $0.3\,S < 2$.
''')

code(r'''
bits = ['zone_pd_d1_dbit', 'zone_pd_d1_cbit', 'zone_pd_d1_fbit']
allst = stability_table(stability_runs(games=list(WALL) + bits))
rows = []
for (name, a), d in allst.groupby(['game', 'decay']):
    ref = d[d.D_held].sort_values('eta')
    big = d[d.eta == 0.3].iloc[0]
    S = ref.S_final.iloc[0] if len(ref) else np.nan
    small = d[d.eta < 0.3]
    rows.append(dict(network=NET[name], decay=a, S=S, S_over_a=S / a, predicted='held' if 0.3 * S < 2 else
                     ('lost' if np.isfinite(S) else ('no D minimum found' if len(small) else 'not measured')),
                     observed_at_0_3='held' if big.D_held else 'lost'))
crit_tab = pd.DataFrame(rows)
print('sharpness S of the defecting minimum:')
display(crit_tab.pivot_table(index='network', columns='decay', values='S', sort=False).round(2))
crit_tab['cell'] = crit_tab.predicted.str.replace('no D minimum found', 'no min') + ' / ' + crit_tab.observed_at_0_3
print('predicted / observed at eta = 0.3:')
crit_tab.pivot_table(index='network', columns='decay', values='cell', aggfunc='first', sort=False)
''')

md(r'''
**Reading.** One number orders all seven networks. The sharpness of the defecting minimum, per unit of weight decay,
is $\kappa \approx 11$–23 on the wall, 50–100 in the interior with an on-D or on-C bit, and 500–970 in the interior
without one (or with the far-cell bit, which does not separate home from D). At $\eta = 0.3$ the observed outcome
follows $0.3\,S < 2$ wherever a defecting minimum exists, with one exception, explained by the start. At $a = 0.003$ the
$d = 2$ interior learner loses D at the first update, because its pretrained starting point has sharpness 22.7. It then
returns to the flat minimum (2.9) and holds D for the rest of the run. The bits that rescue defection in notebook 17 do
so by removing the tug-of-war: with an input that tells home from D, "go up" and "stay" no longer have to be carved
out of the coordinates, and the minimum is 8–10 times flatter. For the plain interior networks at $a = 0.1$, no
step holds D, not even $\eta = 0.03$, and the sharpness in D is only 1.3 when it is lost. There the minimum has gone
(mechanism M).
''')

md(r'''
### Where the defecting minimum disappears

Between $a = 0.03$ (D held by every small step) and $a = 0.1$ (D lost by every step), a near-flow run ($\eta = 0.05$,
the same flow time) at $a = 0.04$, 0.05, 0.06 and 0.08 locates mechanism M.
''')

code(r'''
loc = stability_runs(games=['zone_pd_d1'], decay_lists=True)
loc = loc[loc.run.str.contains('eta0.05')]
lt_ = stability_table(loc)
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for a, d in loc.groupby('decay'):
    d = d.sort_values('step')
    ax.plot(d.eta * d.step, d.D1, lw=1.8, label=f'a = {a:g}')
ax.set(xlabel='flow time η · updates', ylabel='share of steps on D', title='zone_pd_d1, η = 0.05, no noise')
ax.legend(fontsize=8)
save_figure(fig, FIG, 'locator')
plt.show()
lt_[['decay', 'D_held', 'D_final', 'S_final', 'S_max_in_D', 'V_rises', 'behaviour']].round(3)
''')

md(r'''
**Reading.** The defecting minimum disappears between $a = 0.04$, where it is held with sharpness 17.1, and 0.05.
Nothing is unstable: $V$ never rises. Just past the point where it vanishes, the learner lingers in defection for
most of the run before drifting off (27 of 31 measurements at $a = 0.05$, 3 at 0.06, 2 at 0.08). This slowing near
the vanished minimum is the usual signature of a saddle-node bifurcation of $V$: a minimum and a saddle meet and
annihilate. In Witten–Morse terms, one exponentially small eigenvalue of the Witten Laplacian leaves the bottom
of the spectrum here.

So the interior has **three regimes** in the decay. Up to $a^*(\eta)$ the defecting minimum is flatter than $2/\eta$ and
held ($a^* \approx 0.009$ for $\eta = 0.3$, where $S(a) = 6.7$). Between $a^*(\eta)$ and $a_M \approx 0.045$ it exists but is
too sharp for the step (mechanism S). Beyond $a_M$ there is no defecting minimum at all (mechanism M). With the prior of
notebook 16 ($a = 50T$), the cooperative phase at $T = 10^{-3}$ ($a = 0.05$) falls just inside the third regime, and
the 55 / 45 split at $T = 3\times10^{-4}$ ($a = 0.015$) inside the second.
''')

md(r'''
## 3. Pre-registered threshold test: steps just below and above 2/S

From the seed-0 runs at $\eta = 0.1$, the D minimum of `zone_pd_d1` has sharpness $S = 7.22$ at $a = 0.01$ and 15.26
at $a = 0.03$. Before running, `parameters.yaml` recorded: from the same pretrained start, D is held at
$0.8\times$ and $0.9\times$ the critical step $2/S$, and lost at $1.1\times$ and $1.25\times$.
''')

code(r'''
thr = stability_runs('threshold')
tt = stability_table(thr)
tt['critical_step'] = 2 / tt.decay.map({0.01: 7.22, 0.03: 15.26})
tt['step / critical'] = tt.eta / tt.critical_step
tt['predicted'] = np.where(tt['step / critical'] < 1, 'held', 'lost')
tt['observed'] = np.where(tt.D_held, 'held', 'lost')
tt[['decay', 'eta', 'critical_step', 'step / critical', 'predicted', 'observed', 'V_rises', 'S_final', 'eta_S_final',
    'D_final', 'behaviour']].round(3)
''')

md(r'''
**Reading. The onset of the instability is exactly where predicted; what it does to behaviour depends on the
decay.** Below $2/S$ the step never overshoots for long ($V$ rises on 3–15 updates in a whole run); just above it
$V$ rises on 157 to 1386 updates, at both decays. The behavioural prediction holds in 6 of 8 runs.
At $a = 0.01$ the oscillation throws the learner into the flat C basin for stretches of updates (D not held at
$1.1\times$ and $1.25\times$, as predicted). At $a = 0.03$ it does not: the learner rides the edge of stability inside D,
with sharpness pinned near $2/\eta$ ($\eta S$ = 1.9 and 2.4 at the end), the "self-stabilisation" of Damian et al. (2022).
There, D is lost only at larger steps (it is at $\eta = 0.3$, $2.3\times$ the critical step). So $2/S$ locates the
onset exactly, but the largest step that still holds D is set by the flattest defecting configuration the
oscillation can reach, which can be well below $S$.
''')

md(r'''
### Pre-registered: fresh seeds

Three more pretrained pairs (seeds 1–3) per interior layout, at $\eta = 0.1$ and $0.3$. Recorded before the runs: for
every seed, layout and decay, $\eta = 0.3$ holds D if and only if the sharpness at the end of the $\eta = 0.1$ run is
below $2/0.3 = 6.67$.
''')

code(r'''
sd = stability_table(stability_runs(seeds=(1, 2, 3), decay_lists=True))
rows = []
for (name, seed, a), d in sd.groupby(['game', 'seed', 'decay']):
    small, big = d[d.eta == 0.1], d[d.eta == 0.3]
    if not len(small) or not len(big):
        continue
    small, big = small.iloc[0], big.iloc[0]
    started_in_D = small.behaviour[0] == 'D'
    rows.append(dict(game=name, seed=seed, decay=a, defector_pretrained=started_in_D, S_at_eta_0_1=small.S_final,
                     held_at_eta_0_1=small.D_held, predicted_at_0_3='held' if small.S_final < 2 / 0.3 else 'lost',
                     observed_at_0_3='held' if big.D_held else 'lost', V_rises_at_0_3=big.V_rises))
seeds_tab = pd.DataFrame(rows)
valid = seeds_tab[seeds_tab.defector_pretrained & seeds_tab.held_at_eta_0_1]
print(f'{(valid.predicted_at_0_3 == valid.observed_at_0_3).sum()} of {len(valid)} predictions correct '
      f'(cases where pretraining produced a defector and eta = 0.1 held it)')
seeds_tab.round(3)
''')

md(r'''
**Reading. 9 of 9 correct** where the test applies. In `zone_pd_d1`, every fresh seed reaches a defecting minimum with
the same sharpness as seed 0 (2.55–2.59, 7.21–7.23, 15.26–15.27 at the three decays). A different initialisation,
pretrained to defect, lands on an equivalent minimum. With $\eta = 0.3$, each seed holds D at $a = 0.003$ and loses it
at 0.01 and 0.03 after 117–1022 rises of $V$. In `zone_pd_mid_d2` the 300-update "go to D" pretraining did not
produce a defector for the fresh seeds (D share 0.49 from the start, at both steps), so they do not test the
criterion. That is a failure of the pretraining, recorded here rather than dropped.
''')

md(r'''
## 4. With noise: the same temperature, the same prior, opposite behaviour

The noisy single learner of notebook 16 §5: learning noise $T = 3\times10^{-4}$, prior $\mathcal N(0, I/c)$ with $c = 50$
(weight decay $a = 0.015$), 8 noise streams from each start (pretrained to stay home or to defect). The continuum
stationary law, the ground state of the Witten Laplacian, is the same for every step size. The sharpness of the D
minimum at $a = 0.015$ is about 9.5 (interpolated between 7.2 and 15.3), between $2/0.3 = 6.7$ and $2/0.1 = 20$.
''')

code(r'''
def noisy_split(name, start, T, eta=None):
    suffix = '' if eta is None else f'_eta{eta:g}'
    m = load(OUT / 'runs' / 'conditional' / f'{name}_{start}_T{T:g}{suffix}')['metrics']
    m['b'] = labels_of(m)
    eta = eta or E['learning_rate']
    late = m[m.step >= int(round(1000 * E['learning_rate'] / eta))]
    m = m.sort_values(['seed', 'step'])
    prev = m.groupby('seed').b.shift()
    per_chain = late.groupby('seed').b.apply(lambda x: (x == 'D').mean())
    return dict(T=T, eta=eta, start=start, p_D=(late.b == 'D').mean(), p_C=(late.b == 'C').mean(),
                D_share_chains=f'{per_chain.min():.2f}–{per_chain.max():.2f}',
                switches_per_chain=((m.b != prev) & prev.notna()).groupby(m.seed).sum().mean(), J1_late=late.J1.mean())

ns = pd.DataFrame([noisy_split('zone_pd_d1', st_, T, eta) for T, eta in [(2.7e-4, None), (3e-4, None), (3.3e-4, None), (3e-4, 0.1)]
                   for st_ in ['home', 'defect']])
ns.assign(T=ns['T'].map('{:g}'.format)).round(3)
''')

md(r'''
**Reading.** At $\eta = 0.3$ the learner defects 54–58 % of the time and switches between C and D 44–61 times per
chain, almost independently of $T$ (±10 %). At $\eta = 0.1$, with the same $T$, prior and diffusion time, it defects
**100 % of the time in every chain from both starts**, switching at most a few times on the way in, and its return
rises from 0.79 to 0.97. The continuum ground state predicts exactly this: D wins by an energy margin of about
$0.3/T \approx 1000$ nats. So the small-step learner sits at the Witten ground state. The large-step learner does not,
because the defecting basin is sharper than $2/\eta$. Its flat 55 / 45 split is the edge-of-stability chaos of §3, which
the noise barely affects. That is why the ±10 % temperature bracket of notebook 16 §5b could not move it.
''')

md(r'''
### Pre-registered, out of sample: the prior precision at fixed temperature

With the prior $\mathcal N(0, I/c)$ the weight decay is $a = cT$, so at a fixed temperature the precision moves the
learner through the regimes. At $T = 10^{-3}$, $c = 50$ ($a = 0.05$) is beyond the Morse point and the learner
cooperates. Recorded before these runs, from the noiseless $S(a)$ interpolated log-log:
* $c = 5$ ($a = 0.005$, $S \approx 4.0$, $0.3S = 1.2$): D held at $\eta = 0.3$, D share above 90 %.
* $c = 25$ ($a = 0.025$, $S \approx 13.5$): at $\eta = 0.3$ ($0.3S = 4.0$) D share below 80 % with switching; at
  $\eta = 0.1$ ($0.1S = 1.35$) above 90 %.
''')

code(r'''
X = E['conditional_prior']
rows = []
for c, eta in X['runs']:
    for start in ['home', 'defect']:
        path = OUT / 'runs' / 'conditional' / f"{X['game']}_{start}_T{X['temperature']:g}_eta{eta:g}_c{c:g}"
        if not (path / 'metrics.csv').exists():
            continue
        m = load(path)['metrics']
        m['b'] = labels_of(m)
        late = m[m.step >= m.step.max() / 2]
        m = m.sort_values(['seed', 'step'])
        prev = m.groupby('seed').b.shift()
        a = c * X['temperature']
        rows.append(dict(c=c, decay=a, eta=eta, start=start, p_D=(late.b == 'D').mean(), p_C=(late.b == 'C').mean(),
                         switches_per_chain=((m.b != prev) & prev.notna()).groupby(m.seed).sum().mean(),
                         J1_late=late.J1.mean()))
cp = pd.DataFrame(rows)
cp.round(3)
''')

md(r'''
**Result.** At $c = 25$ both predictions held. With the same temperature, prior and diffusion time, the smaller step
keeps the learner defecting in every chain from both starts (D share 1.00, return 0.95). The larger step, for which
$\eta S \approx 4$, gives a D share of 0.42 with about 88 switches per chain. That is the stability criterion working
out of sample: the decay $a = 0.025$ was never used to fit anything.

The $c = 5$ prediction failed. From the stay-home start the learner defects only about a quarter of the
time in the second half (table above), and the defect start loses defection as well. The table below follows both
starts. As the weights inflate from $\lVert\theta\rVert \approx 6$ (where the noiseless D minimum sits) towards the prior's
typical radius $\sqrt{P/c} = 16.8$, both runs settle into the same mix of mostly C with short visits to D.
''')

code(r'''
def chain_profile(path):
    run = load(path)
    m = run['metrics'].sort_values(['seed', 'step']).copy()
    m['b'] = labels_of(m)
    q = m.groupby(pd.cut(m.step, 4, labels=['1st', '2nd', '3rd', '4th']), observed=True).b.apply(lambda x: (x == 'D').mean())
    norms = np.linalg.norm(run['theta'][0], axis=2).mean(1)
    prev = m.groupby('seed').b.shift()
    return dict(**{f'D share, {k} quarter': v for k, v in q.items()},
                norm_start=norms[0], norm_end=norms[-1],
                switches_per_chain=((m.b != prev) & prev.notna()).groupby(m.seed).sum().mean())

X = E['conditional_prior']
c5 = {start: chain_profile(OUT / 'runs' / 'conditional' / f"{X['game']}_{start}_T{X['temperature']:g}_eta0.3_c5")
      for start in ['home', 'defect']}
pd.DataFrame(c5).T.round(2)
''')

md(r'''
Is defection lost to the edge of stability at the larger radius? Here is the learner's sharpness, with $a = cT$, at
every saved checkpoint of the stay-home runs at $\eta = 0.3$ (8 chains × 8 checkpoints), grouped by what the learner
is doing there. The $c = 25$ run, where the prediction held, is the comparison.
''')

code(r'''
g1 = game(X['game'], E)
rows = []
for c in [5, 25]:
    run = load(OUT / 'runs' / 'conditional' / f"{X['game']}_home_T{X['temperature']:g}_eta0.3_c{c}")
    for k, step in enumerate(run['steps']):
        for j, s in enumerate(run['config']['seeds']):
            th1, th2 = (torch.as_tensor(run['theta'][i][k, j]) for i in range(2))
            mb = measure_batch(g1, g1.policy(th1[None], 0), g1.policy(th2[None], 1))
            rows.append(dict(c=c, step=step, seed=s, b='D' if mb['D1'][0] > .5 else 'C' if mb['C1'][0] > .5 else 'other',
                             J1=float(mb['J1'][0]), norm=float(th1.norm()),
                             S=regularised_sharpness(g1, th1, th2, c * X['temperature'], tol=1e-4)))
ck = pd.DataFrame(rows)
ck[ck.b != 'other'].groupby(['c', 'b']).agg(checkpoints=('S', 'size'), return_J1=('J1', 'mean'), norm=('norm', 'median'),
                                            S_median=('S', 'median'), S_max=('S', 'max'),
                                            share_above_2_over_eta=('S', lambda x: (x > 2 / 0.3).mean())).round(3)
''')

md(r'''
**Reading.** The two failures to defect have different causes.
* **$c = 25$:** the defecting checkpoints are far past the edge, with median sharpness 12.6, so $\eta S \approx 3.8$.
  This is the chaos of §3.
* **$c = 5$:** they are not past it: median sharpness 2.6, and 10 of 11 below $2/\eta = 6.7$. They are also by far
  the better states for the learner, with return 0.99 against 0.61 when it stays home.

So at the weak prior defection is lost although it is both stable for the step and better paid. Whatever removes it
is not the mechanism of §2–§3.

The chain also looks like it is at equilibrium. Treating the learner's behaviour, sampled every 10 updates, as a Markov
chain (both starts pooled, after update 500), the probability currents are tiny and the spectrum is real. Detailed
balance holds almost exactly, as it should for one learner descending a fixed landscape.
''')

code(r'''
ms = []
for start, off in [('home', 0), ('defect', 10000)]:
    m = label_states(load(OUT / 'runs' / 'conditional' / f"{X['game']}_{start}_T{X['temperature']:g}_eta0.3_c5")['metrics'])
    m['seed'] = m['seed'] + off
    ms.append(m)
mk = markov_irreversibility(pd.concat(ms), lag=1, after=500)
print('states', mk['states'])
print('stationary', np.round(mk['pi'], 3), ' eigenvalues', np.round(mk['eigenvalues'], 3),
      ' entropy production per step', round(float(mk['entropy_production']), 4))
pd.DataFrame(mk['P'], index=mk['states'], columns=mk['states']).round(3)
''')

md(r'''
Two more tests were recorded before they ran (`conditional_prior_extra`, `conditional_temperature` in
`parameters.yaml`):

* **Step size.** If the loss is not a stability effect, a smaller step should not restore defection: at $c = 5$,
  $\eta = 0.1$ should give a D share within 10 points of $\eta = 0.3$, from both starts.
* **Temperature.** With $c$ fixed, the prior, and with it the radius $\sqrt{P/c}$, does not change with $T$. Only the
  weight on the return does. If the mix is the Gibbs law $e^{J/T}\,\mathcal N(0, I/c)$, and the volume term does not
  depend on $T$, the log odds $\log(p_D/p_C)$ rise by $(J_D - J_C)(1/T - 1000) \approx 0.39 \times 429 = 167$ nats at
  $T = 7\times10^{-4}$. Defection should then take over completely (above 95 %) at both $7\times10^{-4}$ and
  $5\times10^{-4}$. A D share below 60 % at $7\times10^{-4}$ would mean the mix is not that Gibbs law.
''')

code(r'''
def cond_row(path, **labels):
    if not (path / 'metrics.csv').exists():
        return None
    m = load(path)['metrics'].sort_values(['seed', 'step']).copy()
    m['b'] = labels_of(m)
    late = m[m.step >= m.step.max() / 2]
    prev = m.groupby('seed').b.shift()
    per_chain = late.groupby('seed').b.apply(lambda x: (x == 'D').mean())
    return dict(**labels, p_D=(late.b == 'D').mean(), p_C=(late.b == 'C').mean(),
                chains_mostly_D=f'{int((per_chain > .5).sum())}/{len(per_chain)}',
                switches_per_chain=((m.b != prev) & prev.notna()).groupby(m.seed).sum().mean(), J1_late=late.J1.mean())

base = OUT / 'runs' / 'conditional'
rows = []
for eta in [0.3] + [e for c, e in E['conditional_prior_extra']['runs'] if c == 5]:
    for start in ['home', 'defect']:
        rows.append(cond_row(base / f"{X['game']}_{start}_T{X['temperature']:g}_eta{eta:g}_c5", T=X['temperature'], eta=eta, start=start))
XT = E['conditional_temperature']
for T in XT['temperatures']:
    rows.append(cond_row(base / f"{XT['game']}_home_T{T:g}_eta{XT['eta']:g}_c{XT['c']:g}_x{XT['steps_scale']:g}", T=T, eta=XT['eta'], start='home'))
weak = pd.DataFrame([r for r in rows if r])
weak.round(3)
''')

md(r'''
**Reading.** Both recorded predictions failed, and together they reverse the entropic explanation.
* **Step.** At $c = 5$ the smaller step brings defection back: D share 0.96 and 0.98 from the two starts, in every
  chain, at the same radius $\lVert\theta\rVert \approx 17$. The step size does matter here.
* **Temperature.** Lowering $T$ at fixed $c$ moves the log odds by about 1.5 nats, not the 167 that a Gibbs law with a
  temperature-independent volume term requires.

So the $\eta = 0.3$ learner at the weak prior is not sampling the continuum Gibbs law. Something tied to the step
removes defection, although the checkpoints above put the defecting states below $2/\eta$.

Two explanations were recorded before measuring (`conditional_prior_extra` in `parameters.yaml`):
* **(a) The edge along the valley.** At radius 17 the sharpness of the defecting valley varies, and $\eta = 0.3$ is
  thrown out wherever it exceeds 6.7. Prediction: at least 25 % of the $\eta = 0.1$ run's defecting checkpoints have
  $S > 6.7$, against at most 10 % of the $\eta = 0.3$ run's.
* **(b) The first-order Witten weight $e^{-\eta\,\mathrm{tr}H/4}$.** The log odds fell by 4.1–5.5 between the two steps.
  That requires $\mathrm{tr}H_D - \mathrm{tr}H_C \approx 80$–$110$; under 30 rejects (b).
''')

code(r'''
def trace_and_top(g, th1, th2, a, probes=30, seed=0):
    x = th1.clone().requires_grad_(True)
    J = g.returns(g.policy(x[None], 0), g.policy(th2[None], 1))[0, 0]
    gr, = torch.autograd.grad(J, x, create_graph=True)
    def hv(v):
        v = torch.as_tensor(np.asarray(v).reshape(-1), dtype=torch.float64)
        o, = torch.autograd.grad(gr, x, grad_outputs=v, retain_graph=True)
        return a * v.numpy() - o.detach().numpy()
    from scipy.sparse.linalg import LinearOperator, eigsh
    P = g.n_params
    S = float(eigsh(LinearOperator((P, P), matvec=hv, dtype=np.float64), k=1, which='LA', return_eigenvectors=False, tol=1e-4)[0])
    z = np.random.default_rng(seed).choice([-1.0, 1.0], size=(probes, P))
    return S, float(np.mean([zi @ hv(zi) for zi in z]))

rows = []
for eta in [0.3, 0.1]:
    run = load(base / f"{X['game']}_home_T{X['temperature']:g}_eta{eta:g}_c5")
    pts = []
    for k, step in enumerate(run['steps'][1:], start=1):
        for j, s in enumerate(run['config']['seeds']):
            th1, th2 = (torch.as_tensor(run['theta'][i][k, j]) for i in range(2))
            mb = measure_batch(g1, g1.policy(th1[None], 0), g1.policy(th2[None], 1))
            b = 'D' if mb['D1'][0] > .5 else 'C' if mb['C1'][0] > .5 else 'other'
            if b != 'other':
                pts.append((b, th1, th2))
    rng = np.random.default_rng(0)
    for b in ['C', 'D']:
        sel = [p for p in pts if p[0] == b]
        for i in rng.permutation(len(sel))[:10]:
            S, tr = trace_and_top(g1, sel[i][1], sel[i][2], 0.005)
            rows.append(dict(eta=eta, b=b, S=S, trace=tr))
tt = pd.DataFrame(rows)
tt.groupby(['eta', 'b']).agg(n=('S', 'size'), S_median=('S', 'median'), share_S_above_6_7=('S', lambda x: (x > 2 / 0.3).mean()),
                             trace_median=('trace', 'median')).round(3)
''')

md(r'''
**Reading.** (b) is rejected. The trace of the Hessian of $V$ (which includes $Pa = 7.07$ from the decay) is only 2–5
higher at defection than at cooperation: the curvature is still rank one. (a) was not supported by this sample:
1 of 10 defecting checkpoints above 6.7 at either step. But 10 checkpoints is a small sample, so the next test looks
directly at the moments of exit.

### Exit autopsy

Recorded before the run (`exit_autopsy`): take the 8 final states of the $c = 5$, $\eta = 0.1$ run, 6 of which are in
D. Continue their Langevin chains for 300 updates at $\eta = 0.3$, and, as a control, at $\eta = 0.1$, measuring the
sharpness every 5 updates.
* If the $\eta = 0.3$ learner is thrown out at the edge, then in at least 60 % of exits from D the largest $S$ over
  the 20 updates before the exit is at least 6.7.
* At $\eta = 0.1$ at most one chain should leave D.
''')

code(r'''
aut = {eta: exit_autopsy_job((OUT, eta, 300, 5)) for eta in [0.3, 0.1]}
rows = []
for eta, d in aut.items():
    d = d.copy()
    d['inD'] = d.D1 > .5
    for ch, x in d.groupby('chain'):
        x = x.sort_values('step').reset_index(drop=True)
        for i in range(1, len(x)):
            if x.inD[i - 1] and not x.inD[i]:
                pre = x[(x.step >= x.step[i] - 20) & (x.step < x.step[i]) & x.S.notna()]
                rows.append(dict(eta=eta, chain=ch, exit_step=x.step[i], S_max_before=pre.S.max()))
ex_ = pd.DataFrame(rows)
summary = []
for eta, d in aut.items():
    inD = d[d.S.notna() & (d.D1 > .5)]
    e = ex_[ex_.eta == eta] if len(ex_) else ex_
    summary.append(dict(eta=eta, chains_starting_in_D=int((d[d.step == 0].D1 > .5).sum()),
                        D_share=float((d.D1 > .5).mean()), exits=len(e),
                        exits_after_S_above_edge=int((e.S_max_before >= 2 / 0.3).sum()) if len(e) else 0,
                        S_median_in_D=inD.S.median(), share_of_D_cloud_above_6_7=(inD.S > 2 / 0.3).mean()))
pd.DataFrame(summary).round(3)
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, eta in zip(axes, [0.1, 0.3]):
    d = aut[eta]
    for ch, x in d[d.S.notna()].groupby('chain'):
        if (d[(d.chain == ch) & (d.step == 0)].D1 > .5).all():
            ax.plot(x.step, x.S, lw=1, color=ETA_COLORS[eta], alpha=0.8)
    ax.axhline(2 / 0.3, color=GREY, ls='--', lw=1)
    ax.text(302, 2 / 0.3, '2/0.3', va='center', fontsize=8, color=GREY)
    ax.set_title(f'η = {eta:g}: the six chains that start in D', fontsize=10)
    ax.set_xlabel('update')
axes[0].set_ylabel('sharpness S')
axes[0].set_ylim(0, 25)
fig.tight_layout()
save_figure(fig, FIG, 'exit_autopsy')
plt.show()
''')

md(r'''
**Reading.** Both recorded predictions held.
* At $\eta = 0.3$ all six chains leave D within 50 updates. Most exits follow a sharpness above $2/\eta$ within the
  previous 20 updates (table), with peaks of 10–43.
* At $\eta = 0.1$ no chain leaves D in 300 updates, although its sharpness swings between about 2 and 14.

The small-step learner's defecting cloud has median sharpness 5.7, and about a third of it lies beyond $2/0.3$. None
of it lies beyond $2/0.1 = 20$. The 10-checkpoint sample above had simply been too small to see that third. So the
weak-prior loss *is* the edge of stability, but of the noisy cloud rather than of the noiseless minimum. With a weak
prior the noise holds the learner at radius 17, far from the minimum (where $S = 4.0$). There the sharpness of the
defecting valley fluctuates widely, and the large step is thrown out each time the chain wanders into its sharp
third. The out-of-sample prediction had used the noiseless minimum, which is not where the noisy learner lives.

### Not a thermal escape

Could the learner instead be kicked across the D boundary by the noise, inside a basin that is still stable? Along
the sharp direction $v$ the step softens the curvature to $S(1 - \eta S/2)$, so the spread there is
$\sigma^2 = T/\big(S(1 - \eta S/2)\big)$. Here are the distances $d_\pm$ from each defecting checkpoint to the D
boundary along $\pm v$, and the resulting chance per update of crossing it, $\Phi(-d_+/\sigma) + \Phi(-d_-/\sigma)$
(1 when $\eta S \ge 2$). A prediction recorded before measuring (`exit_rate`) put the implied mean D lifetime at
$c = 5$, $\eta = 0.3$ within a factor 5 of the observed 60 updates.
''')

code(r'''
bd = boundary_distance_job((OUT, 1e-3))
bsum = bd.groupby(['run']).agg(D_checkpoints=('S', 'size'), S_median=('S', 'median'), d_plus=('d_plus', 'median'),
                               d_minus=('d_minus', 'median'),
                               beyond_edge_at_0_3=('S', lambda x: (x > 2 / 0.3).mean()),
                               p_exit_eta0_3=('p_exit_eta0.3', 'mean'), p_exit_eta0_1=('p_exit_eta0.1', 'mean'))
bsum['z_at_eta0_3'] = [np.median(np.minimum(x.d_plus, x.d_minus) / np.sqrt(1e-3 / (x.S * (1 - 0.3 * x.S / 2)).clip(lower=1e-9)))
                       for _, x in bd.groupby('run')]
bsum.round(4)
''')

md(r'''
## 5. Two learners: does mutual defection sit at the edge of stability?

Notebook 15 found an irreversible cycle in the fixed-norm interior game (both players learn, $T = 10^{-3}$, noise
along spheres, no weight decay): CC → one-sided defection → DD, and then straight back to CC. Here is player 1's
own sharpness $\lambda_{\max}(-\nabla^2_{\theta_1}J_1)$, with player 2 frozen at the same checkpoint, at every checkpoint
after update 1000 where the pair is in CC or DD (discovery and confirmation seeds).
''')

code(r'''
g1 = game('zone_pd_d1', E)
rows = []
for split in ['discovery', 'confirmation']:
    run = load(norm_path(OUT, 'zone_pd_d1', 'fixed', split, E))
    m = label_states(run['metrics'])
    for k, step in enumerate(run['steps']):
        if step < 1000:
            continue
        for j, s in enumerate(run['config']['seeds']):
            state = m[(m.step == step) & (m.seed == s)].state.iloc[0]
            if state in ('CC', 'DD'):
                th1, th2 = (torch.as_tensor(run['theta'][i][k, j]) for i in range(2))
                rows.append(dict(split=split, step=step, seed=s, state=state, norm=float(th1.norm()),
                                 S=regularised_sharpness(g1, th1, th2, 0.0, tol=1e-4)))
cyc = pd.DataFrame(rows)
cyc.groupby('state').agg(checkpoints=('S', 'size'), S_median=('S', 'median'), S_q90=('S', lambda x: x.quantile(.9)),
                         S_max=('S', 'max'), share_above_2_over_eta=('S', lambda x: (x > 2 / 0.3).mean()),
                         norm=('norm', 'median')).round(3)
''')

md(r'''
**Reading.** In the two-learner game, with no weight decay and norms around 14, mutual defection is still sharp and
cooperation flat: median sharpness 3.8 at DD against 0.09 at CC. The DD values crowd against the stability bound:
the 90th percentile is 6.63, against $2/\eta = 6.67$, and 10 % of DD checkpoints lie beyond it. That is what
self-stabilisation at the edge of stability looks like (§3): configurations sharper than $2/\eta$ do not last. It
suggests that the cycle's direct DD → CC jumps are ejections from the edge into the flat cooperative basin. The
small-step run below tests that.
''')

md(r'''
### Smaller steps for two learners

Two runs repeat notebook 16's two-learner game with the prior ($c = 50$) at smaller steps, for the same diffusion time:

* $T = 3\times10^{-4}$ (stability window), $\eta = 0.1$ instead of 0.3;
* $T = 10^{-3}$ (beyond the Morse point), $\eta = 0.05$.

A third repeats notebook 15's fixed-norm cycle at $\eta = 0.1$. All predictions were recorded in `parameters.yaml`
(`prior_eta`, `cycle_eta`) before the runs.
''')

code(r'''
def joint_summary(path, label, after_frac=0.25):
    if not (path / 'metrics.csv').exists():
        return None
    run = load(path)
    m = label_states(run['metrics'])
    after = m.step.max() * after_frac
    tf = time_fractions(m, after=after).mean()
    fin = m[m.step == m.step.max()]
    return dict(run=label, eta=run['config']['eta'], time_DD=tf.get('DD', 0.), time_CC=tf.get('CC', 0.),
                time_NN=tf.get('NN', 0.), time_one_sided=sum(tf.get(k, 0.) for k in tf.index if 'out' in k or k in ('CD', 'DC')),
                final=dict(fin.state.value_counts()))

pe = E['prior_eta']
rows = [joint_summary(prior_path(OUT, 'zone_pd_d1', T, 'discovery', E), f'prior, T = {T:g}') for T in [3e-4, 1e-3]]
rows += [joint_summary(prior_eta_path(OUT, n, T, eta, 'discovery'), f'prior, T = {T:g}') for n, T, eta in pe['runs']]
rows += [joint_summary(norm_path(OUT, 'zone_pd_d1', 'fixed', 'discovery', E), 'fixed norm, T = 0.001'),
         joint_summary(OUT / 'runs' / 'norm' / 'zone_pd_d1_T0.001_fixed_eta0.1_discovery', 'fixed norm, T = 0.001')]
pd.DataFrame([r for r in rows if r]).round(3)
''')

md(r'''
**Result.** At $T = 3\times10^{-4}$ the smaller step $\eta = 0.1$ gives DD 78.8 % of the time after the first quarter,
against 55.5 % at $\eta = 0.3$, and no CC or one-sided defection at all; all 8 seeds are in DD at the end. The recorded
threshold of 80 % was missed narrowly; the end-state part held (8 of 8). At $T = 10^{-3}$, where the
decay $a = 0.05$ leaves no defecting minimum (§2), a step six times smaller does not bring defection back: DD 0 % of
the time at $\eta = 0.05$ as at 0.3, CC 58 % and NN 39 % (against 60 % and 34 %), and 7 of 8 seeds end in CC. That
prediction held. The two learners cooperate there because of the decay, not because of the step.
''')

md(r'''
**The fixed-norm cycle at $\eta = 0.1$.** The prediction (`cycle_eta`): if the direct DD → CC jumps of the cycle at
$\eta = 0.3$ are ejections at the edge of stability, then at $\eta = 0.1$ ($2/\eta = 20$) mutual defection is stable,
and
* the DD share rises above the 33–38 % of $\eta = 0.3$;
* per seed, direct DD → CC jumps fall below CC → DD jumps, or vanish;
* the entropy production at lag 1 falls below the 0.033–0.037 of $\eta = 0.3$.

The runs are compared at equal diffusion time $\eta t$. Every run logs every $7.5/\eta$ updates (25 at $\eta = 0.3$,
75 at $\eta = 0.1$), so one lag is the same diffusion time in both. The counts start at update 1000 for
$\eta = 0.3$ and at update 3000 for $\eta = 0.1$.
''')

code(r'''
def direct_flows(m, after):
    rows = []
    for s, d in m[m.step >= after].sort_values(['seed', 'step']).groupby('seed'):
        st = d.state.to_numpy()
        a, b = st[:-1], st[1:]
        rows.append(dict(seed=s, CC_to_DD=int(((a == 'CC') & (b == 'DD')).sum()),
                         DD_to_CC=int(((a == 'DD') & (b == 'CC')).sum())))
    t = pd.DataFrame(rows)
    t['net'] = t.DD_to_CC - t.CC_to_DD
    return t

cyc_runs = [('η = 0.3, discovery seeds', norm_path(OUT, 'zone_pd_d1', 'fixed', 'discovery', E), 1000),
            ('η = 0.3, confirmation seeds', norm_path(OUT, 'zone_pd_d1', 'fixed', 'confirmation', E), 1000),
            ('η = 0.1, discovery seeds', OUT / 'runs' / 'norm' / 'zone_pd_d1_T0.001_fixed_eta0.1_discovery', 3000)]
rows, flows = [], {}
for label, path, after in cyc_runs:
    if not (path / 'metrics.csv').exists():
        continue
    m = label_states(load(path)['metrics'])
    tf = time_fractions(m, after=after).mean()
    flows[label] = t = direct_flows(m, after)
    r = markov_irreversibility(m, lag=1, after=after)
    rows.append(dict(run=label, DD=tf.get('DD', 0.), CC=tf.get('CC', 0.), CC_to_DD=int(t.CC_to_DD.sum()),
                     DD_to_CC=int(t.DD_to_CC.sum()), seeds_net_DD_to_CC=int((t.net > 0).sum()),
                     seeds_net_CC_to_DD=int((t.net < 0).sum()), entropy_production=r['entropy_production']))
pd.DataFrame(rows).set_index('run').round(4)
''')

code(r'''
show = [(label, path, after) for label, path, after in cyc_runs if 'confirmation' not in label
        and (path / 'metrics.csv').exists()]
fig, axes = plt.subplots(1, len(show), figsize=(5.2 * len(show), 3.4), squeeze=False)
seen = set()
for ax, (label, path, after) in zip(axes[0], show):
    m = label_states(load(path)['metrics'])
    seen |= set(m.state)
    draw_raster(ax, m, label)
    ax.axvline(after, color='k', lw=.8, ls='--')
entries = {}                                       # one legend entry per colour (CD and DC share one)
for s in STATES:
    if s in seen:
        entries.setdefault(STATE_COLORS[s], []).append(s)
axes[0, -1].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in entries], [' / '.join(v) for v in entries.values()],
                   loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
save_figure(fig, FIG, 'cycle_small_step')
plt.show()
''')

md(r'''
Mutual-defection episodes in the counting window: how many, how many last to the end of the run, their mean length
in diffusion time ($\eta \times$ updates; episodes still running at the end are counted up to the end), and the states
that DD is left for.
''')

code(r'''
rows = []
for label, path, after in cyc_runs:
    if not (path / 'metrics.csv').exists():
        continue
    run = load(path)
    m = label_states(run['metrics'])
    ep = episodes(m[m.step >= after])
    dd = ep[ep.state == 'DD']
    exits = []
    for s, d in m[m.step >= after].sort_values(['seed', 'step']).groupby('seed'):
        st = d.state.to_numpy()
        exits += [b for a_, b in zip(st[:-1], st[1:]) if a_ == 'DD' and b != 'DD']
    rows.append(dict(run=label, DD_episodes=len(dd), lasting_to_the_end=int(dd.censored.sum()),
                     mean_length_diffusion_time=run['config']['eta'] * dd.duration.mean(),
                     DD_left_for=dict(pd.Series(exits, dtype=object).value_counts())))
pd.DataFrame(rows).set_index('run').round(1)
''')

md(r'''
Player 1's own sharpness at the CC and DD checkpoints of the $\eta = 0.1$ run (update $\ge 3000$), measured as in the
first table of this section, against $2/0.3 = 6.67$, the largest sharpness an $\eta = 0.3$ learner can hold.
''')

code(r'''
run01 = load(OUT / 'runs' / 'norm' / 'zone_pd_d1_T0.001_fixed_eta0.1_discovery')
rows = []
for k, step in enumerate(run01['steps']):
    if step < 3000:
        continue
    for j, s in enumerate(run01['config']['seeds']):
        th1, th2 = (torch.as_tensor(run01['theta'][i][k, j]) for i in range(2))
        mb = measure_batch(g1, g1.policy(th1[None], 0), g1.policy(th2[None], 1))
        state = behaviour_state({key: mb[key][0] for key in ('C1', 'D1', 'N1', 'C2', 'D2', 'N2')})
        if state in ('CC', 'DD'):
            rows.append(dict(step=step, seed=s, state=state, norm=float(th1.norm()),
                             S=regularised_sharpness(g1, th1, th2, 0.0, tol=1e-4)))
cyc01 = pd.DataFrame(rows)
cyc01.groupby('state').agg(checkpoints=('S', 'size'), S_median=('S', 'median'), S_q90=('S', lambda x: x.quantile(.9)),
                           S_max=('S', 'max'), share_above_2_over_0_3=('S', lambda x: (x > 2 / 0.3).mean()),
                           norm=('norm', 'median')).round(3)
''')

md(r'''
**Result.** All three predictions held. Counted from update 3000, the diffusion time of update 1000 at $\eta = 0.3$:
* DD fills 93 % of the time at $\eta = 0.1$, against 33–38 % at $\eta = 0.3$.
* No seed has a single direct DD → CC or CC → DD jump, against 19–23 DD → CC jumps per 8 seeds at $\eta = 0.3$.
* The entropy production at lag 1 is 0.000, against 0.033–0.037.

All 8 seeds end in DD. Of the 9 DD episodes, 8 last to the end of the run, with a mean length of 746 in diffusion
time against 66–76 at $\eta = 0.3$; the one that ends goes to a mixed state, not to cooperation. With the smaller step
the cycle stops at mutual defection.

**The sharpness does not show how the step does it.** At $\eta = 0.1$, player 1's own sharpness at DD checkpoints has
median 3.85, and 10.6 % of them lie above $2/0.3 = 6.67$. At $\eta = 0.3$ the numbers are 3.78 and 10 % (the first
table of this section). So most of the DD states that $\eta = 0.1$ holds for good are ones an $\eta = 0.3$ learner
could hold too, by the $2/\eta$ bound. This differs from the weak prior of §4, where the small-step defecting cloud
had median 5.7 and a third of it beyond 6.67. The bound can still be what ends the $\eta = 0.3$ episodes, through the
tenth of the time spent past it, if those spells end in exits. An exit autopsy as in §4 would tell: restart at
$\eta = 0.3$ from the DD states of the $\eta = 0.1$ run and follow both players' sharpness at every update. (The 3 CC
checkpoints of the $\eta = 0.1$ run are too few to compare.)
''')

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, OUT)
print('wrote', OUT, len(cells), 'cells')
