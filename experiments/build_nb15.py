"""Builds experiments/15_grid_pd.ipynb (cells only; execute with nbconvert afterwards)."""
import nbformat as nbf
from pathlib import Path

OUT = Path('/home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/15_grid_pd.ipynb')
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r'''
# 15 · The Prisoner's Dilemma on grids: noise, frozen cooperation and the missing spectral gap

**Question.** When independent gradient learners play a Prisoner's Dilemma on a grid, which property of the regret
landscape decides whether they cooperate, and for how long? Here the property turns out to be spectral: whether the
Witten Laplacian of each player's regret, the operator that governs noisy gradient learning, has a gap.

**Games** (`gridpd.py`; settings in `parameters.yaml → experiments.grid_pd`). Two players on a 5×5 grid move
simultaneously for 8 steps (up, down, left, right, stay) and see both positions. Each cell is labelled C, D or N
(neither) for each player, and the payoff is the PD of the two labels (R = 3, S = 0, T = 5, P = 1). In the **zone**
games used here the payoff is paid after every move, so position is the action and one episode is an 8-round PD.
Each player starts on its own C cell ("home"); its D cell is $d$ steps up (`zone_pd`: $d = 2$, on the top wall;
`zone_pd_d1`: $d = 1$). A player on no goal gets `none` = 0 and its partner is paid as if facing a defector.
The **optional PD** (`zone_opd*`, the PD with an exit option; Hauert et al. 2002) instead pays $\sigma = 2$ to anyone
involved with an absent player. Payoffs are divided by payoff range × 8 paid steps, so regrets lie in [0, 1].

**Learning.** Simultaneous exact own-return gradient ascent, $\eta = 0.3$, an MLP $5\to32\to32\to5$ per player
($P = 1413$ weights), with Langevin **learning noise** at temperature $T$:
$\theta_i \leftarrow \theta_i + \eta\nabla_{\theta_i}J_i + \sqrt{2\eta T}\,\xi$.

**Behavioural states**, from each player's share of steps on C, D and N: CC, DD, CD/DC, NN (both mostly off the goals),
"P$i$ out, P$j$ C/D" (one player mostly off the goals), else *mixed*.
''')

md(r'''
**Why the Witten Laplacian.** With the opponent frozen, player $i$'s noisy update is the Euler–Maruyama step (time step
$\eta$) of $d\theta = -\nabla f\,dt + \sqrt{2T}\,dW$ with $f = R_i - B_i = -J_i$ (the best-response value $B_i$ is fixed).
Its generator $L = T\Delta - \nabla f\cdot\nabla$ is conjugate to the Witten Laplacian
$\Delta_f = -T^2\Delta + \tfrac14\lvert\nabla f\rvert^2 - \tfrac T2\Delta f$ (Witten 1982). When $e^{-f/T}$ is normalisable,
$\Delta_f$ has a discrete spectrum: the ground state is the stationary law, and there is one exponentially small
eigenvalue per metastable basin (Eyring–Kramers; Bovier–Gayrard–Klein 2004, Helffer–Klein–Nier 2004). Those eigenvalues
are the rates at which behaviour switches.

A regret is **bounded** ($0 \le R_i \le 1$) while parameter space is not, so $e^{-f/T}$ is *not* normalisable. Far out,
the softmax saturates, $f$ stops depending on $\theta$, and $\Delta_f \to -T^2\Delta$, whose spectrum is $[0, \infty)$.
There is no gap and no metastability, only drift: isotropic noise in $P$ dimensions pushes the norm outwards,
$\mathbb E\lVert\theta_t\rVert^2 = \lVert\theta_0\rVert^2 + 2\eta TP\,t$ (an entropic force $(P-1)T/r$). Below we test the
predictions: frozen behaviour, regret without slope, exits that slow down with age, and their disappearance once the
drift is removed.
''')

code(r'''
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import core
from core import set_style, results_dir, save_figure, PLAYER_COLORS, GREY
from gridpd import *

set_style()
E = settings()
OUT = results_dir('15_grid_pd')
NOISE = E['noise']
TEMPS = NOISE['temperatures']
P = game('zone_pd').n_params

def cached_csv(path, compute):
    if path.exists():
        return pd.read_csv(path)
    df = compute()
    df.to_csv(path, index=False)
    return df

def noise_run(name, T, split='discovery'):
    return load(run_path(OUT, 'noise', name, T, split))

def norm_run(name, mode, split='discovery'):
    T = E['norm_control']['temperature']
    if mode == 'free':
        return noise_run(name, T, split)
    return load(OUT / 'runs' / 'norm' / f'{name}_T{T:g}_{mode}_{split}')

print(f'P = {P} weights per player; games:', ', '.join(NOISE['games']))
''')

md(r'''
## 1. Checks

The batched evaluator against `core.evaluate` / `core.best_response` (the reference DP of notebooks 01–11) for random
weights, and $J$ against Monte Carlo.
''')

code(r'''
def check_against_core(n_profiles=3):
    worst = 0.
    for name in ['opd_end', 'zone_opd', 'zone_pd_d1']:
        g = game(name)
        cg = g.to_core()
        gen = torch.Generator().manual_seed(0)
        th = [torch.stack([g.init(2 * s + i) + .5 * torch.randn(g.n_params, generator=gen, dtype=torch.float64)
                           for s in range(n_profiles)]) for i in range(2)]
        with torch.no_grad():
            J, B, R = g.regrets(*th)
            p, q = g.policy(th[0], 0).numpy(), g.policy(th[1], 1).numpy()
        for k in range(n_profiles):
            Jc = core.evaluate(cg, [p[k], q[k]])
            Bc = [core.best_response(cg, [p[k], q[k]], i)[0] for i in range(2)]
            worst = max(worst, np.abs(J[k].numpy() - Jc).max(), np.abs(B[k].numpy() - np.array(Bc)).max())
    return worst

def monte_carlo(name='zone_opd', episodes=40000, seed=0):
    g = game(name)
    th = [g.init(i)[None] for i in range(2)]
    with torch.no_grad():
        p, q = g.policy(th[0], 0)[0].numpy(), g.policy(th[1], 1)[0].numpy()
        J = g.returns(g.policy(th[0], 0), g.policy(th[1], 1))[0].numpy()
    rng, s, total = np.random.default_rng(seed), np.full(episodes, g.s0), np.zeros((episodes, 2))
    for t in range(g.horizon):
        a = (rng.random(episodes)[:, None] > np.cumsum(p[t, s], -1)).sum(-1)
        b = (rng.random(episodes)[:, None] > np.cumsum(q[t, s], -1)).sum(-1)
        s = g.next_state[s, a, b]
        total += g.stage[s] * g.gamma ** t
    return J, total.mean(0), total.std(0) / episodes ** .5

worst = check_against_core()
J, mc, se = monte_carlo()
print(f'max |gridpd - core| over J and B: {worst:.1e}')
print(f'Monte Carlo: exact J = {np.round(J, 4)}, MC = {np.round(mc, 4)}, z = {np.round((mc - J) / se, 2)}')
assert worst < 1e-12 and np.all(np.abs((mc - J) / se) < 5)
''')

md(r'''
## 2. What noisy learners do

Eight seeds per game and temperature, 4000 updates from the default initialisation.
''')

code(r'''
runs = {(name, T): noise_run(name, T) for name in NOISE['games'] for T in TEMPS}
labelled = {key: label_states(run['metrics']) for key, run in runs.items()}

fig, axes = plt.subplots(len(NOISE['games']), len(TEMPS), figsize=(15, 11), sharex=True)
for r, name in enumerate(NOISE['games']):
    for c, T in enumerate(TEMPS):
        draw_raster(axes[r, c], labelled[name, T], f'{name}, T = {T:g}')
handles = [plt.Rectangle((0, 0), 1, 1, color=STATE_COLORS[s]) for s in STATES]
fig.legend(handles, STATES, loc='lower center', ncol=5, frameon=False)
fig.subplots_adjust(bottom=.08)
save_figure(fig, OUT, 'noise_rasters')
plt.show()

frac = pd.concat({f'{name}, T={T:g}': time_fractions(labelled[name, T], after=1000).mean()
                  for name in NOISE['games'] for T in TEMPS}, axis=1).T.fillna(0)
frac.round(2)
''')

md(r'''
**Reading.** Defection is reached in every run when the D cell is on the wall (`zone_pd`, $d = 2$), at every
temperature. When the D cell is an interior cell (`zone_pd_d1`) the learners defect at $T \le 10^{-4}$. At
$T = 10^{-3}$ they mostly don't: cooperation forms early and lasts thousands of updates, and the rest is a
patchwork of one player out and conventions. The optional PD mostly ends with both players out (NN).
More noise gives more cooperation, which is the opposite of what a barrier-crossing picture predicts.
''')

md(r'''
## 3. Without a prior there is no spectral gap: noise freezes behaviour

Three predictions of the missing gap. (i) The weight norm follows the pure-noise law
$\lVert\theta_t\rVert^2 \approx \lVert\theta_0\rVert^2 + 2\eta TP\,t$, whatever the game. (ii) The policies saturate (entropy
→ 0), so (iii) the slope vanishes even where regret is large: behaviour is frozen, not settled.
''')

code(r'''
def norm_curves():
    rows = []
    for (name, T), run in runs.items():
        n2 = (run['theta'][0] ** 2).sum(-1).mean(1)
        for step, v in zip(run['steps'], n2):
            rows.append(dict(game=name, T=T, step=step, norm2=v))
    return pd.DataFrame(rows)

nc = norm_curves()
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for (name, T), d in nc.groupby(['game', 'T']):
    axes[0].plot(d.step, d.norm2, color={0.0: GREY, 1e-4: '#74b9ff', 1e-3: '#0984e3'}[T], alpha=.7,
                 label=f'T = {T:g}' if name == NOISE['games'][0] else None)
steps = np.arange(0, NOISE['steps'] + 1, 250)
n0 = nc[nc.step == 0].norm2.mean()
for T in TEMPS[1:]:
    axes[0].plot(steps, n0 + 2 * E['learning_rate'] * T * P * steps, 'k--', lw=1)
axes[0].set(xlabel='update', ylabel=r'$\|\theta_1\|^2$ (mean over seeds)', title='weight norm (dashed: pure-noise law)')
axes[0].legend()
for (name, T), m in labelled.items():
    e = m.groupby('step').entropy1.mean()
    axes[1].plot(e.index, e.values, color={0.0: GREY, 1e-4: '#74b9ff', 1e-3: '#0984e3'}[T], alpha=.7)
axes[1].set(xlabel='update', ylabel='policy entropy of player 1 (nats, mean over states)', title='saturation',
            yscale='log')
late = pd.concat([labelled[name, 1e-3] for name in NOISE['games']])
late = late[late.step >= 1000]
for st, d in late.groupby('state'):
    axes[2].scatter(d.R1, d.grad1.clip(lower=1e-30), s=4, color=STATE_COLORS[st], alpha=.4, label=st)
axes[2].set(yscale='log', xlabel='regret of player 1', ylabel=r'$\|\nabla_{\theta_1}J_1\|$',
            title='T = 1e-3, updates ≥ 1000: slope vs regret')
axes[2].legend(fontsize=7, markerscale=3, ncol=2)
save_figure(fig, OUT, 'freezing')
plt.show()

frozen = late[(late.R1 > .2) & (late.grad1 < 1e-6)]
print(f'T = 1e-3, updates >= 1000: {len(frozen) / len(late):.0%} of logged profiles have regret > 0.2 '
      f'and slope < 1e-6; median slope at regret > 0.2: {late[late.R1 > .2].grad1.median():.1e}')
''')

md(r"""
**Reading.** (i) The squared norm follows the pure-noise law at both temperatures in every game (left): the noise, not
the gradient, sets the scale of the weights. (ii) The policies saturate (middle). Gradient ascent alone also lowers
the entropy in some games ($T = 0$, grey); noise makes it faster and deeper. (iii) After update 1000 at $T = 10^{-3}$,
19 % of the logged profiles have regret above 0.2 and slope below $10^{-6}$; the median slope among profiles with regret
above 0.2 is $6\times10^{-17}$ (right). The cooperative states (green, regret 0.4 for each player) have slopes spread
over 30 orders of magnitude: cooperation here is frozen, not stable.
""")

md(r'''
**The trapped learner.** A cleaner test of (iii): player 2 is frozen as a stay-home network (an unconditional
cooperator) and player 1, pretrained to stay home, learns against it in a 5×5 zone PD whose D cell is $d$ steps above
home. Its regret is large (defecting always pays). With a gap, noise would eventually carry it over to defection; with
no gap it should freeze instead.
''')

code(r'''
X = E['escape']
def escape_table():
    rows = []
    for d in X['distances']:
        for T in X['temperatures']:
            m = load(OUT / 'runs' / 'escape' / f'escape_d{d}_T{T:g}')['metrics']
            last = m[m.step == m.step.max()]
            rows.append(dict(d=d, T=T, chains=m.seed.nunique(),
                             escaped=int((m.groupby('seed').D1.max() > X['escaped_share']).sum()),
                             regret_start=m[m.step == 0].R1.mean(), regret_end=last.R1.mean(),
                             slope_start=m[m.step == 0].grad1.mean(), slope_end=last.grad1.max()))
    return pd.DataFrame(rows)

esc = escape_table()
esc.round(4)
''')

md(r"""
**Reading.** No chain escapes, with or without noise (0 of 24 noisy chains). Without noise the slope stays near
$3$–$8\times10^{-4}$ and the learner climbs very slowly. With noise the slope falls: by a factor of about 1000 at
$d = 1$, $T = 10^{-3}$, and to below $10^{-10}$ at $T = 10^{-2}$ for every $d$ (at $d = 2, 3$ and $T = 10^{-3}$ it is
unchanged over 800 updates). At $d = 1$, $T = 10^{-2}$ the regret even rises (0.40 → 0.52): the noise pushes the
learner off its home cell, not over to D. More noise gives less escape, the opposite of a barrier-crossing picture.
""")

md(r'''
**Exits slow down with age.** With a gap, the time spent in a metastable behaviour is exponential: the exit rate does
not depend on how long the behaviour has lasted. Without one, it falls with age, because the longer a behaviour
lasts, the more saturated it is.
''')

code(r'''
bins = [0, 100, 300, 1000, 4000]
haz = pd.concat({f'{name}, T={T:g}': hazard_by_age(episodes(labelled[name, T]), bins).set_index('age_from').hazard
                 for name in NOISE['games'] for T in TEMPS[1:]}, axis=1).T
haz.columns = [f'age {a}-{b}' for a, b in zip(bins[:-1], bins[1:])]
haz.round(5)
''')

md(r"""
**Reading.** In every noisy run the exit rate falls with the age of the behaviour, by a factor of 5 to 20 from the
first 100 updates to ages above 1000. (In `zone_pd` and in `zone_pd_d1` at $T = 10^{-4}$, no state that lasted 300 updates
ever ended.) This is what the missing gap predicts, but a mixture of fragile and robust states would produce the same
pattern. The next test separates the two.
""")

md(r"""
**A sharper prediction, which fails.** If behaviour changed only because isotropic noise turns $\theta$ on the sphere of
radius $r(t)$, each update would rotate it by about $\sqrt{2\eta T}/r$ per tangent direction, and the switching rate per
update would fall like $1/r(t)^2$: a logarithmic clock. With a fixed norm or a prior, $r$ is constant and so would the
rate be. Below are switches per 1000 updates in windows of absolute time, next to that prediction (normalised to the
250–500 window).
""")

code(r"""
def switching_clock(m, run, edges=(0, 250, 500, 1000, 2000, 4000)):
    m = m.sort_values(['seed', 'step'])
    prev = m.groupby('seed').state.shift()
    sw = (m.state != prev) & prev.notna()
    r2 = np.mean([(th ** 2).sum(-1).mean(1) for th in run['theta']], axis=0)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = sw[(m.step > lo) & (m.step <= hi)].sum() / m.seed.nunique()
        rows.append(dict(window=f'{lo}-{hi}', r=np.sqrt(np.interp((lo + hi) / 2, run['steps'], r2)),
                         switches_per_1000=1000 * k / (hi - lo)))
    d = pd.DataFrame(rows)
    d['angular_clock_prediction'] = d.switches_per_1000.iloc[1] * d.r.iloc[1] ** 2 / d.r ** 2
    return d.set_index('window')

clock = pd.concat({'zone_pd_d1, free': switching_clock(labelled['zone_pd_d1', 1e-3], runs['zone_pd_d1', 1e-3]),
                   'zone_opd, free': switching_clock(labelled['zone_opd', 1e-3], runs['zone_opd', 1e-3])}, axis=1)
display(clock.round(2))

late_eps = pd.concat({name: episodes(labelled[name, 1e-3]) for name in ['zone_pd_d1', 'zone_opd']})
late_eps = late_eps[late_eps.start >= 1000]
print('most common switches after update 1000 (T = 1e-3):')
late_eps.groupby(['state', 'next']).size().sort_values(ascending=False).head(8)
""")

md(r"""
**Reading.** The prediction fails. After the first 250 updates the switching rate stays flat (`zone_pd_d1`: 2–3.75 per
1000 updates) or rises (`zone_opd`: 4.5 → 7.1), while $r$ grows from 19 to 51 and the angular clock predicts a 7-fold
fall. Almost all late switches are flickers between NN and "one player out, the other on D or C". One player sits at
the 50 % threshold of the share of steps on a goal, and moving its arrival by one step flips the label. So the
falling hazard above comes from a mixture of fragile and robust states, not from a slowing global clock. What is
frozen is the slope of the long-lived conventions (CC and DD, several of them censored at update 4000).
""")

md(r'''
## 4. Restoring the gap

Two ways to remove the outward drift, both at $T = 10^{-3}$ (`norm_control`):

* **fixed norm**: each noisy update is rescaled to the norm the noiseless update would have had, so the noise moves
  the weights only along spheres (a compact space: discrete spectrum);
* **prior**: weight decay $a = 0.05 = cT$ with $c = 50$, so the stationary law of one learner (opponent frozen)
  is $e^{J_i/T}\,\mathcal N(0, I/c)$, a tempered posterior, and $\Delta_f$ has a discrete spectrum.
''')

code(r'''
modes = ['free', 'fixed', 'decay']
nruns = {(name, mode): norm_run(name, mode) for name in E['norm_control']['games'] for mode in modes}
nlab = {k: label_states(r['metrics']) for k, r in nruns.items()}
fig, axes = plt.subplots(len(E['norm_control']['games']), 3, figsize=(15, 7), sharex=True)
for r, name in enumerate(E['norm_control']['games']):
    for c, mode in enumerate(modes):
        norm_end = np.linalg.norm(nruns[name, mode]['theta'][0][-1], axis=1).mean()
        draw_raster(axes[r, c], nlab[name, mode], f'{name}, {mode} (final |θ1| = {norm_end:.0f})')
fig.legend(handles, STATES, loc='lower center', ncol=5, frameon=False)
fig.subplots_adjust(bottom=.12)
save_figure(fig, OUT, 'norm_control_rasters')
plt.show()

def summary(m, run):
    eps = episodes(m)
    fin = m[m.step == m.step.max()]
    return dict(**{f'time {s}': v for s, v in time_fractions(m, after=1000).mean().items() if v > .01},
                episodes_per_seed=len(eps) / m.seed.nunique(), final_regret=fin[['R1', 'R2']].mean().mean(),
                final_entropy=fin.entropy1.mean(), final_norm=np.linalg.norm(run['theta'][0][-1], axis=1).mean())

pd.DataFrame({f'{name}, {mode}': summary(nlab[name, mode], nruns[name, mode])
              for name in E['norm_control']['games'] for mode in modes}).T.fillna(0).round(3)
''')

code(r'''
haz2 = pd.concat({f'zone_pd_d1, {mode}': hazard_by_age(episodes(nlab['zone_pd_d1', mode]), bins).set_index('age_from').hazard
                  for mode in modes}, axis=1).T
haz2.columns = [f'age {a}-{b}' for a, b in zip(bins[:-1], bins[1:])]
haz2.round(5)
''')

md(r"""
**Reading.** Removing the outward drift changes behaviour only in the interior layout. With a fixed norm
($r \approx 16$) `zone_pd_d1` keeps switching between CC (50 %) and DD (33 %), about 34 episodes per seed against 18
without, and the one-player-out states disappear. With the prior ($r \approx 5.7$, entropy 0.73 instead of 0.01) the
learners never defect: CC 60 %, NN 34 %. The wall layout `zone_pd` defects in every mode. With a fixed norm the
exit rate no longer falls steadily with age (0.012, 0.006, 0.003, then 0.010 per update). With the prior it still
does, because the early episodes are the transient before CC or NN is found.

**The switching goes round in one direction.** A gradient system, which is what one learner with a frozen opponent
is, satisfies detailed balance. Then the stationary flux between any two groups of states is the same both ways,
however the states are lumped: $\pi_i P_{ij}(\tau) = \pi_j P_{ji}(\tau)$ for the observed labels at any lag. A net
current between behaviours therefore shows that the *joint* learning field has a non-gradient (rotational) part.
""")

code(r"""
fixed = nlab['zone_pd_d1', 'fixed']
eps_fixed = episodes(fixed).dropna(subset=['next'])
print('fixed norm, zone_pd_d1: most common switches')
display(eps_fixed.groupby(['state', 'next']).size().sort_values(ascending=False).head(10).to_frame('count').T)
rows, show = [], ['CC', 'CD', 'DC', 'DD', 'mixed']
for lag in [1, 2, 4]:
    r = markov_irreversibility(fixed, lag=lag, after=500)
    rows.append(dict(lag_updates=25 * lag, entropy_production=r['entropy_production'],
                     net_DD_to_CC=r['current'].loc['DD', 'CC'], net_CC_to_mixed=r['current'].loc['CC', 'mixed'],
                     net_mixed_to_DD=r['current'].loc['mixed', 'DD'], net_DC_to_DD=r['current'].loc['DC', 'DD']))
    if lag == 1:
        cur = r['current'].loc[show, show]
display(pd.DataFrame(rows).round(4))
print('net current pi_i P_ij - pi_j P_ji (x 1000, lag 25 updates):')
display((1000 * cur).round(2))
for name, mode in [('zone_pd_d1', 'decay'), ('zone_pd', 'fixed')]:
    r = markov_irreversibility(nlab[name, mode], lag=1, after=500)
    print(f'{name}, {mode}: entropy production {r["entropy_production"]:.2e}')
""")

md(r"""
**Reading.** With a fixed norm, the interior layout circulates: CC → mixed, DC or CD → DD → CC. Defection builds up
through lopsided states and cooperation comes back in one jump. DD is entered from CC directly 10 times and from other
states 26 times; it is left directly to CC 23 times and to other states 10 times. The entropy production is 0.04 per
25 updates and grows with the lag. Under the prior (CC with flickers) and in the wall layout (DD only) it is zero.

How sure is this? Per seed, (DD → CC) − (CC → DD) is positive in 5 of 8 seeds and never negative (mean 1.6,
$t = 2.9$), but the exact sign-flip test gives $p = 0.06$. Single learners on a sphere, which should be reversible,
show entropy production up to 0.01 per step from finite samples and incomplete relaxation. So the cycle is
suggestive, not established. Below, the same analysis on fresh seeds (10–17) with fresh noise, run after this result.
""")

code(r"""
def direct_flows(m, after=1000):
    rows = []
    for s, d in m[m.step >= after].sort_values(['seed', 'step']).groupby('seed'):
        st = d.state.values
        rows.append(dict(seed=s, CC_to_DD=int(sum((a == 'CC') & (b == 'DD') for a, b in zip(st[:-1], st[1:]))),
                         DD_to_CC=int(sum((a == 'DD') & (b == 'CC') for a, b in zip(st[:-1], st[1:])))))
    t = pd.DataFrame(rows)
    t['net'] = t.DD_to_CC - t.CC_to_DD
    return t

conf = label_states(load(norm_path(OUT, 'zone_pd_d1', 'fixed', 'confirmation', E))['metrics'])
rows = []
for split, m in [('discovery', fixed), ('confirmation', conf)]:
    t = direct_flows(m)
    for lag in [1, 2, 4]:
        r = markov_irreversibility(m, lag=lag, after=1000)
        rows.append(dict(split=split, lag_updates=25 * lag, entropy_production=r['entropy_production'],
                         net_DD_to_CC=r['current'].loc['DD', 'CC'], seeds_positive=int((t.net > 0).sum()),
                         seeds_negative=int((t.net < 0).sum()), mean_net=t.net.mean()))
from scipy.stats import binomtest
both = pd.concat([direct_flows(fixed), direct_flows(conf)])
nz = both[both.net != 0]
print(f'pooled: {(nz.net > 0).sum()} of {len(nz)} seeds with a non-zero net favour DD -> CC; '
      f'two-sided sign test p = {binomtest(int((nz.net > 0).sum()), len(nz)).pvalue:.3f}')
pd.DataFrame(rows).round(4)
""")

md(r"""
**Reading.** The cycle replicates on fresh seeds and fresh noise. Entropy production is 0.033 per 25 updates
(0.037 in discovery, measured after update 1000), and the net current from DD to CC is positive at every lag. Per
seed it is weaker: (DD → CC) − (CC → DD) is positive in 5 of 8 fresh seeds and negative in 2. Pooled over 16 seeds, 10
of the 12 seeds with a non-zero net favour the direct DD → CC return (two-sided sign test $p = 0.04$). Notebook 18 §5
adds a mechanism: in these runs DD sits at the edge of stability (player 1's sharpness at DD has 90th percentile 6.63,
against $2/\eta = 6.67$), while CC is flat (median 0.09). The direct return to CC looks like an ejection from the edge
into the flat basin.
""")

md(r'''
## 5. Where the defection cell is decides whether defection can form

`zone_pd` (D on the top wall, $d = 2$) always defects and `zone_pd_d1` (D an interior cell, $d = 1$) mostly
doesn't. Two more layouts separate distance from position: `zone_pd_wall_d1` (D on the wall, $d = 1$) and
`zone_pd_mid_d2` (D an interior cell, $d = 2$). On a wall cell "always up" both reaches D and keeps the player there;
on an interior cell staying on D needs a policy that depends on position ("up, then stop").
''')

code(r'''
layouts = ['zone_pd', 'zone_pd_wall_d1', 'zone_pd_d1', 'zone_pd_mid_d2']
lay = {(name, mode): label_states(load(norm_path(OUT, name, mode, 'discovery', E))['metrics'])
       for name in layouts for mode in ['free', 'decay']}
rows = []
for (name, mode), m in lay.items():
    fin = m[m.step == m.step.max()]
    tf = time_fractions(m, after=1000).mean()
    rows.append(dict(layout=name, D_cell='wall' if name in ('zone_pd', 'zone_pd_wall_d1') else 'interior',
                     mode=mode, time_DD=tf.get('DD', 0), time_CC=tf.get('CC', 0), time_NN=tf.get('NN', 0),
                     final_DD=int((fin.state == 'DD').sum()), final_CC=int((fin.state == 'CC').sum()),
                     final_NN=int((fin.state == 'NN').sum()), seeds=fin.seed.nunique()))
layout_table = pd.DataFrame(rows).sort_values(['mode', 'D_cell'])
layout_table.round(3)
''')

md(r'''
**Reading.** Where D sits decides, not how far it is. The wall layouts end in DD in 32 of 32 runs, with and without
the prior. The interior layouts end in DD in 0 of 32. Without the prior they spend 4–5 % of the time in DD, in
episodes that break; with the prior, none. The canonical payoffs and regrets are the same within each distance
(notebook 16 §1). Notebook 16 asks which property of the regret landscape this is.
''')

md(r'''
## Result

**Checks.** The batched evaluator matches `core` to 2e-16, and Monte Carlo within 2 standard errors.

**Noise without a prior freezes behaviour.** A regret is bounded and weight space is not, so the Witten Laplacian of
a learner's regret has no spectral gap.
* The weight norm follows the pure-noise law $\lVert\theta_t\rVert^2 = \lVert\theta_0\rVert^2 + 2\eta TPt$ in every game
  (59 at update 4000, $T = 10^{-3}$).
* The policies saturate, and conventions freeze with a non-zero regret and no slope. After update 1000 at
  $T = 10^{-3}$ the median slope among profiles with regret above 0.2 is $6\times10^{-17}$. Cooperation in `zone_pd_d1`
  (regret 0.4 for each player) lasts thousands of updates for this reason, not because it is an equilibrium.
* A learner trapped at home against a cooperator never escapes to defection (0 of 24 noisy chains). Noise lowers
  its slope instead.
* Two sharper predictions fail. The switching rate does not fall like $1/r^2$, and the exit rate that falls with age
  is explained by a mixture of fragile and robust states. Most late switches are label flicker at a 50 % threshold.

**Restoring the gap changes behaviour, but only where D is an interior cell.**
* Fixed norm: CC 50 %, DD 33 %, with steady switching that goes round in one direction
  (CC → lopsided → DD → CC; entropy production 0.04 per 25 updates, replicated on fresh seeds at 0.033).
* Prior: CC 60 %, NN 34 %, never DD.
* The wall layout defects in every mode.

**Where D sits decides.** At identical canonical payoffs and regrets, 32 of 32 wall runs end in DD and 0 of 32
interior runs do.

**Answer.** The spectral property that shapes the dynamics is the missing gap. With continuous spectrum down to 0,
noisy learners freeze into whatever convention they reach, including ones with large regret. *Which* convention
that is, and what learners do once the gap is restored, is not decided by the regrets. It is decided by the geometry
of the behaviour regions in weight space (notebook 16).
''')

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, OUT)
print('wrote', OUT, len(cells), 'cells')
