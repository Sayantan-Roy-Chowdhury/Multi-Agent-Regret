"""Builds experiments/16_weight_space_volume.ipynb (cells only; execute with nbconvert afterwards)."""
import nbformat as nbf
from pathlib import Path

OUT = Path('/home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/16_weight_space_volume.ipynb')
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r'''
# 16 · Where defection sits in weight space decides whether noisy learners defect

**Question.** Notebook 15 found that noisy learners in a grid Prisoner's Dilemma defect in some layouts and not in others. Two
layouts can have the same payoffs, the same distance to the defection cell and the same regret for every canonical
behaviour, and still end in opposite outcomes. What property of the regret landscape decides?

**Theory.** With the opponent frozen, noisy learning $\theta \leftarrow \theta + \eta(\nabla J_i - a\theta) + \sqrt{2\eta T}\,\xi$
(weight decay $a$) is Langevin dynamics on $V = -J_i + \tfrac a2\lVert\theta\rVert^2$. Its generator is conjugate to the
Witten Laplacian of $V$, and three of that operator's properties can connect the geometry of the regret landscape to
behaviour. These are tested in turn:

1. **ground state**: the stationary law, density $\propto e^{-V/T}$ (§3, §4, §5b);
2. **low-lying spectrum**: the rates of leaving each behaviour, its principal Dirichlet eigenvalue (§3, §5);
3. **critical points**: by Witten's Morse theory, each exponentially small eigenvalue, i.e. each metastable behaviour,
   belongs to a local minimum of $V$ (§7).

In the ground-state picture, the long-run weight of a behaviour $b$ is
$$p_b \propto \int_{\theta \in b} e^{J_i(\theta)/T}\,d\theta = e^{-F_b/T},\qquad
F_b = -\bar J_b - T\log\mathrm{vol}(b) \;(+\text{curvature terms}).$$
The **energy** term is the return (equivalently the regret) of the behaviour. The **entropy** term is the volume of
the region of weight space that produces it. Singular learning theory refines the second term near a minimum
($\log\mathrm{vol} \approx -\lambda\log(1/T)$, with $\lambda$ the LLC). The low-lying eigenvalues, the rates of switching between
behaviours, carry the same volumes through the Eyring–Kramers prefactor and capacities.

**The manipulation.** Put the defection cell D on a **wall** or in the **interior** of the grid, at the same distance from
home. The regret of each behaviour is unchanged. The volume is not: on a wall cell, "always up" reaches D and keeps the
player there, while on an interior cell staying on D needs a policy that depends on position.

| layout | home | D cell | distance | D on |
|---|---|---|---|---|
| `zone_pd` | (2, 1) | (0, 1) | 2 | wall |
| `zone_pd_wall_d1` | (1, 1) | (0, 1) | 1 | wall |
| `zone_pd_d1` | (2, 1) | (1, 1) | 1 | interior |
| `zone_pd_mid_d2` | (3, 1) | (1, 1) | 2 | interior |

(Player 2 mirrors player 1 in column 3.) Everything else is as in notebook 15.
''')

code(r'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from core import set_style, results_dir, save_figure, PLAYER_COLORS, GREY
from gridpd import *

set_style()
E = settings()
OUT = results_dir('15_grid_pd')                 # shares notebook 15's runs
FIG = results_dir('16_weight_space_volume')
LAYOUTS = ['zone_pd', 'zone_pd_wall_d1', 'zone_pd_d1', 'zone_pd_mid_d2']
WALL = {'zone_pd': 'wall', 'zone_pd_wall_d1': 'wall', 'zone_pd_d1': 'interior', 'zone_pd_mid_d2': 'interior'}

def single_label(df, i=1):
    """Player i's behaviour from its shares: C, D or N if more than half its steps, else mixed."""
    return np.select([df[f'C{i}'] > .5, df[f'D{i}'] > .5, df[f'N{i}'] > .5], ['C', 'D', 'N'], 'mixed')
''')

md(r'''
## 1. Same regrets, different volumes

Within each distance $d$ the wall layout and the interior layout have identical returns and regrets for the canonical
behaviours, "stay home" (C) and "walk straight to D and stay" (D); see the table below. Against a player who stays home,
C has regret 0.4 at $d = 1$ and 0.275 at $d = 2$, and D has regret 0. The volume is measured by sampling weight directions uniformly (two independent random players, $\lVert\theta\rVert$
fixed) and classifying the resulting behaviour. At $\lVert\theta\rVert = 60$ the policies are nearly greedy, so this is the
solid angle of each behaviour's cone at infinity, where noise without a prior carries the weights (notebook 15).
''')

code(r'''
def cone_table():
    rows = []
    for name in LAYOUTS:
        for r in E['cones']['scales']:
            df = pd.read_csv(OUT / 'data' / f'cones_{name}_r{r:g}.csv')
            lab = pd.Series(single_label(df)).value_counts(normalize=True)
            rows.append(dict(layout=name, D_cell=WALL[name], radius=r, n=len(df), C=lab.get('C', 0), D=lab.get('D', 0),
                             N=lab.get('N', 0), mixed=lab.get('mixed', 0), joint_CC=(df.state == 'CC').mean(),
                             joint_DD=(df.state == 'DD').mean()))
    t = pd.DataFrame(rows)
    t['D / C'] = t.D / t.C
    return t

cones = cone_table()
cones.round(4)
''')

code(r'''
canon = pd.concat({name: canonical_payoffs(game(name)).set_index('profile') for name in LAYOUTS}, axis=0)
canon.round(4)
''')

md(r'''
**Reading.** Within each distance the wall and the interior layout have **identical** returns and regrets for every
combination of the canonical policies ("stay" and "walk to D and stay"): their landscapes over behaviours are the
same. Their volumes are not. At $\lVert\theta\rVert = 60$ the D cone holds 14–16 % of random directions when D is on the
wall and 0.5 % when it is interior; the C cone holds 14–15 % in all four layouts. At $\lVert\theta\rVert = 15$ not one of
3000 random interior networks defects (wall: 3–5 %).
''')

md(r'''
## 2. What noisy learners do in each layout

Both players learn from the default initialisation for 4000 updates at $T = 10^{-3}$. "Free" is plain isotropic noise
(notebook 15: the weights drift outwards and behaviour freezes). "Prior" adds weight decay $cT$ with $c = 50$, so each
player's stationary law given the other is $e^{J_i/T}\mathcal N(0, I/c)$. Discovery seeds 0–7, then fresh confirmation
seeds 10–17 run after the discovery result was in.
''')

code(r'''
def layout_runs(split):
    out = {}
    for name in LAYOUTS:
        for mode in ['free', 'decay']:
            path = norm_path(OUT, name, mode, split, E)
            if (path / 'metrics.csv').exists():
                out[name, mode] = label_states(load(path)['metrics'])
    return out

lay = {split: layout_runs(split) for split in ['discovery', 'confirmation']}

def layout_table():
    rows = []
    for split, runs_ in lay.items():
        for (name, mode), m in runs_.items():
            fin = m[m.step == m.step.max()]
            tf = time_fractions(m, after=1000).mean()
            rows.append(dict(split=split, layout=name, D_cell=WALL[name], prior='yes' if mode == 'decay' else 'no',
                             seeds=fin.seed.nunique(), final_DD=int((fin.state == 'DD').sum()),
                             final_CC=int((fin.state == 'CC').sum()), final_NN=int((fin.state == 'NN').sum()),
                             time_DD=tf.get('DD', 0.), time_CC=tf.get('CC', 0.), time_NN=tf.get('NN', 0.)))
    return pd.DataFrame(rows).sort_values(['prior', 'D_cell', 'layout', 'split'])

lt = layout_table()
lt.round(3)
''')

code(r'''
fig, axes = plt.subplots(2, 4, figsize=(18, 6.5), sharex=True)
for c, name in enumerate(LAYOUTS):
    for r, mode in enumerate(['free', 'decay']):
        draw_raster(axes[r, c], lay['discovery'][name, mode],
                    f"{name} (D on {WALL[name]}), {'prior' if mode == 'decay' else 'no prior'}")
handles = [plt.Rectangle((0, 0), 1, 1, color=STATE_COLORS[s]) for s in STATES]
fig.legend(handles, STATES, loc='lower center', ncol=5, frameon=False)
fig.subplots_adjust(bottom=.14)
save_figure(fig, FIG, 'layout_rasters')
plt.show()

agg = lt.groupby(['D_cell', 'prior']).agg(runs=('seeds', 'sum'), final_DD=('final_DD', 'sum'),
                                          mean_time_DD=('time_DD', 'mean'))
agg
''')

md(r'''
**Reading.** The position of D decides, at identical regrets. Wall layouts end in DD in every run, with and without
the prior. Interior layouts never do; without the prior they spend about 4 % of the time in DD, in episodes that
break, and with the prior none. The rows with `split = confirmation` are fresh seeds (10–17) and fresh noise, run with
the prior after the discovery result.
''')

md(r'''
## 3. One learner on a sphere: the ground state, with no free parameters

The cleanest test of the free-energy picture uses one learner, so the dynamics is exactly reversible, on a compact space,
so there is a stationary law. Player 2 is frozen as a stay-home network (an unconditional cooperator, against which
defecting is the best response). Player 1 does Langevin on the sphere $\lVert\theta_1\rVert = 60$ (`norm='sphere'`) from 12
uniformly random directions, for 1200 updates at $T \in \{0.03, 0.1, 0.3\}$. Its stationary law has density $\propto e^{J_1/T}$
on the sphere, so the predicted share of behaviour $b$ is
$$\hat p_b(T) = \frac{\sum_k \mathbb 1[\theta^{(k)} \in b]\, e^{J_1(\theta^{(k)})/T}}{\sum_k e^{J_1(\theta^{(k)})/T}}$$
over 12000 uniform samples $\theta^{(k)}$ of the same sphere (`sphere_cones`). The samples give both factors: the volumes and the
returns. Two layouts with identical returns: `zone_pd_d1` (D interior) and `zone_pd` (D on the wall).
''')

code(r'''
S = E['sphere']
BEHAVIOURS = ['C', 'D', 'N', 'mixed']

def sphere_prediction(name):
    df = pd.read_csv(OUT / 'data' / f'sphere_cones_{name}.csv')
    lab = single_label(df)
    rows = [dict(layout=name, T=np.inf, **{b: (lab == b).mean() for b in BEHAVIOURS}, ess=len(df))]
    for T in S['temperatures']:
        w = np.exp((df.J1 - df.J1.max()) / T)
        w = w / w.sum()
        rows.append(dict(layout=name, T=T, **{b: w[lab == b].sum() for b in BEHAVIOURS}, ess=1 / (w ** 2).sum()))
    return pd.DataFrame(rows)

def sphere_simulation(name, burn_in=200):
    rows = []
    for T in S['temperatures']:
        m = load(OUT / 'runs' / 'sphere' / f'{name}_T{T:g}')['metrics']
        m = m[m.step >= burn_in].copy()
        m['b'] = single_label(m)
        per_chain = m.groupby('seed').b.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=BEHAVIOURS, fill_value=0)
        first = m[m.step < (burn_in + S['steps']) / 2].groupby('seed').b.apply(lambda x: (x == 'D').mean()).mean()
        second = m[m.step >= (burn_in + S['steps']) / 2].groupby('seed').b.apply(lambda x: (x == 'D').mean()).mean()
        rows.append(dict(layout=name, T=T, **per_chain.mean().to_dict(),
                         **{f'se_{b}': per_chain[b].std() / len(per_chain) ** .5 for b in BEHAVIOURS},
                         D_first_half=first, D_second_half=second))
    return pd.DataFrame(rows)

pred = pd.concat([sphere_prediction(n) for n in S['games']], ignore_index=True)
sim = pd.concat([sphere_simulation(n) for n in S['games']], ignore_index=True)
print('prediction (T = inf: volume only)'); display(pred.round(4))
print('simulation (mean over chains after update 200)'); display(sim.round(4))
''')

code(r'''
fig, axes = plt.subplots(1, len(S['games']), figsize=(13, 4.2), sharey=True)
colors = {'C': STATE_COLORS['CC'], 'D': STATE_COLORS['DD'], 'N': STATE_COLORS['NN'], 'mixed': STATE_COLORS['mixed']}
for ax, name in zip(axes, S['games']):
    pr, sm = pred[(pred.layout == name) & np.isfinite(pred['T'])], sim[sim.layout == name]
    for b in ['C', 'D', 'N']:
        ax.plot(pr['T'], pr[b], '-', color=colors[b], label=f'{b}: ground state')
        ax.errorbar(sm['T'], sm[b], yerr=2 * sm[f'se_{b}'], fmt='o', color=colors[b], capsize=3, label=f'{b}: simulation')
        vol = pred[(pred.layout == name) & ~np.isfinite(pred['T'])][b].iloc[0]
        ax.axhline(vol, color=colors[b], ls=':', lw=1)
    ax.set(xscale='log', xlabel='temperature T', title=f'{name} (D on {WALL[name]}); dotted: volume only')
axes[0].set_ylabel('share of time (player 1)')
axes[0].legend(fontsize=7, ncol=2)
save_figure(fig, FIG, 'sphere_ground_state')
plt.show()
''')

md(r'''
**Reading.** The simulation is not at the ground state. With D on the wall the learner defects most of the time
(54–59 % at $T \le 0.1$), but less than the ground state predicts (93–100 %). With D interior it almost never
defects (≤ 1 %), where the ground state predicts 53 % at $T = 0.1$ (and 100 % at $T = 0.03$, from an effective sample
of only 35, so that number is unreliable). 1200 updates on a sphere of radius 60 are far too few to mix:
each update turns $\theta$ by about $\sqrt{2\eta T P}/60$ radians in all, and much less along the few directions that
change behaviour. The shares are set by the rates of entering and leaving each region, the low-lying spectrum.
''')

md(r"""
**Kinetics.** If the stationary law is not reached in 1200 updates, behaviour is set by the rates of entering and leaving
each region, the low-lying spectrum, rather than by the ground state. Below, entry and exit rates come from the
simulation (labels every 10 updates). They are compared with a purely geometric quantity: the probability that **one**
noise step of the learning dynamics, $\sqrt{2\eta T}\,\xi$ projected back to the sphere and with no drift, carries a point of
the region out of it (`survival`, 150 sphere samples per region, 4 kicks each). That probability measures how thick the
region is at the scale of one update.
""")

code(r"""
def sphere_rates(name):
    rows = []
    for T in S['temperatures']:
        m = load(OUT / 'runs' / 'sphere' / f'{name}_T{T:g}')['metrics'].sort_values(['seed', 'step'])
        m['b'] = single_label(m)
        time_in, exits, entries = {}, {}, {}
        for _, g in m.groupby('seed'):
            b = g.b.to_numpy()
            for x, y in zip(b[:-1], b[1:]):
                time_in[x] = time_in.get(x, 0) + S['measure_every']
                if x != y:
                    exits[x] = exits.get(x, 0) + 1
                    entries[y] = entries.get(y, 0) + 1
        total = sum(time_in.values())
        for b in ['C', 'D']:
            rows.append(dict(layout=name, behaviour=b, T=T, updates_in=time_in.get(b, 0), exits=exits.get(b, 0),
                             exit_rate=exits.get(b, 0) / max(time_in.get(b, 0), 1),
                             entry_rate=entries.get(b, 0) / max(total - time_in.get(b, 0), 1)))
    return pd.DataFrame(rows)

rates = pd.concat([sphere_rates(n) for n in S['games']], ignore_index=True)
surv = pd.concat([pd.read_csv(OUT / 'data' / f'sphere_survival_{n}.csv') for n in S['games']], ignore_index=True)
kin = rates.merge(surv[['layout', 'behaviour', 'T', 'exit_probability', 'se']], on=['layout', 'behaviour', 'T'])
kin['D_cell'] = kin.layout.map(WALL)
kin.rename(columns={'exit_probability': 'one_step_exit_geometry'}).round(4)
""")

md(r"""
**Reading.** The rates explain the shares. Interior D is entered about once per $10^4$ updates and left after about
10 updates, at every temperature. Wall D is entered and left at comparable rates ($T = 0.03$: 0.0038 and 0.0025 per
update), which gives a D share near 0.6, as observed. The geometry predicts which region is fragile: one noise step,
with no drift at all, leaves interior D with probability 0.49–0.81, wall D with 0.11–0.31 and C with 0.07–0.26.
Interior D is thinner than one learning step.
""")

md(r'''
## 4. Temperature with the prior fixed: energy against volume

Keep the prior $\mathcal N(0, I/c)$ fixed ($c = 50$) and vary $T$, so the weight decay is $cT$. The return term $J/T$ grows as
$T$ falls and the volume term does not. The free-energy picture therefore predicts that defection returns at low temperature
even when D is an interior cell, while a wall cell is defected to at every temperature where anything is learned.
''')

code(r'''
X = E['prior_scan']
def prior_scan_table():
    rows = []
    for name in X['games']:
        for T in X['temperatures']:
            m = label_states(load(prior_path(OUT, name, T, 'discovery', E))['metrics'])
            fin = m[m.step == m.step.max()]
            tf = time_fractions(m, after=1000).mean()
            rows.append(dict(layout=name, D_cell=WALL[name], T=T, weight_decay=X['precision'] * T,
                             **{f'time_{s}': tf.get(s, 0.) for s in ['DD', 'CC', 'NN', 'mixed']},
                             final_DD=int((fin.state == 'DD').sum()), final_CC=int((fin.state == 'CC').sum()),
                             final_NN=int((fin.state == 'NN').sum()), final_entropy=fin.entropy1.mean()))
    return pd.DataFrame(rows)

ps_ = prior_scan_table()
fig, axes = plt.subplots(1, len(X['games']), figsize=(12, 4), sharey=True)
for ax, name in zip(axes, X['games']):
    d = ps_[ps_.layout == name]
    for s in ['DD', 'CC', 'NN']:
        ax.plot(d['T'], d[f'time_{s}'], 'o-', color=STATE_COLORS[s], label=s)
    ax.set(xscale='log', xlabel='temperature T (prior fixed)', title=f'{name} (D on {WALL[name]})')
axes[0].set_ylabel('share of time after update 1000')
axes[0].legend()
save_figure(fig, FIG, 'prior_scan')
plt.show()
ps_.assign(T=ps_['T'].map('{:g}'.format), weight_decay=ps_.weight_decay.map('{:g}'.format)).round(3)
''')

md(r'''
**Reading.** As predicted, defection returns at low temperature in the interior layout: DD 100 % of the time at
$T = 10^{-4}$, 55 % at $3\times10^{-4}$. Then come cooperation at $10^{-3}$ (CC 60 %, NN 34 %) and disorder at
$3\times10^{-3}$ (NN 100 %, entropy 1.6). The wall layout defects at every temperature up to $10^{-3}$ and then becomes
disordered (NN 98 % at $3\times10^{-3}$). So with D in the interior there is a **cooperative phase** between the
defecting and the disordered one; with D on the wall there is none. §5–§7 and notebook 18 show that this phase is not
the entropic effect predicted above. It comes from the weight decay $cT$ making interior defection sharp, sharper than
the step size can follow.
''')

md(r"""
## 5. Ground state or history? One learner, two starts

If the behaviour of a noisy learner is a property of the Witten ground state, it cannot depend on where the learner
started. Here one learner (player 1) faces a frozen stay-home player 2 with the same prior as in §4, so its dynamics is
exactly reversible with stationary law $e^{J_1/T}\mathcal N(0, I/c)$ (up to the step size). Each condition starts 8 noise
streams from a learner pretrained to stay home (**home**) and 8 from one pretrained to walk to D and stay (**defect**),
then runs 2000 updates. Shares are taken after update 1000. Where both starts agree the shares estimate the ground state.
There, the log-odds of defecting against cooperating split exactly into an energy part and an entropy part:
$$\log\frac{p_D}{p_C} = \underbrace{\frac{\langle J_1\rangle_D - \langle J_1\rangle_C}{T}}_{\text{energy}}
+ \underbrace{\mathrm{KL}(q_C\Vert\pi_0) - \mathrm{KL}(q_D\Vert\pi_0)}_{\text{entropy } \Delta S},$$
where $q_b$ is the stationary law restricted to behaviour $b$ and $\pi_0$ the prior. $\langle J_1\rangle_b$ is measured, so
$\Delta S$ follows: how much more the weights must be concentrated (fine-tuned) to defect than to cooperate.
""")

code(r"""
CND = E['conditional']
def conditional_runs():
    out = {}
    for name in CND['games']:
        for start in CND['starts']:
            for T in CND['temperatures']:
                path = OUT / 'runs' / 'conditional' / f'{name}_{start}_T{T:g}'
                if (path / 'metrics.csv').exists():
                    m = load(path)['metrics']
                    m['b'] = single_label(m)
                    out[name, start, T] = m
    return out

cond = conditional_runs()

def conditional_table(after=1000):
    rows = []
    for (name, start, T), m in cond.items():
        late = m[m.step >= after]
        share = (late.groupby('seed').b.value_counts(normalize=True).unstack(fill_value=0)
                 .reindex(columns=BEHAVIOURS, fill_value=0))
        J = late.groupby('b').J1.mean()
        m = m.sort_values(['seed', 'step'])
        prev = m.groupby('seed').b.shift()
        switches = ((m.b != prev) & prev.notna()).groupby(m.seed).sum().mean()
        rows.append(dict(layout=name, D_cell=WALL[name], start=start, T=T,
                         **{f'p_{b}': share[b].mean() for b in BEHAVIOURS}, se_D=share['D'].std() / len(share) ** .5,
                         J_in_C=J.get('C', np.nan), J_in_D=J.get('D', np.nan), switches_per_chain=switches))
    return pd.DataFrame(rows).sort_values(['layout', 'T', 'start'])

ct = conditional_table()
ct.round(4)
""")

md(r"""
**Reading.** The two starts agree at every temperature and in both layouts, so the long-run behaviour is a property
of the stationary law of the learning dynamics, not of where the learner started. (At $T \ge 10^{-3}$ the two starts,
driven by the same noise streams, even end on identical trajectories: the prior makes the dynamics contracting, and
the start is forgotten completely.) That law flips with the layout:

| $T$ | D interior | D on the wall |
|---|---|---|
| $10^{-4}$ | D 100 % | D 100 % |
| $3\times10^{-4}$ | D 58 %, C 42 % (about 50 switches per chain) | D 100 % |
| $10^{-3}$ | C 100 % | D 100 % |
| $3\times10^{-3}$ | C 98 % | D 100 % |

Facing an unconditional cooperator, a learner whose D cell is interior **cooperates** at $T \ge 10^{-3}$ from either
start, although defecting would pay 1.0 instead of 0.6 (regret 0.35–0.41). With D on the wall the same learner, with
the same payoffs, prior and noise, defects at every temperature.
""")

code(r"""
fig, axes = plt.subplots(1, len(CND['games']), figsize=(12, 4), sharey=True)
for ax, name in zip(np.atleast_1d(axes), CND['games']):
    for start, mk in [('home', 'o'), ('defect', 's')]:
        d = ct[(ct.layout == name) & (ct.start == start)]
        for b in ['C', 'D', 'N']:
            ax.plot(d['T'], d[f'p_{b}'], mk + ('-' if start == 'home' else '--'), color=colors[b],
                    mfc=colors[b] if start == 'home' else 'white', label=f'{b}, start {start}')
    ax.set(xscale='log', xlabel='temperature T (prior fixed)', title=f'{name} (D on {WALL[name]})')
np.atleast_1d(axes)[0].set_ylabel('share of updates ≥ 1000 (player 1)')
np.atleast_1d(axes)[0].legend(fontsize=7, ncol=2)
save_figure(fig, FIG, 'two_starts')
plt.show()

def decomposition(min_share=0.02):
    pooled = ct.groupby(['layout', 'D_cell', 'T']).agg(p_C=('p_C', 'mean'), p_D=('p_D', 'mean'),
                                                       J_in_C=('J_in_C', 'mean'), J_in_D=('J_in_D', 'mean'),
                                                       start_gap_D=('p_D', lambda x: x.max() - x.min())).reset_index()
    ok = (pooled.p_C > min_share) & (pooled.p_D > min_share)
    pooled['log_odds'] = np.where(ok, np.log(pooled.p_D / pooled.p_C), np.nan)
    pooled['energy'] = np.where(ok, (pooled.J_in_D - pooled.J_in_C) / pooled['T'], np.nan)
    pooled['entropy_dS'] = pooled.log_odds - pooled.energy
    return pooled

decomposition().round(3)
""")

md(r"""
**Reading.** Only $T = 3\times10^{-4}$ in the interior layout has both behaviours. There the energy term is
$(0.92 - 0.62)/T \approx 980$ nats in favour of D, so the entropy term is $\approx -980$ nats. Within D the weights have
to be about 980 nats more concentrated, relative to the prior, than within C. Part of this is the norm: interior
defection needs $\lVert\theta\rVert \approx 7.6$ against about 6 for C, which alone costs $c(7.6^2 - 6^2)/2 \approx 540$
nats of prior.

A caution follows from the same identity. If the stationary law were exactly the continuum ground state
$e^{J/T}\mathcal N(0, I/c)$, then $\partial_\beta \log(p_D/p_C) = \langle J\rangle_D - \langle J\rangle_C \approx 0.3$. The
split would then go from almost all D to almost all C within about ±1 % of this temperature, and landing on a 58 / 42
split at a grid point would be a coincidence. §5b tests this directly.
""")

md(r"""
**Exit rates.** Started inside a behaviour, the learner leaves it at a rate that, once the start is forgotten, is the
principal eigenvalue of the learning generator with the region's boundary absorbing: the Dirichlet eigenvalue of the
Witten Laplacian on that region (Bovier et al.; Le Peutrec & Nectoux). It is small for a deep or wide basin and
large for a thin one. Below: the rate of first exit from C (home start) and from D (defect start), by the censored
maximum-likelihood estimate (exits divided by updates at risk).
""")

code(r"""
def first_exit(name, start, T):
    m = cond[name, start, T].sort_values(['seed', 'step'])
    own = 'C' if start == 'home' else 'D'
    exits, at_risk, times = 0, 0, []
    for _, d in m.groupby('seed'):
        out = d[d.b != own]
        if len(out):
            t = out.step.min()
            exits += 1
            times.append(t)
        else:
            t = d.step.max()
        at_risk += t
    return dict(layout=name, D_cell=WALL[name], start=start, leaves=own, T=T, chains=m.seed.nunique(), exits=exits,
                rate=exits / at_risk if at_risk else np.nan, median_exit=np.median(times) if times else np.nan)

exits = pd.DataFrame([first_exit(*k) for k in cond]).sort_values(['leaves', 'layout', 'T'])
exits.round(5)
""")

md(r"""
**Reading.** The exit rates make the contrast spectral. **From D**, the wall learner never leaves: 0 exits in 16 000
updates at every temperature, so the principal Dirichlet eigenvalue of its D region is below $6\times10^{-5}$ per
update. The interior learner leaves D after a median of 120, 30 and 15 updates at $T = 3\times10^{-4}$, $10^{-3}$ and
$3\times10^{-3}$, an eigenvalue of 0.01–0.07, at least 150 times larger. **From C**, the wall learner always leaves, and
faster at higher temperature (median 270 → 20 updates). The interior learner leaves C at $T \le 3\times10^{-4}$, but
never at $10^{-3}$. There C is the trap and D the fragile region, the reverse of the wall layout.
""")

md(r"""
## 5b. Is the split the continuum ground state, or set by the step size?

Two tests of the interior split at $T = 3\times10^{-4}$:

* **Temperature bracket.** Repeat at $T = 2.7\times10^{-4}$ and $3.3\times10^{-4}$ (±10 %). If the stationary law were the
  continuum one, the Gibbs identity with $\langle J\rangle_D - \langle J\rangle_C \approx 0.29$ moves the log-odds by about
  +108 and −88 nats. The prediction is then almost all D and almost all C.
* **Step size.** Repeat at $T = 3\times10^{-4}$ with $\eta = 0.1$ instead of 0.3, for 3× as many updates (the same diffusion
  time $\eta t$). The continuum law does not depend on $\eta$; the discretisation does. Expanding the stationary law of
  the update $\theta \leftarrow \theta - \eta\nabla V + \sqrt{2\eta T}\,\xi$ to first order in $\eta$ gives
  $$\rho_\eta \propto \exp\!\Big[-\frac{V - \eta\,W}{T}\Big],\qquad W = \tfrac14\lVert\nabla V\rVert^2 - \tfrac T2\,\Delta V,$$
  and $W$ is exactly the potential term of the Witten Laplacian $-T^2\Delta + W$. Integrated over a quadratic basin with
  Hessian $H$, the correction multiplies the basin's weight by $e^{-\eta\,\mathrm{tr}H/4}$: a finite step drains sharp
  basins. Beyond first order, gradient descent cannot settle at all in a basin whose top Hessian eigenvalue exceeds
  $2/\eta$. If sharpness is what keeps the learner out of interior D, the D share should rise at smaller $\eta$.
""")

code(r"""
def split_at(name, start, T, eta=None):
    suffix = '' if eta is None else f'_eta{eta:g}'
    path = OUT / 'runs' / 'conditional' / f'{name}_{start}_T{T:g}{suffix}'
    if not (path / 'metrics.csv').exists():
        return None
    m = load(path)['metrics']
    m['b'] = single_label(m)
    late = m[m.step >= (1000 if eta is None else int(round(1000 * E['learning_rate'] / eta)))]
    share = late.b.value_counts(normalize=True)
    J = late.groupby('b').J1.mean()
    m = m.sort_values(['seed', 'step'])
    prev = m.groupby('seed').b.shift()
    return dict(T=T, eta=eta or E['learning_rate'], start=start, p_C=share.get('C', 0.), p_D=share.get('D', 0.),
                J_in_C=J.get('C', np.nan), J_in_D=J.get('D', np.nan),
                switches_per_chain=((m.b != prev) & prev.notna()).groupby(m.seed).sum().mean())

grid = [(T, None) for T in [1e-4, 2.7e-4, 3e-4, 3.3e-4, 1e-3]] + [(3e-4, 0.1)]
br = pd.DataFrame([r for T, eta in grid for st in CND['starts'] if (r := split_at('zone_pd_d1', st, T, eta))])
ref = br[(br['T'] == 3e-4) & (br.eta == E['learning_rate'])]
lo0 = np.log(ref.p_D.mean() / ref.p_C.mean())
dJ = (ref.J_in_D - ref.J_in_C).mean()
br['gibbs_log_odds_from_3e-4'] = lo0 + dJ * (1 / br['T'] - 1 / 3e-4)
with np.errstate(divide='ignore'):
    br['observed_log_odds'] = np.log(br.p_D / br.p_C)
br.round(3)
""")

md(r"""
**Reading: at $\eta = 0.3$ the split is not the continuum ground state; at $\eta = 0.1$ it is.** Across $T = 2.7$, 3.0
and $3.3\times10^{-4}$ the interior learner defects 54–58 % of the time from both starts, switching about 45–58 times
per chain. The continuum law predicts log-odds of about +108 and −88 at the bracket temperatures; the observed
log-odds stay between 0.17 and 0.35. A Boltzmann balance between two regions whose returns differ by 0.3 cannot be
this flat in $T$.

The step-size test settles it. With $\eta = 0.1$, at the same $T$, prior and diffusion time, the learner defects
**100 % of the time in every chain, from both starts**: the continuum prediction. So the flat split at $\eta = 0.3$ is
a property of the step. Notebook 18 identifies it. At weight decay $0.015$ the defecting minimum has sharpness about
9.5, above $2/0.3$ and below $2/0.1$. Gradient descent with $\eta = 0.3$ cannot settle in it, and it bounces
chaotically between D and the flat C basin with or without noise. That is why a ±10 % change in $T$ does not move
it. The first-order step correction to the ground state (which notebook 18 shows is the Witten potential) is
under 1 nat here. What matters is the instability, $\eta\lambda_{\max} > 2$, which no finite order of that expansion
captures.
""")

md(r'''
## 6. Does the LLC see the difference?

The local learning coefficient measures how fast the volume of near-optimal weights shrinks around one point. At a DD
equilibrium (reached by go-to-D pretraining and then the PD itself at $T = 0$), estimate the LLC of each player's own regret
over its own weights (notebook 11 settings: $n\beta = 100$, $\gamma = 100$), and the most negative own-Hessian eigenvalue of $J_i$.
''')

code(r'''
llc = pd.concat([pd.read_csv(OUT / 'data' / f'llc_dd_{name}.csv') for name in LAYOUTS], ignore_index=True)
llc['D_cell'] = llc.layout.map(WALL)
display(llc.groupby(['layout', 'D_cell']).agg(llc=('llc', 'mean'), llc_sd=('llc', 'std'), regret=('regret', 'mean'),
                                               D_share=('D_share', 'mean'), sharpest=('bottom_eig', 'min'),
                                               norm=('norm', 'mean'), n=('llc', 'size')).round(4))
''')

md(r'''
**Reading. The LLC does see the difference.** At DD, each player's own-regret LLC is 0.001–0.003 with D on the
wall and 0.09–0.16 with D in the interior, 40–100 times larger. The most negative curvature of $J_i$ is $-0.002$ on the
wall and $-0.05$ to $-0.14$ in the interior. The defecting equilibrium in the interior is both sharper and less
degenerate. The set of near-optimal weights around it is much smaller, as the volume picture predicts, and the
LLC, which measures how fast that set shrinks, ranks the layouts correctly.

Two caveats. In `zone_pd_mid_d2`, 5 of 8 players did not reach pure DD at $T = 0$ (regret 0.075, D share 0.50), so
their LLC is measured away from a minimum. And at these norms (about 6 on the wall, 8 in the interior), with no
weight decay, the sharpest curvature, 0.14, is far below the $2/\eta = 6.7$ at which gradient descent becomes
unstable. Whether the sharpness grows to that bound when weight decay pulls the weights in is taken up in notebook 18.
''')

md(r'''
## 7. Control: weight decay without noise

The prior acts in two ways. It penalises large weights (the MAP part), and together with the noise it weighs regions
by volume (the entropic part). Running the same weight decay with no noise ($T = 0$) keeps only the first. Two
versions:

* **One learner** (`critical_decay`): pretrained to walk to D and stay, against the frozen stay-home player 2, with no
  noise and weight decay $a \in \{0.003, \dots, 0.3\}$ for 1500 updates. It climbs $J_1 - \tfrac a2\lVert\theta\rVert^2$,
  so defection survives only if some defecting weights are cheap enough. The largest $a$ at which D is held measures
  how far out in weight space defection lies. The input-bit networks of notebook 17 are included.
* **Both players from scratch** (`map_control`): decay 0.05 (the decay of the $T = 10^{-3}$ prior), $T = 0$.
''')

code(r'''
crit = pd.concat([pd.read_csv(OUT / 'data' / f'critical_decay_{n}.csv') for n in E['critical_decay']['games']],
                 ignore_index=True)
crit['D_cell'] = crit.game.map(lambda n: WALL.get(n, 'interior + bit'))
held = crit.pivot_table(index=['D_cell', 'game'], columns='decay', values='D_final').round(2)
norms = crit.pivot_table(index=['D_cell', 'game'], columns='decay', values='norm_final').round(2)
print('share of steps on D after 1500 noiseless updates, by weight decay (rows: networks):')
display(held)
print('final |theta_1|:')
display(norms)
largest = crit[crit.D_held].groupby('game').decay.max().rename('largest decay holding D')
largest.to_frame()
''')

code(r'''
def map_table():
    rows = []
    for name in E['map_control']['games']:
        m = label_states(load(norm_path(OUT, name, 'decay_only', 'discovery', E))['metrics'])
        fin = m[m.step == m.step.max()]
        rows.append(dict(layout=name, D_cell=WALL[name], **{f'final_{s}': int((fin.state == s).sum()) for s in ['DD', 'CC', 'NN']},
                         time_DD=time_fractions(m, after=1000).mean().get('DD', 0.), final_entropy=fin.entropy1.mean()))
    return pd.DataFrame(rows)

map_table().round(3)
''')

md(r'''
**Reading.** With no noise at all, weight decay separates the layouts by more than a factor of 30. A wall defector holds
D at every decay up to 0.3, at a norm of about 2. An interior defector holds D only at decay 0.003 (norm 5.9) and loses
it from 0.01 upwards; at $d = 2$ even 0.003 is too much. Staying on an interior D cell needs a sharp switch between
two adjacent cells, which a network that sees only coordinates can make only with large weights. **The interior
defection region lies far out in weight space.**

The interior runs are also **not monotone** in $a$: the plain learner ends on C at $a = 0.01$ but on D at 0.03, and the
$d = 2$ learner on D at 0.003 and 0.03 but on C at 0.01 and 0.1. With the opponent frozen and no noise, the learner does
gradient descent on the fixed potential $V = -J_1 + \tfrac a2\lVert\theta\rVert^2$. Gradient *flow* never raises $V$, so
it can only leave a region and return if its steps overshoot. Notebook 18 follows this up. The defecting minimum
does not disappear at $a = 0.01$ or 0.03, since a smaller step holds it. But its sharpness grows with the decay
(2.6, 7.2, 15.3 at $a = 0.003$, 0.01, 0.03) and passes $2/\eta = 6.7$, above which gradient descent with $\eta = 0.3$
cannot settle. The wall's defecting minimum stays 30–40 times flatter (0.07–1.1). Only at $a = 0.1$ is the interior
minimum gone.

So the cooperative phase under the prior is a **weight-decay effect acting on this geometry, through the step size**,
and not the entropic effect §4 set out to test. The noise does three other things. It makes the long-run behaviour
independent of the start (§5). It keeps the weights at the scale $\sqrt{P/c}$ instead of letting the decay shrink them:
in the joint game with no noise the interior players collapse to $\lVert\theta\rVert = 0.4$ and NN, the wall players to DD.
And without a prior it is the only force at all (§2, §3).
''')

md(r'''
## Result

**At identical payoffs and regrets, the position of the defection cell decides whether noisy learners defect**, and
the deciding property is geometric.

| check | what it shows |
|---|---|
| §1 cones at $\lVert\theta\rVert = 60$ | interior D holds 0.5 % of weight directions, wall D 15 %: interior defection is thin |
| §2 learners | wall: DD in every run; interior: never DD with the prior, about 4 % of the time without |
| §3, §5 exit rates | the learner leaves interior D at 0.01–0.07 per update and wall D at below $6\times10^{-5}$: the principal Dirichlet eigenvalues differ more than 150-fold |
| §5b step size | at $T = 3\times10^{-4}$ the interior learner defects 55 % of the time at $\eta = 0.3$ and 100 % at $\eta = 0.1$ |
| §6 LLC at DD | 0.001–0.003 on the wall, 0.09–0.16 in the interior |
| §7 decay, no noise | wall D held up to $a = 0.3$; interior D only to 0.003, and not monotonically |

The free-energy picture this notebook set out to test (entropy, i.e. the volume of the defecting region, against
energy in the Witten ground state) predicts the direction but not the mechanism. With the prior, the interior learner
is not at the continuum ground state at the default step: the ground state says D, the step-0.1 learner finds D, and
the step-0.3 learner does not. Notebook 18 shows why. Under weight decay, interior defection is a minimum of the
regularised regret whose sharpness grows with the decay. Two adjacent decisions, leaving home and staying on D,
compete for the same weights, and the sharpness passes $2/\eta$, the largest curvature gradient descent can settle in.
On the wall it stays 30–40 times flatter.

Limits: one game family (5×5 grid, horizon 8), one network size, and a prior precision $c = 50$. The cones and LLC
are from 3000 samples and 8 players. The sphere simulation did not reach its ground state.
''')

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, OUT)
print('wrote', OUT, len(cells), 'cells')
