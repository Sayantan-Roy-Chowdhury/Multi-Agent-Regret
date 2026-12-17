"""Builds experiments/19_exploitation_sharper_than_mutual_defection.ipynb (cells only; execute with nbconvert)."""
import nbformat as nbf
from pathlib import Path

OUT = Path('/home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/19_exploitation_sharper_than_mutual_defection.ipynb')
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r'''
# 19 · Two learners: exploitation is sharper than mutual defection

**Background (notebook 18).** In the interior grid Prisoner's Dilemma, a learner descending its regularised regret
$V = -J + \tfrac a2\lVert\theta\rVert^2$ with step $\eta$ can stay in a basin only if the basin's sharpness satisfies
$\eta S < 2$. Defecting against a stay-home partner (exploitation) has a sharp basin, $S \approx \kappa a$ with $\kappa$ in
the hundreds. The reason is that "leave home" and "stay on D" are adjacent inputs that need opposite actions.

**Question.** With two learners, which joint behaviours can they hold, and what decides it? Three joint states matter:
* **CC:** both cooperate. Both basins are flat ($S \approx 0.2$).
* **DC:** one-sided exploitation. The exploiter's basin is the one of notebook 18 ($S_{\text{exploit}}$). The sucker
  stays home, which is flat.
* **DD:** mutual defection. Each player's basin has its own sharpness $S_{DD}$.

**Plan.**
1. Check that the cross-player second derivatives can be ignored, so that a joint state is stable for steps
   $(\eta_1, \eta_2)$ exactly when every player has $\eta_i S_i < 2$.
2. Measure $S_{DD}$ against $S_{\text{exploit}}$.
3. Test the resulting stability map on two learners with unequal steps. Every prediction was recorded in
   `parameters.yaml` before its runs (`asym_eta`, `asym_eta2`).
''')

code(r'''
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from core import set_style, results_dir, save_figure, GREY, PLAYER_COLORS
from gridpd import *

set_style()
E = settings()
OUT = results_dir('15_grid_pd')                 # runs live with notebook 15's
FIG = results_dir('19_exploitation_sharper_than_mutual_defection')
G = E['asym_eta']['game']
g = game(G, E)

def outcome(d1, d2):
    return {(True, True): 'both defect', (True, False): 'P1 exploits', (False, True): 'P2 exploits',
            (False, False): 'neither defects'}[(d1 > .5, d2 > .5)]
''')

md(r'''
## 1. The cross-player terms do not matter at DD

Take 10 random DD checkpoints (update ≥ 1000) of notebook 16's two-learner run with the prior ($T = 3\times10^{-4}$,
$a = 0.015$, $\eta = 0.3$). At each, compare:
* each player's own sharpness;
* the largest eigenvalues of the linearised *joint* update $I - \eta J_F$, where $J_F$ is the Jacobian of the
  simultaneous regret-descent field, with the cross-player blocks included.
''')

code(r'''
run = load(prior_path(OUT, G, 3e-4, 'discovery', E))
a_p = run['config']['weight_decay']
m = label_states(run['metrics'])
picks = [(k, j) for k, step in enumerate(run['steps']) for j, s in enumerate(run['config']['seeds'])
         if step >= 1000 and m[(m.step == step) & (m.seed == s)].state.iloc[0] == 'DD']
rng = np.random.default_rng(0)
picks = [picks[i] for i in sorted(rng.choice(len(picks), size=min(10, len(picks)), replace=False))]
rows = []
for k, j in picks:
    th1, th2 = (torch.as_tensor(run['theta'][i][k, j]) for i in range(2))
    S1 = regularised_sharpness(g, th1, th2, a_p, tol=1e-4)
    S2 = regularised_sharpness(g, th2, th1, a_p, tol=1e-4, player=1)
    ev = joint_update_spectrum(g, th1, th2, a_p, (0.3, 0.3), k=2)
    rows.append(dict(step=run['steps'][k], seed=run['config']['seeds'][j], S1=S1, S2=S2,
                     own_radius=max(abs(1 - 0.3 * S1), abs(1 - 0.3 * S2)), joint_top=ev[0].real,
                     joint_top_imag=ev[0].imag, mu=(1 - ev[0].real) / 0.3))
joint = pd.DataFrame(rows)
joint.round(4)
''')

md(r'''
**Reading.** Each player's own sharpness at these points is 4–6, so $|1 - 0.3S| < 1$ for both. The joint update's
leading eigenvalue is real and just above 1. It corresponds to a slightly negative curvature
$\mu = (1 - \text{eigenvalue})/0.3 \approx -0.05$ to $-0.09$. These checkpoints are noisy points slightly off the
minimum. A separate check on three of them found that $\mu$ is exactly one player's *own* most negative Hessian
eigenvalue, with the eigenvector entirely on that player. So the cross-player blocks do not move the spectrum, and
stability at DD is decided player by player.
''')

md(r'''
## 2. Mutual defection is flatter than exploitation

$S_{\text{exploit}}(a)$ comes from notebook 18's stability sweep: one defector against a frozen stay-home partner,
noiseless, small step. $S_{DD}(a)$ comes from the same procedure with both players learning from the DD start (seed 0,
$\eta = 0.05$, flow time 450). Each player's own sharpness is then measured at the end.
''')

code(r'''
X = E['dd_sharpness']
dd = []
for a in X['decays']:
    p = OUT / 'runs' / 'dd_sharpness' / f"{G}_a{a:g}_eta{X['eta']:g}" / 'result.json'
    if p.exists():
        r = json.loads(p.read_text())
        dd.append(dict(a=a, D1=r['D1'], D2=r['D2'], S_DD=(r['S1'] + r['S2']) / 2, S1=r['S1'], S2=r['S2']))
dd = pd.DataFrame(dd)
sm = pd.concat([pd.read_csv(OUT / 'runs' / 'stability' / t / 'metrics.csv')   # notebook 18's sweeps, seed 0
                for t in [f'{G}_eta0.1', f'{G}_eta0.05_a0.015_0.02_0.025', f'{G}_eta0.05_a0.04_0.05_0.06_0.08']
                if (OUT / 'runs' / 'stability' / t / 'metrics.csv').exists()])
fin = sm.sort_values('step').groupby('decay').tail(1)
ex = fin[['decay', 'sharpness', 'D1']].rename(columns={'decay': 'a', 'sharpness': 'S_exploit', 'D1': 'D_exploit'})
ex.loc[ex.D_exploit <= .5, 'S_exploit'] = np.nan                                    # no defecting minimum left
smap = dd.merge(ex, on='a', how='outer').sort_values('a')
smap['ratio'] = smap.S_exploit / smap.S_DD
smap.round(3)
''')

md(r'''
**Reading.** Up to $a = 0.02$ mutual defection has a minimum, and it is 1.6–2 times flatter than exploitation at the
same decay: $S_{DD} = 1.6$, 4.1, 5.3 and 6.0 against $S_{\text{exploit}} = 2.6$, 7.2, 9.8 and 12.0. Between $a = 0.02$
and 0.025 the mutual-defection minimum disappears. At $a = 0.025$ the symmetric pair splits: one player keeps
defecting (D 0.80, $S = 9.5$) and the other retreats (D 0.30, $S = 0.5$); the $S_{DD}$ column there averages two
different players. At $a = 0.03$ and 0.04 both players retreat to the same symmetric point, where each stands on D
only 28 % of the time, and that point is flat ($S = 1.7$ and 1.5). Exploitation keeps its minimum
up to $a = 0.04$. So for $0.025 \le a < 0.045$ each player's regularised regret has a minimum at one-sided defection
and none at mutual defection, and from $a = 0.03$ there is also a flat symmetric minimum of partial defection. §6 shows
that this third minimum decides what learners starting from scratch do.
''')

md(r'''
**Why.** The payoffs (scaled to [0, 1]) that hold the two defecting decisions in place are smaller against a defector:

| decision | against a stay-home partner | against a defector |
|---|---|---|
| leave home for D | $T - R = 0.4$ per step | $P - S = 0.2$ |
| stay on D rather than step off it | $T - 0 = 1$ | $P - 0 = 0.2$ |

Scaling every payoff by $k$ scales the payoff part of $V$ by $k$, so $S(k, a) = k\,S(1, a/k)$. Because the sharpness
grows sublinearly in the decay (log-log slope 0.7–0.85 for exploitation), smaller stakes give a flatter minimum. This
gives the direction only. No single factor $k$ maps the exploitation curve onto the mutual-defection curve at every
decay: the two minima sit at different inputs (the partner stands on another cell), and the two decisions lose
different fractions of their stakes.
''')

code(r'''
fig, ax = plt.subplots(figsize=(6.4, 4.2))
s1 = smap.dropna(subset=['S_exploit'])
s2 = smap.dropna(subset=['S_DD'])
ax.plot(s1.a, s1.S_exploit, 'o-', color=PLAYER_COLORS[0], lw=2, ms=6, label='exploitation (D against stay-home)')
ax.plot(s2.a, s2.S_DD, 's-', color=PLAYER_COLORS[1], lw=2, ms=6, label='mutual defection (DD)')
for eta, ls in [(0.1, ':'), (0.3, '--'), (0.6, '-.')]:
    ax.axhline(2 / eta, color=GREY, lw=1, ls=ls)
    ax.text(smap.a.max() * 1.02, 2 / eta, f'2/η, η = {eta:g}', va='center', fontsize=8, color=GREY)
ax.set_xlabel('weight decay a')
ax.set_ylabel('sharpness S of the defecting minimum')
ax.set_ylim(0, 22)
ax.legend(frameon=False, fontsize=8, loc='upper left')
fig.tight_layout()
save_figure(fig, FIG, 'two_sharpnesses')
plt.show()
''')

md(r'''
## 3. First test: unequal steps from DD, using the exploitation sharpness

The first prediction (`asym_eta`) assumed every defecting basin had $S = 7.2$ at $a = 0.01$, the exploitation value. It
expected the $\eta = 0.3$ player to be thrown out of DD. The outcomes:
''')

code(r'''
def asym_outcomes(spec):
    rows = []
    for a, etas, start in spec:
        path = asym_eta_path(OUT, G, etas, a, 0.0, start)
        if not (path / 'metrics.csv').exists():
            continue
        m = load(path)['metrics']
        fin = m[m.step == m.step.max()]
        counts = pd.Series([outcome(r.D1, r.D2) for r in fin.itertuples()]).value_counts()
        rows.append(dict(start=start, decay=a, eta1=etas[0], eta2=etas[1], end_D1=fin.D1.mean(), end_D2=fin.D2.mean(),
                         **{k: int(counts.get(k, 0)) for k in ['both defect', 'P1 exploits', 'P2 exploits', 'neither defects']}))
    return pd.DataFrame(rows)

A1 = E['asym_eta']
asym_outcomes([(a, tuple(e), 'DD') for a in A1['decays'] for e in A1['etas']]).round(3)
''')

md(r'''
**Reading.** At $a = 0.01$, wherever the $\eta = 0.3$ player was predicted to leave DD, both players kept defecting
in every seed. That part of the prediction failed, and §2 is the reason: at DD the basin's sharpness is 4.1, not 7.2,
and $0.3 \times 4.1 = 1.2 < 2$. At $a = 0.003$ all four step pairs kept both players defecting in 8 of 8 seeds, as
predicted: nothing is past the edge there. Every pair ends at the same point at a given decay (D 0.90 each at
$a = 0.01$, 0.97 at 0.003), the DD minimum of §2.
''')

md(r'''
## 4. The stability map, tested

With both sharpnesses at $a = 0.01$ ($2/S_{DD} = 0.49$, $2/S_{\text{exploit}} = 0.28$), these predictions were recorded
before the runs (`asym_eta2`). Each must hold in at least 6 of 8 seeds:

| start | steps $(\eta_1, \eta_2)$ | prediction |
|---|---|---|
| DD | (0.1, 0.6) | player 2 is thrown out of DD; player 1 can hold exploitation: **player 1 exploits** |
| DD | (0.6, 0.1) | mirror image: **player 2 exploits** |
| DD | (0.6, 0.6) | neither defects |
| DD | (0.3, 0.6) | neither defects (player 1's exploitation is past the edge: $0.3 \times 7.2 = 2.2$) |
| DC | (0.3, 0.3) | the exploiter stops defecting; the pair ends cooperating |
| DC | (0.1, 0.1) | player 1 keeps defecting |
''')

code(r'''
A2 = E['asym_eta2']
asym2 = asym_outcomes([(A2['decay'], tuple(e), start) for e, start in A2['runs']])
asym2.round(3)
''')

code(r'''
spec = [(A2['decay'], tuple(e), start) for e, start in A2['runs']]
spec = [s for s in spec if (asym_eta_path(OUT, G, s[1], s[0], 0.0, s[2]) / 'metrics.csv').exists()]
if spec:
    fig, axes = plt.subplots(1, len(spec), figsize=(3.1 * len(spec), 3.4), sharey=True, squeeze=False)
    for ax, (a, etas, start) in zip(axes[0], spec):
        m = load(asym_eta_path(OUT, G, etas, a, 0.0, start))['metrics']
        for i, col in enumerate(['D1', 'D2']):
            piv = m.pivot_table(index='step', columns='seed', values=col)
            ax.plot(piv.index, piv.values, color=PLAYER_COLORS[i], lw=0.7, alpha=0.35)
            ax.plot(piv.index, piv.mean(1), color=PLAYER_COLORS[i], lw=2, label=f'player {i + 1}, η = {etas[i]:g}')
        ax.set_title(f'{start} start, η = ({etas[0]:g}, {etas[1]:g})', fontsize=9)
        ax.set_xlabel('update')
        ax.set_ylim(-0.03, 1.03)
        ax.legend(frameon=False, fontsize=7, loc='center right')
    axes[0, 0].set_ylabel('D share')
    fig.tight_layout()
    save_figure(fig, FIG, 'stability_map_runs')
    plt.show()
''')

md(r'''
**The sharpness the players actually reached.** Each player's own sharpness $S_i$ (decay $a = 0.01$) at the end of
every run, multiplied by its step: a player can stay where it is only if $\eta_i S_i < 2$. Medians over the 8 seeds,
the largest $\eta_i S_i$ of any player in any seed, and then every seed of the three runs with a step of 0.6 for
player 2.
''')

code(r'''
rows = []
for e, start in A2['runs']:
    etas = tuple(e)
    path = asym_eta_path(OUT, G, etas, A2['decay'], 0.0, start)
    if not (path / 'metrics.csv').exists():
        continue
    run = load(path)
    k = len(run['steps']) - 1
    for j, s in enumerate(run['config']['seeds']):
        th1, th2 = (torch.as_tensor(run['theta'][i][k, j]) for i in range(2))
        mb = measure_batch(g, g.policy(th1[None], 0), g.policy(th2[None], 1))
        S1 = regularised_sharpness(g, th1, th2, A2['decay'], tol=1e-4)
        S2 = regularised_sharpness(g, th2, th1, A2['decay'], tol=1e-4, player=1)
        rows.append(dict(start=start, eta1=etas[0], eta2=etas[1], seed=s, D1=mb['D1'][0], D2=mb['D2'][0],
                         S1=S1, S2=S2, eta1_S1=etas[0] * S1, eta2_S2=etas[1] * S2))
reach = pd.DataFrame(rows)
reach['max_eta_S'] = reach[['eta1_S1', 'eta2_S2']].max(axis=1)
display(reach.groupby(['start', 'eta1', 'eta2'], sort=False).agg(
    D1=('D1', 'median'), D2=('D2', 'median'), S1=('S1', 'median'), S2=('S2', 'median'),
    eta1_S1=('eta1_S1', 'median'), eta2_S2=('eta2_S2', 'median'), max_eta_S=('max_eta_S', 'max')).round(3))
reach[reach.eta2 == 0.6].drop(columns='max_eta_S').round(3)
''')

md(r'''
The same numbers per player: every player of every seed, grouped by its D share at the end and by its own step.
''')

code(r'''
players = pd.concat([reach.assign(player=1, eta=reach.eta1, D=reach.D1, S=reach.S1),
                     reach.assign(player=2, eta=reach.eta2, D=reach.D2, S=reach.S2)], ignore_index=True)
players['eta_S'] = players.eta * players.S
players['end'] = pd.cut(players.D, [-0.01, 0.5, 0.75, 1.0], labels=['D <= 0.5', '0.5 < D <= 0.75', 'D > 0.75'])
players.groupby(['end', 'eta'], observed=True).eta_S.describe()[['count', 'min', '50%', 'max']].round(2)
''')

md(r'''
**Reading.** One prediction of six held: (0.1, 0.1) from DC, where nobody is near the edge. The bound itself held
(last table). Every player that ends clearly defecting (D > 0.75) has $\eta S \le 0.6$ with a step of 0.1 and
$\eta S \le 1.77$ with a step of 0.3. With a step of 0.6 its $\eta S$ is 1.4–2.6, median 2.1: these players sit at
the edge and oscillate about it. The predictions failed because they compared $2/\eta$ with the sharpness of a
minimum, 4.1 for DD and 7.2 for exploiting a stay-home partner, while the players reached flatter points:

* **At DD the $\eta = 0.6$ player keeps defecting at the edge.** From (0.1, 0.6) and (0.6, 0.1) the large-step player
  ends with D 0.90, like its partner, in 7 of 8 seeds. In (0.1, 0.6) its sharpness is 3.2–3.6 (seeds above) instead
  of the minimum's 4.1, so $\eta S \approx 2$. It has moved along the defecting valley to where the valley is flat
  enough for its step, without giving up defection: the self-stabilisation that notebook 18 (§3) met at $a = 0.03$.
* **The partner's drift flattens exploitation.** From DC at (0.3, 0.3) the exploiter keeps defecting in 8 of 8 seeds
  (D 0.94) with $S = 5.9$ instead of 7.2, so $0.3 \times 5.9 = 1.77 < 2$. The stay-home partner has drifted to D 0.33,
  and against that partner the exploitation minimum is flatter. The same happens from DD at (0.3, 0.6): in the 3
  seeds where player 1 exploits, its $S$ is 4.4–5.5 against a partner at D 0.34–0.37.
* **With a step of 0.6 against 0.3 or 0.6, the outcome depends on the seed.** (0.6, 0.6) and (0.3, 0.6) end spread
  over all four outcomes. Most players end at points their step can hold: flat cooperation, or DD at a flatter point
  (seed 2 of (0.6, 0.6), $S \approx 2.4$). Four end past the edge ($\eta S$ 2.3–4.5) at partial defection (D
  0.35–0.69), so those runs had not settled.
''')

md(r'''
## 5. Noisy learners: a larger step and unequal steps

The same question with Langevin noise and the prior of notebook 16 ($c = 50$, $T = 3\times10^{-4}$, so $a = 0.015$),
both players learning from scratch. At this decay exploitation has $S \approx 9.5$ ($2/S = 0.21$), and the players' own
sharpness at DD checkpoints of the $\eta = 0.3$ run is 4.2–5.8 ($2/S = 0.34$–$0.48$). Notebook 18 ran this game at
$\eta = 0.3$ (DD 55.5 % of the time) and $\eta = 0.1$ (DD 78.8 %). Two new runs, with predictions recorded before them
(`prior_steps`):

* $(\eta_1, \eta_2) = (0.6, 0.6)$: nobody can hold D in any state. DD below 10 % of the time after the first quarter,
  and each player has D > 0.5 less than 15 % of the time.
* $(0.15, 0.6)$: player 1 can hold D in every state, player 2 in none. After the first quarter player 1 has D > 0.5
  more than 70 % of the time and player 2 less than 15 %; DD below 10 %.
''')

code(r'''
def noisy_summary(path, label, after_frac=0.25):
    if not (path / 'metrics.csv').exists():
        return None
    run = load(path)
    m = label_states(run['metrics'])
    late = m[m.step >= m.step.max() * after_frac]
    tf = late.state.value_counts(normalize=True)
    eta = run['config']['eta']
    eta = tuple(eta) if isinstance(eta, (list, tuple)) else (eta, eta)
    return dict(run=label, eta1=eta[0], eta2=eta[1], D1_time=(late.D1 > .5).mean(), D2_time=(late.D2 > .5).mean(),
                C1_time=(late.C1 > .5).mean(), C2_time=(late.C2 > .5).mean(),
                DD=tf.get('DD', 0.), CC=tf.get('CC', 0.), DC=tf.get('DC', 0.), CD=tf.get('CD', 0.),
                **{'P1 D, P2 out': tf.get('P2 out, P1 D', 0.), 'P2 D, P1 out': tf.get('P1 out, P2 D', 0.)},
                mixed=tf.get('mixed', 0.))

T0 = E['prior_steps']['temperature']
rows = [noisy_summary(prior_path(OUT, G, T0, 'discovery', E), 'notebook 16')]
rows += [noisy_summary(prior_eta_path(OUT, G, T0, 0.1, 'discovery'), 'notebook 18')]
rows += [noisy_summary(prior_steps_path(OUT, G, T0, tuple(e), 'discovery'), 'prior_steps') for e in E['prior_steps']['runs']]
noisy = pd.DataFrame([r for r in rows if r])
noisy.round(3)
''')

code(r'''
show = [(prior_path(OUT, G, T0, 'discovery', E), (0.3, 0.3))] + \
       [(prior_steps_path(OUT, G, T0, tuple(e), 'discovery'), tuple(e)) for e in E['prior_steps']['runs']]
show = [(p, e) for p, e in show if (p / 'metrics.csv').exists()]
if show:
    fig, axes = plt.subplots(1, len(show), figsize=(3.3 * len(show), 3.4), sharey=True, squeeze=False)
    for ax, (path, etas) in zip(axes[0], show):
        m = load(path)['metrics']
        for i, col in enumerate(['D1', 'D2']):
            piv = m.pivot_table(index='step', columns='seed', values=col)
            sm = piv.rolling(9, center=True, min_periods=1).mean()
            ax.plot(sm.index, sm.mean(1), color=PLAYER_COLORS[i], lw=2, label=f'player {i + 1}, η = {etas[i]:g}')
            ax.fill_between(sm.index, sm.quantile(.25, axis=1), sm.quantile(.75, axis=1), color=PLAYER_COLORS[i],
                            alpha=0.15, lw=0)
        ax.set_title(f'η = ({etas[0]:g}, {etas[1]:g})', fontsize=9)
        ax.set_xlabel('update')
        ax.set_ylim(-0.03, 1.03)
        ax.legend(frameon=False, fontsize=7, loc='center right')
    axes[0, 0].set_ylabel('D share (mean over 8 seeds, IQR band)')
    fig.tight_layout()
    save_figure(fig, FIG, 'noisy_steps')
    plt.show()
''')

md(r'''
**The sharpness the noisy players reached.** Each player's own sharpness (decay $a = cT = 0.015$) at every
checkpoint of the last quarter of each run, with the joint behaviour at that checkpoint, as $\eta_i S_i$.
''')

code(r'''
rows = []
for e in E['prior_steps']['runs']:
    etas = tuple(e)
    path = prior_steps_path(OUT, G, T0, etas, 'discovery')
    if not (path / 'metrics.csv').exists():
        continue
    run = load(path)
    a_r = run['config']['weight_decay']
    for k, step in enumerate(run['steps']):
        if step < 0.75 * run['steps'][-1]:
            continue
        for j, s in enumerate(run['config']['seeds']):
            th1, th2 = (torch.as_tensor(run['theta'][i][k, j]) for i in range(2))
            mb = measure_batch(g, g.policy(th1[None], 0), g.policy(th2[None], 1))
            state = behaviour_state({key: mb[key][0] for key in ('C1', 'D1', 'N1', 'C2', 'D2', 'N2')})
            S1 = regularised_sharpness(g, th1, th2, a_r, tol=1e-4)
            S2 = regularised_sharpness(g, th2, th1, a_r, tol=1e-4, player=1)
            rows.append(dict(eta1=etas[0], eta2=etas[1], step=step, seed=s, state=state, D1=mb['D1'][0],
                             D2=mb['D2'][0], S1=S1, S2=S2, eta1_S1=etas[0] * S1, eta2_S2=etas[1] * S2))
late_S = pd.DataFrame(rows)
late_S.groupby(['eta1', 'eta2', 'state']).agg(
    checkpoints=('S1', 'size'), D1=('D1', 'median'), D2=('D2', 'median'), S1=('S1', 'median'), S2=('S2', 'median'),
    eta1_S1=('eta1_S1', 'median'), eta2_S2=('eta2_S2', 'median'), eta2_S2_max=('eta2_S2', 'max')).round(3)
''')

md(r'''
How long a player keeps D > 0.5 once it gets there: every such spell after the first quarter, as the number of
consecutive log points times the log interval (25 updates at $\eta = 0.3$, 12 at (0.6, 0.6), 50 at (0.15, 0.6)).
''')

code(r'''
rows = []
for path in [prior_path(OUT, G, T0, 'discovery', E)] + \
        [prior_steps_path(OUT, G, T0, tuple(e), 'discovery') for e in E['prior_steps']['runs']]:
    if not (path / 'metrics.csv').exists():
        continue
    run = load(path)
    m = run['metrics']
    eta = run['config']['eta']
    eta = tuple(eta) if isinstance(eta, (list, tuple)) else (eta, eta)
    late = m[m.step >= m.step.max() * 0.25].sort_values(['seed', 'step'])
    dt = int(np.diff(np.sort(late.step.unique()))[0])
    for i, col in enumerate(['D1', 'D2']):
        lens = []
        for s, d in late.groupby('seed'):
            edges = np.diff(np.r_[0, (d[col].values > .5).astype(int), 0])
            lens += list((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) * dt)
        lens = np.array(lens)
        rows.append(dict(eta1=eta[0], eta2=eta[1], player=i + 1, log_every=dt, spells=len(lens),
                         median=np.median(lens), q90=np.quantile(lens, .9), longest=lens.max(),
                         time_share=(late[col] > .5).mean()))
pd.DataFrame(rows).round(3)
''')

md(r'''
**Reading.** The bound held again, and again the predictions failed on the sharpness the players reached.

* **(0.6, 0.6): nobody holds D, but the players keep passing through it.** DD fills 2.2 % of the time (prediction:
  below 10 %, held). Each player has D > 0.5 for 18–21 % of the time (prediction: below 15 %, failed narrowly), but
  in brief spells: median 12 updates, the longest 72, against a median of 225–275 updates at $\eta = 0.3$. The
  one-sided states caught at checkpoints are passes, not stays: the defector there has D 0.55–0.56 and
  $\eta S \approx 4$, twice the edge.
* **(0.15, 0.6): player 2 holds DD at the edge.** Player 1 defects 98.5 % of the time (prediction: above 70 %, held).
  But player 2 defects 99.0 % of the time (prediction: below 15 %), and DD fills 97.8 % (prediction: below 10 %). At
  the 40 DD checkpoints of the last quarter, player 2's sharpness is 3.06 (median), so $\eta_2 S_2 = 1.84$ (largest
  2.50), against 5.3 at the noiseless DD minimum (§2). Player 2 gives up a little defection for it: D 0.79 against
  player 1's 0.87. As in §4, the large-step player found a flatter point inside the defecting region instead of
  leaving it.
''')

md(r'''
## 6. Where only exploitation has a minimum, the Prisoner's Dilemma plays like chicken

§2 shows that the mutual-defection minimum disappears at a smaller decay than the exploitation minimum (seed 0, no
noise):
* mutual defection has a minimum up to $a = 0.02$ (D share 0.76, $S = 6.0$) and none from $a = 0.025$;
* exploitation has one up to $a = 0.04$ ($S = 17.1$) and none at $a = 0.05$.

From the DD start at $a = 0.025$ the symmetric pair splits: one player keeps defecting (D 0.80, $S = 9.5$) and the
other retreats (D 0.30). At $a = 0.03$ both retreat.

So for $0.025 \le a < 0.045$ each player's regularised regret has a minimum at one-sided defection and none at mutual
defection. If both learners can hold exploitation ($\eta S_{\text{exploit}} < 2$), each should defect only while the
other does not. That is the structure of a game of chicken, not of a Prisoner's Dilemma.

**Test.** Both learners start from scratch, with Langevin noise and prior precision $c$, so the decay is
$a = cT = 0.03$, and step $\eta = 0.1$, where $\eta S_{\text{exploit}} = 0.1 \times 15.3 = 1.5 < 2$. Two runs:
* $T = 3\times10^{-4}$ with $c = 100$;
* $T = 10^{-3}$ with $c = 30$.

The control is notebook 18's run with $c = 50$, $T = 3\times10^{-4}$ and $\eta = 0.1$, so $a = 0.015$, where mutual
defection has a minimum ($S = 5.3$). There both players defected 78.8 % of the time after the first quarter, and all
8 seeds ended in DD.

**Predictions** (recorded in `parameters.yaml`, `morse_chicken`, before the runs), for each run after the first quarter,
where a player "defects" when its D share is above 0.5:
1. both players defect less than 10 % of the time;
2. exactly one player defects at least 25 % of the time, and at least 3 times as often as both;
3. at the end, at least 5 of 8 seeds have exactly one defector (control: 0 of 8).
''')

code(r'''
MC = E['morse_chicken']
runs6 = [('control: c = 50, T = 3e-4, a = 0.015', prior_eta_path(OUT, G, 3e-4, 0.1, 'discovery'))]
runs6 += [(f'c = {c:g}, T = {T:g}, a = {c * T:g}', prior_c_path(OUT, MC['game'], T, c, (eta, eta), 'discovery'))
          for T, c, eta in MC['runs']]
runs6 = [(label, path) for label, path in runs6 if (path / 'metrics.csv').exists()]
met6 = {label: load(path)['metrics'] for label, path in runs6}

def joint_defection(m, after_frac=0.25):
    """Time shares (after the first quarter) of each joint outcome, a player defecting when its D share is above 0.5,
    and the outcome at the last logged step, counted over seeds."""
    late = m[m.step >= m.step.max() * after_frac]
    d1, d2 = late.D1 > .5, late.D2 > .5
    fin = m[m.step == m.step.max()]
    f1, f2 = fin.D1 > .5, fin.D2 > .5
    return dict(both=(d1 & d2).mean(), exactly_one=(d1 ^ d2).mean(), neither=(~d1 & ~d2).mean(),
                P1_only=(d1 & ~d2).mean(), P2_only=(~d1 & d2).mean(),
                end_one_defector=int((f1 ^ f2).sum()), end_both=int((f1 & f2).sum()), end_neither=int((~f1 & ~f2).sum()))

chick = pd.DataFrame([dict(run=label, **joint_defection(m)) for label, m in met6.items()]).set_index('run')
chick.round(3)
''')

code(r'''
test = chick.drop(index=[r for r in chick.index if r.startswith('control')])
pd.DataFrame({'1: both < 10 %': test.both < 0.10,
              '2: exactly one >= 25 % and >= 3 x both': (test.exactly_one >= 0.25) & (test.exactly_one >= 3 * test.both),
              '3: >= 5 of 8 seeds end with one defector': test.end_one_defector >= 5})
''')

md(r'''
**Who defects?** The game is symmetric, so a chicken-like outcome needs the symmetry to break: in each seed one player
should become the defector. The table gives, per seed and after the first quarter, the time share in which each player
is the only defector, and how often the role of sole defector passes from one player to the other.
''')

code(r'''
def roles(m, after_frac=0.25):
    late = m[m.step >= m.step.max() * after_frac].sort_values(['seed', 'step'])
    rows = []
    for s, d in late.groupby('seed'):
        d1, d2 = d.D1.to_numpy() > .5, d.D2.to_numpy() > .5
        sole = np.where(d1 & ~d2, 1, np.where(~d1 & d2, 2, 0))      # the only defector; 0 if none or both
        r = sole[sole > 0]
        rows.append(dict(seed=s, P1_only=(sole == 1).mean(), P2_only=(sole == 2).mean(), both=(d1 & d2).mean(),
                         neither=(~d1 & ~d2).mean(), role_swaps=int((r[1:] != r[:-1]).sum())))
    return pd.DataFrame(rows).set_index('seed')

for label, m in met6.items():
    if not label.startswith('control'):
        print(label)
        display(roles(m).round(2))
''')

code(r'''
from matplotlib.colors import LinearSegmentedColormap
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#f5f9fe', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
fig, axes = plt.subplots(1, len(chick), figsize=(3.2 * len(chick), 3.3), squeeze=False)
for ax, (label, r) in zip(axes[0], chick.iterrows()):
    M = np.array([[r.both, r.P1_only], [r.P2_only, r.neither]])
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f'{100 * v:.0f} %', ha='center', va='center', fontsize=11,
                color='white' if v > 0.55 else '#1a1a1a')
    ax.set_xticks([0, 1], ['P2 defects', 'P2 does not'])
    ax.set_yticks([0, 1], ['P1 defects', 'P1 does not'])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(label, fontsize=9)
fig.suptitle('time share of each joint outcome, after the first quarter', fontsize=10)
fig.tight_layout()
save_figure(fig, FIG, 'chicken_outcomes')
plt.show()
''')

code(r'''
show6 = [(label, m) for label, m in met6.items()]
if show6:
    fig, axes = plt.subplots(1, len(show6), figsize=(4.4 * len(show6), 3.2), sharey=True, squeeze=False)
    for ax, (label, m) in zip(axes[0], show6):
        draw_raster(ax, label_states(m), label)
        ax.title.set_fontsize(9)
    seen = set().union(*(set(label_states(m).state) for _, m in show6))
    entries = {}                                   # one legend entry per colour (CD and DC share one)
    for s in STATES:
        if s in seen:
            entries.setdefault(STATE_COLORS[s], []).append(s)
    axes[0, -1].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in entries], [' / '.join(v) for v in entries.values()],
                       loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    save_figure(fig, FIG, 'chicken_rasters')
    plt.show()
''')

md(r'''
**What the learners do instead.** The final policies of each run, evaluated exactly: each player's probability of
standing on its D cell after each of the 8 moves (mean over seeds), its return $J$ and regret $R$ (in units of the
payoff range), and its weight norm. Below, the final D share of each player in each seed.
''')

code(r'''
rows, ends = [], {}
for label, path in runs6:
    run = load(path)
    k = len(run['steps']) - 1
    th1, th2 = (torch.as_tensor(run['theta'][i][k]) for i in range(2))
    with torch.no_grad():
        occ = g.occupancy(g.policy(th1, 0), g.policy(th2, 1))
    fin = run['metrics'][run['metrics'].step == run['metrics'].step.max()].sort_values('seed')
    ends[label] = fin.set_index('seed')[['D1', 'D2']]
    for i in range(2):
        lab = torch.as_tensor(g.label[i][g.cell_of[i]])
        onD = torch.stack([occ[:, t][:, lab == 1].sum(1) for t in range(1, g.horizon + 1)], 1).mean(0).numpy()
        rows.append(dict(run=label, player=i + 1, J=fin[f'J{i + 1}'].mean(), R=fin[f'R{i + 1}'].mean(),
                         norm=float((th1 if i == 0 else th2).norm(dim=1).mean()),
                         **{f'on D after move {t + 1}': onD[t] for t in range(g.horizon)}))
display(pd.DataFrame(rows).set_index(['run', 'player']).round(2))
pd.concat(ends, axis=1).round(2)
''')

md(r'''
**Result.** Prediction 1 held in both runs: after the first quarter neither run has a single checkpoint of mutual
defection, against 78.8 % at $a = 0.015$. Mutual defection disappears with its minimum. Predictions 2 and 3 mostly
failed: one-sided defection fills 0 % ($c = 100$) and 22 % ($c = 30$) of the time, and 0 and 5 of 8 seeds end with
exactly one defector.

What the learners do instead is the third minimum of §2. With $c = 100$ and $T = 3\times10^{-4}$, all 8 seeds settle
at the flat symmetric point that a DD pair retreats to without noise at $a = 0.03$. Each player stands on D 28 % of
the time, more and more likely to be on D as the episode goes on (0.12 after the first move, 0.36 after the last),
with regret 0.25 of the payoff range. Nobody commits to either behaviour. With $c = 30$ and
$T = 10^{-3}$ (more noise and larger weights, norm 7.4–7.5 against 4.5), the pairs start at the same point, and in some
seeds the symmetry breaks: one player becomes the defector (D 0.75–0.80 in three seeds, 0.57–0.59 in two) and never
hands the role over (no role swaps in any seed). One-sided defection was still rising at the end of the run (by
quarter 0, 2.5, 26 and 38 % of the time).

So where mutual defection has no minimum, the Prisoner's Dilemma does acquire the one-sided outcomes of chicken, but
learners reach them only when the noise carries a pair out of the symmetric partial-defection minimum. The prediction
overlooked that minimum, although the noiseless run at $a = 0.03$ had already shown the pair retreating to it.
''')

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, OUT)
print('wrote', OUT, len(cells), 'cells')
