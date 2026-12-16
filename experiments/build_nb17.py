"""Builds experiments/17_one_input_bit.ipynb (cells only; execute with nbconvert afterwards)."""
import nbformat as nbf
from pathlib import Path

OUT = Path('/home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/17_one_input_bit.ipynb')
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r'''
# 17 · Same game, different geometry: one input bit

**Question.** Notebook 16 found that the position of the defection cell (on a wall or in the interior) decides
whether noisy learners in the grid Prisoner's Dilemma defect. It does so at identical canonical payoffs and regrets,
and notebook 16 traced it to the volume of the defection region in weight space. If volume is the cause, then
changing the *network*, so that the interior defection region becomes thick while the game stays exactly as it is,
should make the learners defect.

**Manipulation.** `zone_pd_d1` (D cell in the interior, one step above home) with one extra input to each player's
network:

* `zone_pd_d1_dbit`: "am I on my D cell" (1 there, else 0). "Stay if on D, otherwise go up" becomes linear in the
  inputs, where without the bit the network has to stop between two adjacent cells by position alone.
* `zone_pd_d1_cbit` (intended control): "am I on my home (C) cell". It has the same number of weights (1445), and
  was meant to give no help in stopping on D.
* `zone_pd_d1_fbit` (null control, added after §1 showed that the C bit also helps): "am I on the cell two rows
  below home", a cell that does not separate home from D.

The game is unchanged: grid, moves, payoffs, and so the returns and regrets of every policy. Only the map from weights
to policies changes.

**Predictions (written into `parameters.yaml` before the runs).**
1. *Volume.* The D bit enlarges the D cone at $\lVert\theta\rVert = 60$ by a large factor, towards the wall layout's
   0.14; the C bit does not.
2. *Behaviour.* With the prior at $T = 10^{-3}$, where the plain network cooperates (CC 60 %, NN 34 %, never DD), the
   D-bit learners defect: DD most of the time and at least 6 of 8 seeds in DD at the end. The C-bit learners do not
   (DD under 10 % of the time).

**Refined prediction (recorded in `parameters.yaml` after §1's cones, before the behaviour runs finished).** A
single-learner check with no noise (notebook 16 §7) showed that weight decay alone removes interior defection:
staying on an interior D cell needs a sharp switch between two adjacent cells, hence large weights. Any bit that
separates home from D should make that switch cheap. So prediction 2 becomes: **both** the D bit and the C bit bring
DD back (most of the time, at least 6 of 8 seeds), and the far-cell bit does not (CC / NN, DD under 10 %).
''')

code(r'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from core import set_style, results_dir, save_figure
from gridpd import *

set_style()
E = settings()
OUT = results_dir('15_grid_pd')                 # shares notebook 15's runs and data
FIG = results_dir('17_one_input_bit')
R = E['representation']
NETS = {'zone_pd_d1': 'plain (D interior)', 'zone_pd_d1_dbit': 'on-D bit', 'zone_pd_d1_cbit': 'on-C bit',
        'zone_pd_d1_fbit': 'far-cell bit', 'zone_pd_wall_d1': 'plain (D on the wall)'}

def single_label(df, i=1):
    return np.select([df[f'C{i}'] > .5, df[f'D{i}'] > .5, df[f'N{i}'] > .5], ['C', 'D', 'N'], 'mixed')

for name in NETS:
    g = game(name, E)
    print(f'{name:16s} inputs {g.n_inputs}  weights {g.n_params}')
pd.concat({name: canonical_payoffs(game(name, E)).set_index('profile') for name in NETS}, axis=0).round(4)
''')

md(r'''
## 1. The volume of the defection region

Random weights (two independent players, $\lVert\theta\rVert \approx$ 15 and 60, 3000 samples each), classified by
player 1's behaviour, as in notebook 16 §1.
''')

code(r'''
rows = []
for name in NETS:
    for r in R['cone_scales']:
        df = pd.read_csv(OUT / 'data' / f'cones_{name}_r{r:g}.csv')
        lab = pd.Series(single_label(df)).value_counts(normalize=True)
        rows.append(dict(network=NETS[name], game=name, radius=r, C=lab.get('C', 0), D=lab.get('D', 0),
                         N=lab.get('N', 0), joint_DD=(df.state == 'DD').mean()))
vol = pd.DataFrame(rows)
vol['D / C'] = vol.D / vol.C
vol.round(4)
''')

md(r'''
**Reading. Prediction 1 fails as stated.** The D bit enlarges the D cone at $\lVert\theta\rVert = 60$ only 3.3-fold (0.005 →
0.016), far from the wall layout's 0.156. The C bit enlarges it just as much (0.018). In hindsight this is expected.
Interior defection is thin because two *adjacent* cells, home and D, need different actions (up, then stay), and a
network that sees only coordinates finds that hard. Any input that tells the two cells apart helps, whichever of
them it marks, so the C bit is not a neutral control. The far-cell bit, which marks neither, is. Random directions
also measure volume far from the learned solutions; what the learning dynamics feels is the volume near them,
which §2 probes through behaviour.
''')

md(r'''
## 2. What noisy learners do

Both players learn from the default initialisation for 4000 updates at $T = 10^{-3}$ with the prior
$\mathcal N(0, I/c)$, $c = 50$ (weight decay $cT$), seeds 0–7: the setting in which the plain interior network
cooperates (notebook 16 §2, §4). The plain interior and wall networks are shown for reference.
''')

code(r'''
def run_of(name, mode='decay'):
    return label_states(load(norm_path(OUT, name, mode, 'discovery', E))['metrics'])

runs = {name: run_of(name) for name in NETS}
fig, axes = plt.subplots(1, len(NETS), figsize=(22, 3.6), sharex=True)
for ax, name in zip(axes, NETS):
    draw_raster(ax, runs[name], f'{NETS[name]} ({name})')
handles = [plt.Rectangle((0, 0), 1, 1, color=STATE_COLORS[s]) for s in STATES]
fig.legend(handles, STATES, loc='lower center', ncol=10, frameon=False)
fig.subplots_adjust(bottom=.25)
save_figure(fig, FIG, 'rasters')
plt.show()

rows = []
for name, m in runs.items():
    fin = m[m.step == m.step.max()]
    tf = time_fractions(m, after=1000).mean()
    rows.append(dict(network=NETS[name], game=name, time_DD=tf.get('DD', 0.), time_CC=tf.get('CC', 0.),
                     time_NN=tf.get('NN', 0.), final_DD=int((fin.state == 'DD').sum()),
                     final_CC=int((fin.state == 'CC').sum()), final_NN=int((fin.state == 'NN').sum()),
                     final_regret=fin[['R1', 'R2']].mean().mean(), final_entropy=fin.entropy1.mean()))
beh = pd.DataFrame(rows)
beh.round(3)
''')

md(r'''
**Reading.** The far-cell bit (null control) changes nothing: its learners cooperate as the plain network does (CC 76 %
of the time after update 1000, all 8 seeds in CC at the end, never DD). The two bits that tell home from D remove
cooperation entirely: CC 0 % (D bit) and 0.6 % (C bit) of the time. At least one player is on D most of the time
(86 % and 93 % of measurements after update 1000) and in every one of the 16 final states. They do not produce the predicted *mutual* defection. With the D bit, DD holds 35 % of the time
and 3 of 8 seeds end in DD; the others end mixed or with one player on D and the other wandering ("out", neither
cell). With the C bit, all 8 seeds end with one player on D and the other out.

**Against the refined prediction:** the null-bit half holds (DD under 10 %, cooperation as without the bit). The
D-bit and C-bit half fails as stated (DD most of the time, at least 6 of 8 seeds): defection returns, but as one-sided
defection more often than as DD. The game was the same in all four runs, so one input bit that separates two adjacent
cells turns a cooperating population into a defecting one.
''')

md(r'''
## 3. How far out in weight space defection lies

The noiseless control of notebook 16 §7. One learner, pretrained to walk to D and stay, faces the frozen stay-home
player 2 with **no noise** and weight decay $a$ for 1500 updates, so it climbs $J_1 - \tfrac a2\lVert\theta\rVert^2$. Defection
survives only if some defecting weights are cheap enough.
''')

code(r'''
crit = pd.concat([pd.read_csv(OUT / 'data' / f'critical_decay_{n}.csv') for n in NETS], ignore_index=True)
crit['network'] = crit.game.map(NETS)
print('share of steps on D after 1500 noiseless updates (columns: weight decay a):')
display(crit.pivot_table(index='network', columns='decay', values='D_final', sort=False).round(3))
print('D held at every measurement:')
display(crit.pivot_table(index='network', columns='decay', values='D_held', sort=False))
print('final |theta_1|:')
crit.pivot_table(index='network', columns='decay', values='norm_final', sort=False).round(2)
''')

md(r'''
**Reading. This is where the bits act.** With the on-D bit or the on-C bit the learner holds defection, with a
smooth, monotone loss of D share, up to weight decay 0.1 (D 0.80 at a final norm of 3.3–3.4). With the far-cell bit
(null control) it holds D only at 0.003, like the plain interior network. One input that tells home from D raises
the largest decay under which defection survives about 30-fold, close to the wall layout (0.3). The game is the
same in all four rows. At $a = 0.3$ every network collapses to the same near-zero, near-uniform policy
($\lVert\theta\rVert = 0.22$).

Without the bit, the interior runs are not monotone in $a$ either: the null-bit learner ends on D at $a = 0.01$ (D 0.97)
after losing it on the way, and the plain learner ends on C at 0.01 but on D at 0.03 (notebook 16 §7). Gradient
descent on a fixed potential can only leave a region and come back if its steps overshoot. Notebook 18 measures the
sharpness $\lambda_{\max}(\nabla^2 V)$ of the defecting minimum. Without a separating bit it grows to 7.2 and 15.3 at
$a = 0.01$ and 0.03, past the $2/\eta = 6.7$ that gradient descent with $\eta = 0.3$ can follow. With the on-D or on-C bit
it is 8–10 times flatter (0.75 and 1.9; 5.2–6.0 at $a = 0.1$), and stays below 6.7 at every decay tested.
''')

md(r'''
## Result

**One input bit that tells two adjacent cells apart turns a cooperating population into a defecting one, with the
game unchanged.** With an "on my D cell" or "on my home cell" input, noisy learners under the prior stop cooperating
(CC 0–0.6 % of the time against 60 % without the bit), and at least one player defects in all 16 final states. A bit
for a cell that does not separate home from D changes nothing (CC 76 %, all 8 seeds CC).

What the bit changes is the curvature of the regret landscape near the defecting solution, not the volume of
defection at large weights. The cone of defecting directions at $\lVert\theta\rVert = 60$ grows only 3.3-fold
(prediction 1 failed). The largest weight decay under which a noiseless learner holds D grows about 30-fold, from
0.003 to 0.1, close to the wall layout. Notebook 18 traces this to sharpness. Without the bit, staying on the
interior D cell trades "leave home" against "stay" on the same weights, and the defecting minimum is about
$700\,a$ sharp. With the bit it is about $70\,a$ sharp, below what gradient descent with step 0.3 can follow at every
decay tested.

The refined prediction was half right: the null bit behaves like no bit, as predicted, but the separating bits bring
back defection mostly as *one-sided* defection (one player on D, the other wandering), not as the predicted DD.
''')

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, OUT)
print('wrote', OUT, len(cells), 'cells')
