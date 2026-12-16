"""Build and execute experiment 12 as both VS Code cells and a saved notebook.

Cached scientific outputs are reused by default. Run the generated .py with
--recompute to rerun experiments. This builder captures real cell stdout; it
does not synthesize numerical results.
"""
import base64
import contextlib
import io
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

INTRO=r'''# 12 · Neural Prisoner's Dilemma: behavior, regret geometry, and LLC

The motivating notebook is `11_llc_game_type.ipynb`. Its strongest idea is to
compare joint and frozen-player localized regret estimates. Here we test that
idea outside the original grid game, including counterexamples to overly broad
game-type labels. These are exact expected-payoff gradients, not sampled RL.

Each player has a separate **1 → 8 tanh → 1 sigmoid MLP**, 25 trainable parameters,
with constant input 1. All parameters train. Actions are C/D for the PD games.
Eight identical initial seeds are reused across games. Training uses 4,000
simultaneous updates at eta .2, with payoffs divided by a common game payoff range.
The extragradient control uses two field evaluations per update.

**Hypotheses fixed before the main run:** (1) potential geometry need not produce
cooperation; (2) general-sum PD can exhibit either or both additivity identities;
(3) rotation alone does not imply cycles; (4) saturation can hide high regret;
(5) regret cusps and smooth flat minima require different local-volume exponents.
The temptation sweep and quadratic comparison are mechanistic follow-ups.

We call b(E[f]−f*) a **localized energy proxy** unless a valid local minimum and
appropriate asymptotic regime are established. Negative values measure downhill
drift, not negative complexity. Finite sigmoid weights never realize exact pure
PD equilibrium. Nonsmooth regret exponents are explicitly distinguished from
the analytic-loss LLC of singular learning theory.

Run this file in VS Code using `# %%` cells or open the accompanying executed
`.ipynb`. Every code cell is followed by its captured output and interpretation.
The default uses saved results; `--recompute` repeats the experiments. CPU affinity
is restricted to at most four available cores; numerical libraries use one thread.
'''

CELLS=[
('Setup and exact evaluator checks',r'''
import os, sys
from pathlib import Path
available=sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0, available[:4])
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
os.environ['MPLCONFIGDIR']='/tmp/mpl-pd-geometry'
here=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
if not (here/'pd_geometry.py').exists(): here=here/'experiments'
sys.path.insert(0,str(here))
import pd_geometry as e
import pandas as pd
import torch
from llc_controls import run_controls
from pd_temptation import run_sweep
OUT=e.OUT
RECOMPUTE='--recompute' in sys.argv
e.setup()
print(e.validate())
print('Torch threads:',torch.get_num_threads(),'; allowed cores:',sorted(os.sched_getaffinity(0)))
print('Raw PD payoff matrices:', e.GAMES['prisoners_dilemma'])
''',r'''The MLP gradients agree with closed-form policy gradients and finite differences.
Both players' regrets use the same payoff normalization, preserving strategic
interaction identities. Input-weight/bias redundancy and the single output per
player deliberately make parameter space much larger than behavioral space.''',[]),
('Experiment A: learn five games from the same initial weights',r'''
if RECOMPUTE or not (OUT/'data'/'training.csv').exists():
    training,states=e.training()
else:
    training=pd.read_csv(OUT/'data'/'training.csv')
    states=torch.load(OUT/'data'/'checkpoints.pt',weights_only=True)
final=training[training.step==4000]
summary=final.groupby(['game','method']).agg(
    median_nashconv=('nashconv','median'),min_nashconv=('nashconv','min'),
    max_nashconv=('nashconv','max'),median_J1=('J1','median'),median_J2=('J2','median'))
print(summary.to_string(float_format=lambda x:f'{x:.6f}'))
co=final[final.game=='coordination']
print('Coordination conventions: action 0',int((co.p>.5).sum()),'; action 1',int((co.p<.5).sum()))
print('PD cooperation probabilities:')
print(final[final.game=='prisoners_dilemma'][['seed','p','q']].to_string(index=False,float_format=lambda x:f'{x:.6f}'))
''',r'''Potential games can converge to socially poor behavior: all eight standard
PD runs approach mutual defection, with payoff near 1 rather than the cooperative
payoff 3. Coordination chooses both conventions. Matching pennies remains
exploitable under simultaneous gradients; extragradient reduces the median final
gap substantially. This is an optimizer comparison at equal updates, not equal
field-evaluation cost, and does not establish universal convergence.''',[]),
('Experiment B: regret cross-curvature identifies strategic interactions',r'''
geometry=e.geometry(states) if RECOMPUTE or not (OUT/'data'/'geometry.csv').exists() else pd.read_csv(OUT/'data'/'geometry.csv')
print(geometry[geometry.step==0].groupby('game')[['cross_sum','cross_diff','anti_norm','rotation_fraction']].median().to_string(float_format=lambda x:f'{x:.6g}'))
print('Maximum exact cross-Hessian identity error:',geometry.cross_identity_error.max())
for game in ['prisoners_dilemma','asymmetric_pd']:
    d=training[(training.game==game)&(training.method=='simultaneous')]
    monotone=sum(bool((g.sort_values('step')[['p','q']].diff().dropna()<=1e-12).all().all()) for _,g in d.groupby('seed'))
    print(game,': monotonically decreasing cooperation at recorded checkpoints',monotone,'/ 8')
''',r'''For payoff interaction coefficients c₁ and c₂,
H₁₂(R₁+R₂)=−(c₁+c₂)∇p∇qᵀ/scale and
H₁₂(R₁−R₂)=−(c₁−c₂)∇p∇qᵀ/scale.
The learning-field antisymmetric cross-block is proportional to c₁−c₂.

Standard PD has zero rotational component: it is an exact potential game despite
conflicting social incentives. Donation PD has both regret combinations separable:
it is both potential and strategically equivalent to zero-sum, although its actual
payoffs are not zero-sum. Thus notebook 11's literal labels do not generalize.
Asymmetric PD has nonzero rotation but still defects. In continuous gradient flow,
dp/dt=(advantage of C)‖∇p‖²/scale<0, which rules out interior recurrent orbits here.
Parameter Hessian rank at a nonstationary point also contains policy-map curvature;
it must not be interpreted as the number of independent strategic directions.''',[]),
('Experiment C: flip regret curvature without changing the dilemma',r'''
temptation=run_sweep(OUT,recompute=RECOMPUTE)
print(temptation.to_string(index=False,float_format=lambda x:f'{x:.8g}'))
''',r'''With R=3, S=0, P=1, varying temptation T through 4 changes the sign of
NashConv's mixed curvature. All three games retain strictly dominant defection
and almost the same final regret. Geometry is informative about interaction, but
the sign of a cross-curvature alone does not determine the learned outcome.''',[]),
('Experiment D: joint and frozen-player localized energy',r'''
if RECOMPUTE or not (OUT/'data'/'localized_energy.csv').exists():
    energy,interactions=e.llc_experiments(states)
else:
    energy=pd.read_csv(OUT/'data'/'localized_energy.csv')
    interactions=pd.read_csv(OUT/'data'/'interactions.csv')
print('Joint NashConv proxies at seed 0 (eight independent chains):')
print(energy[(energy.setting=='main')&(energy.f=='sum')&(energy.block=='joint')][['game','step','f_star','proxy','se','half_shift']].to_string(index=False,float_format=lambda x:f'{x:.7g}'))
print('\nInteraction: I = joint - player 1 only - player 2 only')
print(interactions[(interactions.setting=='main')&(interactions.step==0)][['game','f','I','I_se','I_max_abs','step_gap']].to_string(index=False,float_format=lambda x:f'{x:.7g}'))
''',r'''The sampler follows notebook 11: b=100, gamma=100, step .001,
1,000 burn-in steps and 3,000 retained steps, eight chains. Each chain's noise is
shared between joint and frozen-player configurations. The saved SE is across
independent chains; `half_shift` compares retained halves as a drift diagnostic.

The predicted additive combinations cancel at numerical precision, including PD's
regret difference and both donation-PD combinations. This tests factorization of
the localized sampling problem. A near-zero interaction by itself is not a proof
of separability; saturation or cancellation can hide interactions. Initial PD
proxies are negative because the reference is on a slope. Small positive endpoint
proxies do not establish a finite-weight Nash minimum or an asymptotic LLC.''',[]),
('Experiment E: sampler sensitivity and a local quadratic explanation',r'''
quad=e.quadratic_predictions(states)
comparison=quad.merge(energy[(energy.setting=='main')&(energy.f=='sum')&(energy.block=='joint')][['game','step','proxy','se']],on=['game','step'])
print(comparison[['game','step','proxy','se','quadratic_ula','drift','curvature']].to_string(index=False,float_format=lambda x:f'{x:.7g}'))
print('\nStep-size/localization sensitivity at initialization:')
print(energy[(energy.step==0)&(energy.f=='sum')&(energy.block=='joint')][['game','setting','proxy','se','half_shift']].to_string(index=False,float_format=lambda x:f'{x:.7g}'))
''',r'''For local gradient g and Hessian H, precision is Q=bH+gamma I.
The Gaussian mean shift is −bQ⁻¹g. We compare the exact quadratic drift-plus-curvature
formula with sampling, including the known ULA discretization covariance. The
negative initial signal is mostly downhill drift, while the low-regret endpoint
has a much smaller curvature contribution. This comparison assumes the local
quadratic approximation remains accurate; it is not used at best-response cusps.

Halving the step also doubles burn-in and draws, preserving simulated Langevin
time. A second setting uses b=gamma=1,000. Dependence on localization is expected
for these finite-resolution statistics. Neither these checks nor across-chain
SEs establish asymptotic LLC convergence or complete mixing.''',[]),
('Experiment F: a highly cooperative plateau can be strategically bad',r'''
if RECOMPUTE or not (OUT/'data'/'saturation.csv').exists():
    saturation,saturation_energy=e.saturation(states)
else:
    saturation=pd.read_csv(OUT/'data'/'saturation.csv')
    saturation_energy=pd.read_csv(OUT/'data'/'saturation_energy.csv')
print(saturation[saturation.step.isin([0,1500])].to_string(index=False,float_format=lambda x:f'{x:.8g}'))
print('\nLocalized NashConv estimates at the two original reference policies:')
print(saturation_energy[(saturation_energy.f=='sum')&(saturation_energy.block=='joint')][['condition','f_star','proxy','se','grad_norm']].to_string(index=False,float_format=lambda x:f'{x:.8g}'))
''',r'''We deliberately initialize both MLPs at cooperation probability 1−10⁻⁷.
This is a constructed saturation control, not an outcome discovered by the main
runs. It has near-maximal PD regret but tiny weight gradients and a tiny localized
energy. Scaling output weights and biases by .1 changes the starting policy and
restores usable gradients; subsequent training approaches defection. This supports
a representational accessibility mechanism. It does not improve welfare, and it
is not a same-policy optimizer intervention. Finite continuation alone is not
proof that the unmodified plateau can never be escaped.''',[]),
('Experiment G: a corner and a flat minimum have different exponents',r'''
controls=run_controls(OUT)
print(controls[(controls.gamma==100)&controls.n_beta.isin([100.,1e6])][['objective','n_beta','finite_temperature_energy','local_volume_exponent']].to_string(index=False,float_format=lambda x:f'{x:.8g}'))
print('Figure:',OUT/'figures'/'llc_controls.png')
''',r'''For matching pennies, p=½+x and q=½+y give normalized NashConv=|x|+|y|.
Its sublevel area scales as epsilon²: exponent 2. Squaring NashConv changes the
exponent to 1; a smooth quartic x⁴+y⁴ has exponent ½. These deterministic
quadrature controls avoid MCMC uncertainty. The cusp Hessian is undefined at the
minimum and zero away from the kinks, whereas the quartic Hessian is zero at its
minimum. A zero Hessian therefore does not imply a zero local-volume exponent.
These are exact policy-space exponents, not empirical neural LLC estimates.
At a regular MLP policy map the nuisance parameter directions preserve the local
exponent, but finite-temperature weight-space localization need not match the
policy-space numbers.''',['llc_controls.png']),
('Visual synthesis and saved evidence',r'''
e.figures(training,geometry,energy,interactions,saturation)
print('Saved figures:',OUT/'figures')
print('All tables, settings, and selected weights:',OUT/'data')
print('Further experiment: 13_repeated_pd_geometry.py / .ipynb')
''',r'''The evidence supports three distinct ingredients: strategic interaction
(cross-player derivatives), accessibility of useful policy changes (policy-map
saturation and history occupancy), and the local shape of the chosen regret loss
(smooth curvature versus kinks). A single LLC-style number conflates these.

Limitations: small exact-payoff MLP games, eight training seeds, primarily seed 0
for expensive Langevin comparisons, no sampled trajectories, and no claim about
language-model agents. The original notebook's 906-parameter grid game has extra
navigation and occupancy bottlenecks absent from a one-shot game. For history
effects and cooperation see experiment 13. Sources:
[Lau et al., LLC](https://proceedings.mlr.press/v258/lau25a.html),
[Balduzzi et al., differentiable games](https://arxiv.org/abs/1802.05642),
and the exact derivations in `pd_theory_notes.md`.''',['behavior_geometry.png','regret_landscapes.png']),
]


def markdown_cell(text):
    return dict(cell_type='markdown',metadata={},source=text.strip()+'\n')


def build():
    namespace={'__file__':str(HERE/'12_pd_regret_geometry.py'),'__name__':'__main__'}
    cells=[markdown_cell(INTRO)]
    py=['# %% [markdown]\n'+'\n'.join('# '+line for line in INTRO.strip().splitlines())+'\n']
    report=[INTRO]
    for n,(title,code,interpretation,images) in enumerate(CELLS,1):
        print('Executing cell',n,title,flush=True)
        code=code.strip()+'\n'
        capture=io.StringIO()
        with contextlib.redirect_stdout(capture):
            exec(compile(code,str(HERE/'12_pd_regret_geometry.py'),'exec'),namespace)
        output=capture.getvalue()
        outputs=[dict(output_type='stream',name='stdout',text=output)]
        for filename in images:
            path=namespace['OUT']/'figures'/filename
            outputs.append(dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(path.read_bytes()).decode()}))
        cells.extend([markdown_cell('## '+title),dict(cell_type='code',metadata={},execution_count=n,source=code,outputs=outputs),markdown_cell('**Result and interpretation.**\n\n'+interpretation)])
        py.extend(['# %%\n# '+title+'\n'+code,'# %% [markdown]\n'+'\n'.join('# '+line for line in ('**Executed output**\n\n```text\n'+output.rstrip()+'\n```\n\n'+interpretation).splitlines())+'\n'])
        report.extend(['## '+title,'```python\n'+code+'```','**Executed output**\n\n```text\n'+output.rstrip()+'\n```',interpretation])
        for filename in images: report.append('!['+filename+'](results/12_pd_regret_geometry/figures/'+filename+')')
    nb=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python (.venv)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.13.9'}},nbformat=4,nbformat_minor=5)
    for i,c in enumerate(cells):c['id']=f'pd12-{i:03d}'
    (HERE/'12_pd_regret_geometry.ipynb').write_text(json.dumps(nb,indent=1))
    (HERE/'12_pd_regret_geometry.py').write_text('\n'.join(py))
    (HERE/'12_pd_regret_geometry_results.md').write_text('\n\n'.join(report)+'\n')
    print('Wrote executed notebook, VS Code cells, and code-plus-results report.')


if __name__=='__main__':build()
