"""Execute and capture the deeper geometry study as notebook, VS Code cells, Markdown."""
import base64,contextlib,io,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
INTRO=r'''# 14 · Geometry selects punishment, forgiveness, and repair

This study follows the failed broad claim that a single LLC-style number explains
agent behavior. We instead test a specific causal mechanism: **a shared MLP's
cross-history geometry transports learning from peaceful play into responses to
histories that peaceful play rarely visits**. This can weaken deterrence, or select
very different repair strategies, while observed cooperation remains almost unchanged.

Every game uses exact discounted rewards R=3,S=0,T=5,P=1 and exact best responses.
Each agent is a fully trainable 43-parameter memory-one tanh MLP, independently
ascending its own return. Returns/regrets are in raw stage-payoff units after
(1−discount) normalization. Discovery seeds0–5 precede confirmation seeds100–119.
The starting reciprocal policy prior is explicit; these results do not show
cooperation arising from random initialization. Training is 30,000 updates at .03,
with a 60,000-update/.015 numerical control.

The notebooks contain **real captured outputs**, not illustrative numbers. Read
the result after each code block. Saved outputs are reused by default; run
`run_deep_pd_experiments.py` to reproduce all training sequentially on one core.
The total study never exceeded four active CPU cores; each worker used one thread.

Novelty is a research question, not a guaranteed result. The literature already
contains parameterization-dependent cooperation, cross-state interference, and
punishment forgetting. The candidate contribution here is the precise causal chain
from history-kernel coupling through a measurable threat boundary to latent
exploitability and qualitatively different post-defection behavior. See
`14_literature_and_theory.md` for the closest prior work and qualifications.
'''

CELLS=[
('Setup and independently check the metric intervention',r'''
import os,sys,json
from pathlib import Path
available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{available[0]})
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
os.environ['MPLCONFIGDIR']='/tmp/mpl-deep-pd'
HERE=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
if not (HERE/'repeated_pd.py').exists():HERE=HERE/'experiments'
sys.path.insert(0,str(HERE))
import numpy as np
import pandas as pd
import torch
import geometry_mechanisms_analysis as analysis
import kernel_mechanism as km
from repair_theory import run as repair_controls
OUT=analysis.OUT
print(json.dumps(analysis.checks(),indent=2))
print('All following regret numbers use raw normalized-discounted stage-payoff units.')
''',r'''The analytic logit Jacobian reproduces autograd. The ρ=1 control
reproduces ordinary MLP updates, and initial weights match exactly across conditions.
For logit vector z, own-return gradient g, and J=∂z/∂θ, ordinary training induces
dz/dt=K g with K=JJᵀ. We replace K by
Kρ=ρK+(1−ρ)diag(K). The parameter update JᵀK⁻¹Kρg implements this target locally.
ρ=0 removes history coupling while retaining each instantaneous diagonal sensitivity.
For five histories, ρ=−.2 still gives a positive-definite metric: after diagonal
normalization its smallest eigenvalue is at least1.2−.2×5=.2. Thus negative
cross-history transfer still follows each player's unilateral payoff-ascent
direction with the opponent fixed. Simultaneous finite updates need not increase
either actual return. This is not a punishment reward or opponent-shaping objective.
This equality is a differential statement; finite parameter steps have higher-order
effects. The two trajectories need not retain identical kernels or speeds later.''',[]),
('Exact counterexample: stable peace can cross a hidden regret boundary',r'''
n=OUT/'neutral'/'data'
summary=json.loads((n/'summary.json').read_text())
print(json.dumps(summary,indent=2))
line=pd.read_csv(n/'neutral_forgiveness_line.csv')
print('\nSelected forgiveness profiles:')
print(line.iloc[[100,170,180,190,200]][['b','return1','regret1','entrycost','cc_cost','allD_value']].to_string(index=False,float_format=lambda x:f'{x:.8g}'))
print('\nFinite MLP realizations:')
realizations=pd.read_csv(n/'finite_mlp_realizations.csv')
print(realizations.to_string(index=False,float_format=lambda x:f'{x:.7g}'))
''',r'''Consider p=(1,1,a,1,b), q=(1,1,1,a,b), in global state order
initial,CC,CD,DC,DD. All these pairs cooperate forever. Yet local deterrence requires
a<1−2/(3δ), while global Nash also requires a+b≤2−1/δ. The local test misses a
separate diagonal boundary in unvisited response coordinates.

At δ=.9,a=0, increasing b through8/9 leaves self-play payoff3 and both normal
entry costs unchanged, but persistent defection becomes profitable. A direct
policy slice appears to have a value barrier; rewriting unvisited responses first
gives a flat detour and then monotonic improvement. The complete best-response
formula is checked by enumeration, not inferred from all-D alone. “Stable” here
means strict normal deterrence plus neutral tangents, not an isolated attractor.
Exact endpoint probabilities are policy-boundary idealizations; finite MLP
embeddings approximate them with explicitly recorded trembles.''',['neutral/figures/neutral_manifold.png']),
('Causal hypothesis: peaceful learning weakens unused punishment',r'''
main=pd.read_csv(OUT/'kernel'/'summary.csv')
print('Six discovery seeds per row:')
print(main.to_string(index=False,float_format=lambda x:f'{x:.7g}'))
held=analysis.heldout_table()
print('\nTwenty fresh confirmation seeds per row:')
print(held.to_string(index=False,float_format=lambda x:f'{x:.7g}'))
''',r'''Decoupling histories keeps all60 confirmation pairs cooperative with regret
below6.8e-5 across three discounts. Ordinary gradients also often work, but leave a
minority of cooperative yet highly exploitable policies. At δ=.9, the confirmation mean
gap is about.07285 under ordinary updates versus.000064 under decoupling. Discovery
seeds overstated the typical ordinary gap (.2444); the held-out distribution matters.

The hypothesis is causal within this model: same initial MLPs, game, rewards,
training duration, and all trainable weights; changed update geometry. It is not
evidence that this intervention is universally superior in arbitrary games.''',[]),
('Locate the causal transfer before the boundary crossing',r'''
cross=pd.read_csv(OUT/'kernel'/'threat_crossings.csv')
c=cross[(cross.rho==1)&(cross.discount==.9)].copy()
c['onpath_share']=c.integrated_from_initial_CC/(c.integrated_from_initial_CC+c.integrated_from_other_histories)
from repeated_pd import init,policy
residuals=[]
for row in c.itertuples():
    p=policy(init(int(row.seed),'reciprocal'))[int(row.opponent_player)-1]
    start_score=float(p[2 if row.opponent_player==1 else 3]+p[4]-(2-1/.9))
    actual=row.geometric_score-start_score
    predicted=row.integrated_from_initial_CC+row.integrated_from_other_histories
    residuals.append(abs(actual-predicted)/abs(actual))
c['relative_discrete_residual']=residuals
c.to_csv(OUT/'first_crossing_attribution_check.csv',index=False)
print(c[['seed','opponent_player','step','cc','allD_return','onpath_share']].to_string(index=False,float_format=lambda x:f'{x:.7g}'))
print('Range of integrated onpath share:',float(c.onpath_share.min()),float(c.onpath_share.max()))
print('Finite-step relative residual range:',min(residuals),max(residuals))
print('Decoupled crossings in main experiment:',int((cross.rho==0).sum()))
''',r'''For a cooperative-start opponent, define x=P(C after being exploited) and
y=P(C after DD). All-D beats payoff3 exactly when x+y>2−1/δ. For imperfect starts,
the full exact formula is J_D=1+4[(1−δ)a+δy]/[1−δ(x−y)].

At the recorded crossings, roughly80–88% of the accumulated first-order drift in x+y came
from the start/CC gradient components transported through off-diagonal kernel
entries. These histories are where the agents mostly cooperate. Thus the drift
toward exploitable forgiveness is not merely correlated with cooperation training;
the update decomposition identifies its source, and removing that transfer
prevents crossing in these runs.
The integrated first-order drift differs from the actual finite-step score change
by2.3–6.1% at these crossings; the attribution is not an exact finite-step partition.

These events cross the cooperative benchmark3, **not necessarily the first instant
all-D exceeds the current asymmetric self-play payoff**. All-D is only one deviation;
final exploitability always uses the exact unrestricted best response.''',[]),
('Stronger control: change coordinates, preserve the entire MLP policy class',r'''
for label,folder in [('discovery','fixed_metric'),('confirmation','fixed_metric/heldout')]:
    print(label)
    print(pd.read_csv(OUT/folder/'summary.csv').to_string(index=False,float_format=lambda x:f'{x:.7g}'))
''',r'''Let K₀=J₀J₀ᵀ and
P₀=J₀ᵀK₀⁻¹diag(K₀)K₀⁻¹J₀ + I−J₀ᵀK₀⁻¹J₀.
P₀ is positive definite. Writing P₀=LLᵀ, ordinary gradient ascent in coordinates
θ=θ₀+Lu is exactly the fixed preconditioned update θ←θ+ηP₀∇θJ. This preserves
the full policy class and initial policy; it is stronger than a dynamic-metric test.

All20 confirmation pairs in the fixed-coordinate condition retain very low regret.
A parameter-wise diagonal step-size control does not reproduce that protection.
Its confirmation mean is actually worse than ordinary training, so this is not
a generic “preconditioning helps” result. The specific correlations matter.

An invertible affine coordinate change preserves intrinsic local-volume exponents
where they are defined, but changes Euclidean learning trajectories. Isotropic
finite-temperature sampling in the new coordinates changes the prior and is not
an invariant LLC measurement. These finite sigmoid checkpoints are not certified
finite-parameter local minima.''',[]),
('Qualitative behavior: punishment duration and selective repair',r'''
print(held[['metric','discount','n','cooperation','mean_regret','repair_rounds']].to_string(index=False,float_format=lambda x:f'{x:.8g}'))
phase=analysis.phase_table()
print('\nThree discovery seeds per discount, decoupled geometry:')
print(phase[phase.rho==0].to_string(index=False,float_format=lambda x:f'{x:.7g}'))
d=pd.read_csv(OUT/'kernel'/'training.csv')
for delta in [.6,.9,.98]:
    g=d[(d.rho==0)&(d.discount==delta)]
    for step in [0,100,30000]:
        v=g[g.step==step][['g1_s4','g2_s4']].to_numpy()
        print('discount',delta,'step',step,'positive DD gradients',int((v>0).sum()),'of',v.size)
''',r'''“Cooperative” conceals different responses to mistakes. With policies frozen,
force CD or DC once, then compute exact expected first return toCC from the
transient Markov chain. This is an exact first-passage calculation, not a sampled
trajectory length or a simulation of continued learning after the shock.

At δ=.9, decoupled agents resemble grim-trigger punishment: little cooperation
after any defection. At δ=.98, they learn a probabilistic win-stay/lose-shift-like
repair pattern: retaliation after being exploited remains, while cooperation after
DD rises strongly. They can both deter exploitation and repair quickly. There is
therefore no universal punishment-duration/security tradeoff.

The three-seed discount sweep finds a steep repair crossover around.94–.96, with
self-play cooperation and regret almost unchanged. This is a finite-training
crossover, not a proved thermodynamic phase transition. Exact endpoint strategies
and the large-regret tail vary by seed.''',['figures/punishment_duration.png']),
('Explain the repair crossover with exact continuation geometry',r'''
theory=repair_controls(OUT/'repair_theory')
print(json.dumps(theory['summary'],indent=2))
print('\nRepair law control:')
print(theory['repair'].to_string(index=False,float_format=lambda x:f'{x:.8g}'))
''',r'''A tempting explanation failed: the initial DD-cooperation gradient is negative
at both discounts. Repair is learned only after cooperative continuation becomes
reliable. For an ideal symmetric two-level policy, with CC cooperation a and bad
history cooperation b, the conditional advantage of restarting cooperation is

A_bad=−(1+b)+δb(3a−a²−3b+b²)/[1−δ(a²−b²)].

It becomes positive iff δ(a²+3ab−4b²)>1+b. At b=.05, improving a from.95 to1
lowers the required discount from1.01449 (impossible) to.921053. This explains the
delayed opening of a repair direction. The exact threshold for the heterogeneous
trained policies differs; their actual gradient sign reversals are measured above.
At exact a=1, bad histories have zero on-policy occupancy, so a positive conditional
advantage does not imply a nonzero on-policy gradient.

For the limiting repair family [1,1,0,0,y], expected recovery is exactly
H(y)=y⁻²+2y⁻¹−1. Repair requires coordinated cooperation after DD, giving a
quadratic rare-event bottleneck. The law explains the order-of-magnitude effect;
the actual heterogeneous MLP recovery times use the full transition matrix.''',[]),
('Follow-up falsification: early geometry can leave lasting effects',r'''
for label,folder in [('discovery','switch'),('confirmation','switch/heldout')]:
    print(label)
    print(pd.read_csv(OUT/folder/'summary.csv').to_string(index=False,float_format=lambda x:f'{x:.7g}'))
''',r'''The switch conditions use the decoupled rule after their chosen switch;
the endpoint controls remain fully ordinary or fully decoupled. Fifty early ordinary updates suffice to leave
six of20 confirmation pairs exploitable at the final checkpoint, even though
all remain almost perfectly cooperative. Starting decoupled produces none.

The discovery set suggested that switching by step50 was safe. Confirmation
**falsified that cutoff**. Later switching is not monotonically worse, and the
experiment does not establish a universal critical window or irreversibility.
The supported conclusion is path dependence: changing later geometry does not
necessarily undo early off-path responses within the tested training horizon.''',[]),
('What the LLC and numerical controls can actually establish',r'''
print('Own-regret boundary-chart volume controls:')
print(pd.read_csv(OUT/'neutral'/'data'/'boundary_volume_exponent.csv').to_string(index=False,float_format=lambda x:f'{x:.7g}'))
print('\nHalf-step confirmation (six seeds, equal learning time):')
print(pd.read_csv(OUT/'kernel'/'half_step'/'summary.csv').to_string(index=False,float_format=lambda x:f'{x:.7g}'))
''',r'''On the cooperative policy boundary, own regret relative to a strict normal
local minimum has two positive linear inward directions and three neutral off-path
directions. Its local sublevel-volume exponent is2 on both the globally Nash and
the globally exploitable side. The printed volume values evaluate this derived
asymptotic formula; they are not independent empirical estimates of the exponent.

Along shared forgiveness, total regret instead has a flat Nash region followed
by a kink. The right slope at its boundary is exactly2 in the derived a=0 family;
the local exponent of that one-dimensional slice is0 because a positive-volume
half-neighborhood already has zero regret. Neither is a measured neural LLC at
finite sigmoid weights. These controls show precisely what local degeneracy can
miss: the useful exit may lie along a neutral direction, and the learning metric
decides whether training reaches it.

The smaller-step control retains the ordinary-versus-decoupled vulnerability
difference, but changes its magnitude. No numerical universality is claimed.''',[]),
('Figures, evidence, and the bounded novelty claim',r'''
paths=analysis.make_figures()
print('Saved figures:',*[str(p) for p in paths],sep='\n')
print('Exact data/specifications:',OUT)
print('Full recomputation: .venv/bin/python experiments/run_deep_pd_experiments.py')
print('Literature audit: experiments/14_literature_and_theory.md')
''',r'''The candidate finding is **geometry-selected counterfactual behavior**:
cross-history update coupling can change punishment duration, selective repair,
and latent exploitability while peaceful play stays almost the same. Exact
regret boundaries, source decomposition, same-class coordinate controls, fresh
seeds, and shock tests jointly support that mechanism in this small game.

Known ingredients are credited: [POLA](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a882dab38011264d2ca8dba3cca9faf1-Abstract.html)
already establishes parameterization-dependent cooperation;
[Lyle et al.](https://proceedings.mlr.press/v162/lyle22a.html) study cross-state gradient interference;
[Vinitsky et al.](https://journals.sagepub.com/doi/full/10.1177/26339137231162025)
already suggest punishment forgetting. Grim trigger and win-stay/lose-shift are
classical strategies. We did not locate this precise causal combination in the
targeted search; that does not prove priority or establish publishable novelty.

Limits: one payoff matrix, memory-one MLPs, an explicitly reciprocal initialization,
exact gradients, selected discount factors, and a specialized metric intervention
that uses the full five-state Jacobian. These are mechanisms worth investigating,
not claims about human morality or large language-model agents.''',['figures/causal_geometry_behavior.png']),
]


def md(text):return dict(cell_type='markdown',metadata={},source=text.strip()+'\n')


def build():
    scope={'__file__':str(HERE/'14_geometry_selects_behavior.py'),'__name__':'__main__'}
    cells=[md(INTRO)];python=['# %% [markdown]\n'+'\n'.join('# '+s for s in INTRO.strip().splitlines())+'\n'];report=[INTRO]
    for n,(title,code,interpretation,figures) in enumerate(CELLS,1):
        print('Executing',n,title,flush=True);code=code.strip()+'\n';capture=io.StringIO()
        with contextlib.redirect_stdout(capture):exec(compile(code,str(HERE/'14_geometry_selects_behavior.py'),'exec'),scope)
        output=capture.getvalue();outputs=[dict(output_type='stream',name='stdout',text=output)]
        for filename in figures:
            path=scope['OUT']/filename
            assert path.exists(),path
            outputs.append(dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(path.read_bytes()).decode()}))
        cells.extend([md('## '+title),dict(cell_type='code',metadata={},execution_count=n,source=code,outputs=outputs),md('**Result and interpretation.**\n\n'+interpretation)])
        observed='**Executed output**\n\n```text\n'+output.rstrip()+'\n```\n\n'+interpretation
        python.extend(['# %%\n# '+title+'\n'+code,'# %% [markdown]\n'+'\n'.join('# '+s for s in observed.splitlines())+'\n'])
        report.extend(['## '+title,'```python\n'+code+'```',observed])
        for filename in figures:report.append('!['+filename+'](results/14_geometry_mechanisms/'+filename+')')
    for i,c in enumerate(cells):c['id']=f'geometry14-{i:03d}'
    nb=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python (.venv)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.13.9'}},nbformat=4,nbformat_minor=5)
    (HERE/'14_geometry_selects_behavior.py').write_text('\n'.join(python))
    (HERE/'14_geometry_selects_behavior.ipynb').write_text(json.dumps(nb,indent=1))
    (HERE/'14_geometry_selects_behavior_results.md').write_text('\n\n'.join(report)+'\n')
    print('Saved executed notebook, VS Code cells, and code/results report.')


if __name__=='__main__':build()
