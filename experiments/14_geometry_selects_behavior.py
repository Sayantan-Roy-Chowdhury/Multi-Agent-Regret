# %% [markdown]
# # 14 · Geometry selects punishment, forgiveness, and repair
# 
# This study follows the failed broad claim that a single LLC-style number explains
# agent behavior. We instead test a specific causal mechanism: **a shared MLP's
# cross-history geometry transports learning from peaceful play into responses to
# histories that peaceful play rarely visits**. This can weaken deterrence, or select
# very different repair strategies, while observed cooperation remains almost unchanged.
# 
# Every game uses exact discounted rewards R=3,S=0,T=5,P=1 and exact best responses.
# Each agent is a fully trainable 43-parameter memory-one tanh MLP, independently
# ascending its own return. Returns/regrets are in raw stage-payoff units after
# (1−discount) normalization. Discovery seeds0–5 precede confirmation seeds100–119.
# The starting reciprocal policy prior is explicit; these results do not show
# cooperation arising from random initialization. Training is 30,000 updates at .03,
# with a 60,000-update/.015 numerical control.
# 
# The notebooks contain **real captured outputs**, not illustrative numbers. Read
# the result after each code block. Saved outputs are reused by default; run
# `run_deep_pd_experiments.py` to reproduce all training sequentially on one core.
# The total study never exceeded four active CPU cores; each worker used one thread.
# 
# Novelty is a research question, not a guaranteed result. The literature already
# contains parameterization-dependent cooperation, cross-state interference, and
# punishment forgetting. The candidate contribution here is the precise causal chain
# from history-kernel coupling through a measurable threat boundary to latent
# exploitability and qualitatively different post-defection behavior. See
# `14_literature_and_theory.md` for the closest prior work and qualifications.

# %%
# Setup and independently check the metric intervention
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

# %% [markdown]
# **Executed output**
# 
# ```text
# {
#   "jacobian_error": 4.440892098500626e-16,
#   "ordinary_field_error": 1.6653345369377348e-16,
#   "diagonal_kernel_error": 7.105427357601002e-15,
#   "allD_formula_error": 1.199040866595169e-14,
#   "fixed_coordinate_update_error": 1.0408340855860843e-17,
#   "fixed_metric_min_eigenvalue": 0.35046193030208217,
#   "fixed_metric_max_eigenvalue": 1.8729362272252672,
#   "matched_initial_weights": "exactly identical"
# }
# All following regret numbers use raw normalized-discounted stage-payoff units.
# ```
# 
# The analytic logit Jacobian reproduces autograd. The ρ=1 control
# reproduces ordinary MLP updates, and initial weights match exactly across conditions.
# For logit vector z, own-return gradient g, and J=∂z/∂θ, ordinary training induces
# dz/dt=K g with K=JJᵀ. We replace K by
# Kρ=ρK+(1−ρ)diag(K). The parameter update JᵀK⁻¹Kρg implements this target locally.
# ρ=0 removes history coupling while retaining each instantaneous diagonal sensitivity.
# For five histories, ρ=−.2 still gives a positive-definite metric: after diagonal
# normalization its smallest eigenvalue is at least1.2−.2×5=.2. Thus negative
# cross-history transfer still follows each player's unilateral payoff-ascent
# direction with the opponent fixed. Simultaneous finite updates need not increase
# either actual return. This is not a punishment reward or opponent-shaping objective.
# This equality is a differential statement; finite parameter steps have higher-order
# effects. The two trajectories need not retain identical kernels or speeds later.

# %%
# Exact counterexample: stable peace can cross a hidden regret boundary
n=OUT/'neutral'/'data'
summary=json.loads((n/'summary.json').read_text())
print(json.dumps(summary,indent=2))
line=pd.read_csv(n/'neutral_forgiveness_line.csv')
print('\nSelected forgiveness profiles:')
print(line.iloc[[100,170,180,190,200]][['b','return1','regret1','entrycost','cc_cost','allD_value']].to_string(index=False,float_format=lambda x:f'{x:.8g}'))
print('\nFinite MLP realizations:')
realizations=pd.read_csv(n/'finite_mlp_realizations.csv')
print(realizations.to_string(index=False,float_format=lambda x:f'{x:.7g}'))

# %% [markdown]
# **Executed output**
# 
# ```text
# {
#   "discount": 0.9,
#   "deterministic_profiles": 64,
#   "locally_stable": 9,
#   "locally_stable_exploitable": 5,
#   "formula_profiles": 9595,
#   "formula_error": 1.2878587085651816e-14,
#   "forgiveness_threshold": 0.8888888888888888,
#   "nashconv_right_slope_fd": 1.9999990001906554,
#   "nashconv_left_slope_fd": 0.0,
#   "slope_fd_step": 1e-06,
#   "nashconv_right_slope_exact": 2.0,
#   "isolated_defection_value": 2.6315789473684212,
#   "allD_value_at_b1": 3.1052631578947367,
#   "direct_path_min": 2.842792398760888,
#   "direct_path_min_t": 0.196,
#   "flat_detour_min": 2.9999999999999947,
#   "phase_profiles": 6561,
#   "stable_exploitable_phase_count": 399,
#   "general_formula_profiles": 26244,
#   "general_formula_max_error": 2.398081733190338e-14,
#   "numpy": "2.3.5",
#   "torch": "2.15.0+cpu",
#   "threads": 1,
#   "affinity": [
#     2
#   ]
# }
# 
# Selected forgiveness profiles:
#    b  return1       regret1  entrycost   cc_cost  allD_value
#  0.5        3 8.8817842e-16 0.36842105 3.3157895   2.5172414
# 0.85        3 4.4408921e-16 0.36842105 3.3157895   2.9603399
#  0.9        3   0.011049724 0.36842105 3.3157895   3.0110497
# 0.95        3   0.059299191 0.36842105 3.3157895   3.0592992
#    1        3    0.10526316 0.36842105 3.3157895   3.1052632
# 
# Finite MLP realizations:
#    b  tremble  return1      regret1  cc_occupancy   field_norm  parameter_norm
#  0.5     0.01 2.920339   0.04966137     0.8462496    0.4793215        17.35599
#  0.5   0.0001 2.999003 0.0006973501      0.998006   0.01500523        34.35108
#  0.5    1e-06  2.99999 6.999734e-06       0.99998 0.0002261338        51.40574
#  0.5    1e-08        3 6.999998e-08     0.9999998 3.014756e-06        68.48423
# 0.95     0.01 2.923871    0.1433013     0.8519318    0.4551725        18.19683
# 0.95   0.0001 2.999003   0.06037432      0.998007    0.0152273        34.78349
# 0.95    1e-06  2.99999   0.05930997       0.99998 0.0002277577        51.69569
# 0.95    1e-08        3    0.0592993     0.9999998 3.026979e-06        68.70214
# ```
# 
# Consider p=(1,1,a,1,b), q=(1,1,1,a,b), in global state order
# initial,CC,CD,DC,DD. All these pairs cooperate forever. Yet local deterrence requires
# a<1−2/(3δ), while global Nash also requires a+b≤2−1/δ. The local test misses a
# separate diagonal boundary in unvisited response coordinates.
# 
# At δ=.9,a=0, increasing b through8/9 leaves self-play payoff3 and both normal
# entry costs unchanged, but persistent defection becomes profitable. A direct
# policy slice appears to have a value barrier; rewriting unvisited responses first
# gives a flat detour and then monotonic improvement. The complete best-response
# formula is checked by enumeration, not inferred from all-D alone. “Stable” here
# means strict normal deterrence plus neutral tangents, not an isolated attractor.
# Exact endpoint probabilities are policy-boundary idealizations; finite MLP
# embeddings approximate them with explicitly recorded trembles.

# %%
# Causal hypothesis: peaceful learning weakens unused punishment
main=pd.read_csv(OUT/'kernel'/'summary.csv')
print('Six discovery seeds per row:')
print(main.to_string(index=False,float_format=lambda x:f'{x:.7g}'))
held=analysis.heldout_table()
print('\nTwenty fresh confirmation seeds per row:')
print(held.to_string(index=False,float_format=lambda x:f'{x:.7g}'))

# %% [markdown]
# **Executed output**
# 
# ```text
# Six discovery seeds per row:
#  rho  discount   cc_mean  cooperative  mean_regret  median_regret   max_regret
#    0       0.6 0.9998625            6 5.086145e-05   5.075776e-05 5.143701e-05
#    0       0.9 0.9999577            6  6.39488e-05   6.399248e-05 6.414703e-05
#    0      0.98 0.9999112            6 3.781161e-05   3.773123e-05 3.949396e-05
#  0.5       0.6 0.9997872            6 5.435365e-05   5.421804e-05 5.518667e-05
#  0.5       0.9 0.9998796            6   0.08868495    6.76168e-05    0.3683759
#  0.5      0.98 0.9998798            6 4.678378e-05   4.683068e-05 4.733466e-05
#    1       0.6 0.9996376            6 7.581211e-05   7.582809e-05 7.602991e-05
#    1       0.9 0.9996543            6    0.2444138      0.1897277     0.613309
#    1      0.98  0.992679            6     0.013825    0.007216423   0.04842448
# 
# Twenty fresh confirmation seeds per row:
#            metric  discount  n  cooperation  mean_regret  median_regret   max_regret  vulnerable  repair_rounds
#         decoupled       0.6 20     0.999863  5.07357e-05   5.071933e-05 5.120478e-05           0       2779.225
#          ordinary       0.6 20    0.9996341 7.581847e-05   7.587638e-05 7.639714e-05           0       80.48933
#         decoupled       0.9 20    0.9999578 6.406338e-05   6.378733e-05 6.762288e-05           0       796.3493
# negative coupling       0.9 20    0.9999572  6.81336e-05   6.807375e-05 6.876961e-05           0       57562.86
#          ordinary       0.9 20    0.9997947   0.07284704   9.379412e-05    0.9048542           6       7.493334
#         decoupled      0.98 20    0.9999117 3.761947e-05   3.783703e-05 3.892152e-05           0       3.002875
# negative coupling      0.98 20    0.9999454 5.826801e-05   4.313057e-05 9.114906e-05           0       10696.89
#          ordinary      0.98 20    0.9713937  0.005228486    0.001236274   0.03971515           4       125.2303
# ```
# 
# Decoupling histories keeps all60 confirmation pairs cooperative with regret
# below6.8e-5 across three discounts. Ordinary gradients also often work, but leave a
# minority of cooperative yet highly exploitable policies. At δ=.9, the confirmation mean
# gap is about.07285 under ordinary updates versus.000064 under decoupling. Discovery
# seeds overstated the typical ordinary gap (.2444); the held-out distribution matters.
# 
# The hypothesis is causal within this model: same initial MLPs, game, rewards,
# training duration, and all trainable weights; changed update geometry. It is not
# evidence that this intervention is universally superior in arbitrary games.

# %%
# Locate the causal transfer before the boundary crossing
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

# %% [markdown]
# **Executed output**
# 
# ```text
#  seed  opponent_player  step        cc  allD_return  onpath_share
#     5                1    61  0.988451     3.005953     0.8039294
#     4                1    99 0.9913282     3.002179     0.8632706
#     1                2   101 0.9922015      3.00086     0.8237245
#     2                1   109 0.9925309     3.003145     0.8258519
#     3                1   122 0.9928967     3.000686     0.8579281
#     0                2   192 0.9947242     3.000495     0.8767472
#     2                2   597 0.9972439     3.000306       1.01576
#     3                2   720 0.9973747      3.00066      1.020922
#     1                1   806  0.997961      3.00013      1.145266
#     0                1  1228 0.9981733     3.000267      1.237401
#     4                2  1457 0.9981715     3.000267      1.323196
#     5                2  8917 0.9994175     3.000095      1.774053
# Range of integrated onpath share: 0.8039294101733151 1.7740533265154654
# Finite-step relative residual range: 0.023181804986224526 0.06090778036413498
# Decoupled crossings in main experiment: 0
# ```
# 
# For a cooperative-start opponent, define x=P(C after being exploited) and
# y=P(C after DD). All-D beats payoff3 exactly when x+y>2−1/δ. For imperfect starts,
# the full exact formula is J_D=1+4[(1−δ)a+δy]/[1−δ(x−y)].
# 
# At the recorded crossings, roughly80–88% of the accumulated first-order drift in x+y came
# from the start/CC gradient components transported through off-diagonal kernel
# entries. These histories are where the agents mostly cooperate. Thus the drift
# toward exploitable forgiveness is not merely correlated with cooperation training;
# the update decomposition identifies its source, and removing that transfer
# prevents crossing in these runs.
# The integrated first-order drift differs from the actual finite-step score change
# by2.3–6.1% at these crossings; the attribution is not an exact finite-step partition.
# 
# These events cross the cooperative benchmark3, **not necessarily the first instant
# all-D exceeds the current asymmetric self-play payoff**. All-D is only one deviation;
# final exploitability always uses the exact unrestricted best response.

# %%
# Stronger control: change coordinates, preserve the entire MLP policy class
for label,folder in [('discovery','fixed_metric'),('confirmation','fixed_metric/heldout')]:
    print(label)
    print(pd.read_csv(OUT/folder/'summary.csv').to_string(index=False,float_format=lambda x:f'{x:.7g}'))

# %% [markdown]
# **Executed output**
# 
# ```text
# discovery
#                   method  discount   cc_mean  mean_regret   max_regret  cooperative
#               fixed_full       0.9 0.9999567   6.5023e-05 6.597266e-05            6
#               fixed_full      0.98 0.9999123 3.834674e-05 4.015327e-05            6
# fixed_parameter_diagonal       0.9 0.9998346   0.01542074   0.04220516            6
# fixed_parameter_diagonal      0.98 0.9752256   0.04740678    0.2548573            6
#                 ordinary       0.9 0.9996543    0.2444138     0.613309            6
#                 ordinary      0.98  0.992679     0.013825   0.04842448            6
# confirmation
#                   method  discount   cc_mean  mean_regret   max_regret  cooperative
#               fixed_full       0.9 0.9999568 6.527773e-05 6.916565e-05           20
# fixed_parameter_diagonal       0.9 0.9997838    0.3340857     1.050783           20
#                 ordinary       0.9 0.9997947   0.07284704    0.9048542           20
# ```
# 
# Let K₀=J₀J₀ᵀ and
# P₀=J₀ᵀK₀⁻¹diag(K₀)K₀⁻¹J₀ + I−J₀ᵀK₀⁻¹J₀.
# P₀ is positive definite. Writing P₀=LLᵀ, ordinary gradient ascent in coordinates
# θ=θ₀+Lu is exactly the fixed preconditioned update θ←θ+ηP₀∇θJ. This preserves
# the full policy class and initial policy; it is stronger than a dynamic-metric test.
# 
# All20 confirmation pairs in the fixed-coordinate condition retain very low regret.
# A parameter-wise diagonal step-size control does not reproduce that protection.
# Its confirmation mean is actually worse than ordinary training, so this is not
# a generic “preconditioning helps” result. The specific correlations matter.
# 
# An invertible affine coordinate change preserves intrinsic local-volume exponents
# where they are defined, but changes Euclidean learning trajectories. Isotropic
# finite-temperature sampling in the new coordinates changes the prior and is not
# an invariant LLC measurement. These finite sigmoid checkpoints are not certified
# finite-parameter local minima.

# %%
# Qualitative behavior: punishment duration and selective repair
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

# %% [markdown]
# **Executed output**
# 
# ```text
#            metric  discount  n  cooperation   mean_regret  repair_rounds
#         decoupled       0.6 20   0.99986296 5.0735696e-05      2779.2245
#          ordinary       0.6 20   0.99963415 7.5818474e-05      80.489332
#         decoupled       0.9 20   0.99995778 6.4063377e-05      796.34929
# negative coupling       0.9 20   0.99995719 6.8133598e-05      57562.859
#          ordinary       0.9 20   0.99979471   0.072847044      7.4933341
#         decoupled      0.98 20   0.99991171 3.7619467e-05      3.0028753
# negative coupling      0.98 20   0.99994539 5.8268013e-05      10696.894
#          ordinary      0.98 20   0.97139372  0.0052284862      125.23027
# 
# Three discovery seeds per discount, decoupled geometry:
#  rho  discount        cc       regret  forgive_exploitation  repair_DD  repair_rounds
#    0      0.75 0.9999404 5.669269e-05            0.04052144 0.02450701       1554.315
#    0       0.8 0.9999487 5.873116e-05            0.04266463 0.02570176       1408.209
#    0      0.85 0.9999543 6.105718e-05            0.04468478 0.02744584       1236.609
#    0       0.9 0.9999579 6.394664e-05            0.04687377 0.03222023       916.9397
#    0      0.92 0.9999586 6.554234e-05            0.04795518 0.03853297        664.303
#    0      0.94 0.9999586 7.278221e-05            0.04923929 0.07296039       228.8864
#    0      0.95 0.9999663 5.105957e-05            0.04735815  0.3036924        25.4222
#    0      0.96 0.9999602 3.246062e-05            0.04052433  0.6204325       5.034213
#    0      0.97 0.9999386 3.488321e-05            0.03342124  0.7501178       3.553851
#    0      0.98 0.9999167 3.729433e-05            0.02767465  0.8137093       3.047463
#    0      0.99 0.9998989 3.859819e-05            0.02368963  0.8495325       2.802997
# discount 0.6 step 0 positive DD gradients 0 of 12
# discount 0.6 step 100 positive DD gradients 0 of 12
# discount 0.6 step 30000 positive DD gradients 0 of 12
# discount 0.9 step 0 positive DD gradients 0 of 12
# discount 0.9 step 100 positive DD gradients 0 of 12
# discount 0.9 step 30000 positive DD gradients 0 of 12
# discount 0.98 step 0 positive DD gradients 0 of 12
# discount 0.98 step 100 positive DD gradients 12 of 12
# discount 0.98 step 30000 positive DD gradients 12 of 12
# ```
# 
# “Cooperative” conceals different responses to mistakes. With policies frozen,
# force CD or DC once, then compute exact expected first return toCC from the
# transient Markov chain. This is an exact first-passage calculation, not a sampled
# trajectory length or a simulation of continued learning after the shock.
# 
# At δ=.9, decoupled agents resemble grim-trigger punishment: little cooperation
# after any defection. At δ=.98, they learn a probabilistic win-stay/lose-shift-like
# repair pattern: retaliation after being exploited remains, while cooperation after
# DD rises strongly. They can both deter exploitation and repair quickly. There is
# therefore no universal punishment-duration/security tradeoff.
# 
# The three-seed discount sweep finds a steep repair crossover around.94–.96, with
# self-play cooperation and regret almost unchanged. This is a finite-training
# crossover, not a proved thermodynamic phase transition. Exact endpoint strategies
# and the large-regret tail vary by seed.

# %%
# Explain the repair crossover with exact continuation geometry
theory=repair_controls(OUT/'repair_theory')
print(json.dumps(theory['summary'],indent=2))
print('\nRepair law control:')
print(theory['repair'].to_string(index=False,float_format=lambda x:f'{x:.8g}'))

# %% [markdown]
# **Executed output**
# 
# ```text
# {
#   "status": "passed",
#   "random_profiles": 500,
#   "seed": 9271,
#   "max_advantage_error": 4.707345624410664e-13,
#   "max_value_gap_error": 1.3322676295501878e-13,
#   "max_recovery_relative_error": 2.7144836476093673e-13,
#   "soft_grim_initial_critical_discount": 1.0144927536231885,
#   "reliable_cooperation_critical_discount": 0.9210526315789475,
#   "affinity": [
#     0
#   ],
#   "scope": "Post-hoc idealized exact-policy mechanisms, not fitted MLP endpoints."
# }
# 
# Selected delayed-repair advantages:
#    a    b  discount  advantage  favors_repair  critical_discount
# 0.95 0.05      0.90  -0.623684          False           1.014493
# 0.95 0.05      0.98  -0.302542          False           1.014493
# 1.00 0.05      0.90  -0.234719          False           0.921053
# 1.00 0.05      0.98   2.993318           True           0.921053
# 
# Shock recovery controls:
#  dd_cooperation  formula_rounds  first_passage_rounds  relative_error
#           0.010    10199.000000          10199.000000    2.714484e-13
#           0.020     2599.000000           2599.000000    2.019155e-13
#           0.035      872.469388            872.469388    2.593063e-14
#           0.050      439.000000            439.000000    1.165355e-14
#           0.100      119.000000            119.000000    7.642813e-15
#           0.200       34.000000             34.000000    4.806613e-15
#           0.500        7.000000              7.000000    0.000000e+00
#           0.820        2.926234              2.926234    0.000000e+00
#           0.950        2.213296              2.213296    2.006461e-16
#           1.000        2.000000              2.000000    0.000000e+00
# {
#   "status": "passed",
#   "random_profiles": 500,
#   "seed": 9271,
#   "max_advantage_error": 4.707345624410664e-13,
#   "max_value_gap_error": 1.3322676295501878e-13,
#   "max_recovery_relative_error": 2.7144836476093673e-13,
#   "soft_grim_initial_critical_discount": 1.0144927536231885,
#   "reliable_cooperation_critical_discount": 0.9210526315789475,
#   "affinity": [
#     0
#   ],
#   "scope": "Post-hoc idealized exact-policy mechanisms, not fitted MLP endpoints."
# }
# 
# Repair law control:
#  dd_cooperation  formula_rounds  first_passage_rounds  relative_error
#            0.01           10199                 10199   2.7144836e-13
#            0.02            2599                  2599   2.0191552e-13
#           0.035       872.46939             872.46939    2.593063e-14
#            0.05             439                   439   1.1653548e-14
#             0.1             119                   119   7.6428126e-15
#             0.2              34                    34   4.8066126e-15
#             0.5               7                     7               0
#            0.82       2.9262344             2.9262344               0
#            0.95       2.2132964             2.2132964   2.0064606e-16
#               1               2                     2               0
# ```
# 
# A tempting explanation failed: the initial DD-cooperation gradient is negative
# at both discounts. Repair is learned only after cooperative continuation becomes
# reliable. For an ideal symmetric two-level policy, with CC cooperation a and bad
# history cooperation b, the conditional advantage of restarting cooperation is
# 
# A_bad=−(1+b)+δb(3a−a²−3b+b²)/[1−δ(a²−b²)].
# 
# It becomes positive iff δ(a²+3ab−4b²)>1+b. At b=.05, improving a from.95 to1
# lowers the required discount from1.01449 (impossible) to.921053. This explains the
# delayed opening of a repair direction. The exact threshold for the heterogeneous
# trained policies differs; their actual gradient sign reversals are measured above.
# At exact a=1, bad histories have zero on-policy occupancy, so a positive conditional
# advantage does not imply a nonzero on-policy gradient.
# 
# For the limiting repair family [1,1,0,0,y], expected recovery is exactly
# H(y)=y⁻²+2y⁻¹−1. Repair requires coordinated cooperation after DD, giving a
# quadratic rare-event bottleneck. The law explains the order-of-magnitude effect;
# the actual heterogeneous MLP recovery times use the full transition matrix.

# %%
# Follow-up falsification: early geometry can leave lasting effects
for label,folder in [('discovery','switch'),('confirmation','switch/heldout')]:
    print(label)
    print(pd.read_csv(OUT/folder/'summary.csv').to_string(index=False,float_format=lambda x:f'{x:.7g}'))

# %% [markdown]
# **Executed output**
# 
# ```text
# discovery
#  switch   cc_mean  regret_mean   regret_max  vulnerable
#       0 0.9999577  6.39488e-05 6.414703e-05           0
#      25 0.9998933  5.81564e-05 6.871325e-05           0
#      50 0.9999035 5.610788e-05 6.796611e-05           0
#     100 0.9999042   0.04314918    0.1298876           3
#     200 0.9998769    0.3291567    0.8688297           3
#     500 0.9998113    0.1678404     1.006684           1
#    3000 0.9999003    0.3954438     1.254235           3
#   30000 0.9996543    0.2444138     0.613309           4
# confirmation
#  switch   cc_mean  regret_mean   regret_max  vulnerable
#       0 0.9999578 6.406338e-05 6.762288e-05           0
#      50 0.9997793    0.1443363    0.8464277           6
#     200 0.9998779    0.1276957     1.139266           4
#    3000 0.9997886    0.1618676      1.07945           5
# ```
# 
# The switch conditions use the decoupled rule after their chosen switch;
# the endpoint controls remain fully ordinary or fully decoupled. Fifty early ordinary updates suffice to leave
# six of20 confirmation pairs exploitable at the final checkpoint, even though
# all remain almost perfectly cooperative. Starting decoupled produces none.
# 
# The discovery set suggested that switching by step50 was safe. Confirmation
# **falsified that cutoff**. Later switching is not monotonically worse, and the
# experiment does not establish a universal critical window or irreversibility.
# The supported conclusion is path dependence: changing later geometry does not
# necessarily undo early off-path responses within the tested training horizon.

# %%
# What the LLC and numerical controls can actually establish
print('Own-regret boundary-chart volume controls:')
print(pd.read_csv(OUT/'neutral'/'data'/'boundary_volume_exponent.csv').to_string(index=False,float_format=lambda x:f'{x:.7g}'))
print('\nHalf-step confirmation (six seeds, equal learning time):')
print(pd.read_csv(OUT/'kernel'/'half_step'/'summary.csv').to_string(index=False,float_format=lambda x:f'{x:.7g}'))

# %% [markdown]
# **Executed output**
# 
# ```text
# Own-regret boundary-chart volume controls:
#   b  epsilon  leading_volume    prefactor  min_normal_cost  reference_regret  local_boundary_exponent
# 0.5    0.001    3.629505e-12 3.629505e-06        0.3339699      8.881784e-16                        2
# 0.5   0.0003    3.266554e-13 3.629505e-06        0.3339699      8.881784e-16                        2
# 0.5   0.0001    3.629505e-14 3.629505e-06        0.3339699      8.881784e-16                        2
# 0.5    3e-05    3.266554e-15 3.629505e-06        0.3339699      8.881784e-16                        2
# 0.5    1e-05    3.629505e-16 3.629505e-06        0.3339699      8.881784e-16                        2
#   1    0.001    3.957367e-12 3.957367e-06        0.3077092         0.1052632                        2
#   1   0.0003     3.56163e-13 3.957367e-06        0.3077092         0.1052632                        2
#   1   0.0001    3.957367e-14 3.957367e-06        0.3077092         0.1052632                        2
#   1    3e-05     3.56163e-15 3.957367e-06        0.3077092         0.1052632                        2
#   1    1e-05    3.957367e-16 3.957367e-06        0.3077092         0.1052632                        2
# 
# Half-step confirmation (six seeds, equal learning time):
#  rho  discount   cc_mean  cooperative  mean_regret  median_regret   max_regret
#    0       0.9 0.9999579            6 6.408551e-05   6.382249e-05 6.613099e-05
#    1       0.9 0.9993629            6   0.08660281     0.07690253    0.2080904
# ```
# 
# On the cooperative policy boundary, own regret relative to a strict normal
# local minimum has two positive linear inward directions and three neutral off-path
# directions. Its local sublevel-volume exponent is2 on both the globally Nash and
# the globally exploitable side. The printed volume values evaluate this derived
# asymptotic formula; they are not independent empirical estimates of the exponent.
# 
# Along shared forgiveness, total regret instead has a flat Nash region followed
# by a kink. The right slope at its boundary is exactly2 in the derived a=0 family;
# the local exponent of that one-dimensional slice is0 because a positive-volume
# half-neighborhood already has zero regret. Neither is a measured neural LLC at
# finite sigmoid weights. These controls show precisely what local degeneracy can
# miss: the useful exit may lie along a neutral direction, and the learning metric
# decides whether training reaches it.
# 
# The smaller-step control retains the ordinary-versus-decoupled vulnerability
# difference, but changes its magnitude. No numerical universality is claimed.

# %%
# Figures, evidence, and the bounded novelty claim
paths=analysis.make_figures()
print('Saved figures:',*[str(p) for p in paths],sep='\n')
print('Exact data/specifications:',OUT)
print('Full recomputation: .venv/bin/python experiments/run_deep_pd_experiments.py')
print('Literature audit: experiments/14_literature_and_theory.md')

# %% [markdown]
# **Executed output**
# 
# ```text
# Saved figures:
# /home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/results/14_geometry_mechanisms/figures/causal_geometry_behavior.png
# /home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/results/14_geometry_mechanisms/figures/punishment_duration.png
# Exact data/specifications: /home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/results/14_geometry_mechanisms
# Full recomputation: .venv/bin/python experiments/run_deep_pd_experiments.py
# Literature audit: experiments/14_literature_and_theory.md
# ```
# 
# The candidate finding is **geometry-selected counterfactual behavior**:
# cross-history update coupling can change punishment duration, selective repair,
# and latent exploitability while peaceful play stays almost the same. Exact
# regret boundaries, source decomposition, same-class coordinate controls, fresh
# seeds, and shock tests jointly support that mechanism in this small game.
# 
# Known ingredients are credited: [POLA](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a882dab38011264d2ca8dba3cca9faf1-Abstract.html)
# already establishes parameterization-dependent cooperation;
# [Lyle et al.](https://proceedings.mlr.press/v162/lyle22a.html) study cross-state gradient interference;
# [Vinitsky et al.](https://journals.sagepub.com/doi/full/10.1177/26339137231162025)
# already suggest punishment forgetting. Grim trigger and win-stay/lose-shift are
# classical strategies. We did not locate this precise causal combination in the
# targeted search; that does not prove priority or establish publishable novelty.
# 
# Limits: one payoff matrix, memory-one MLPs, an explicitly reciprocal initialization,
# exact gradients, selected discount factors, and a specialized metric intervention
# that uses the full five-state Jacobian. These are mechanisms worth investigating,
# not claims about human morality or large language-model agents.
