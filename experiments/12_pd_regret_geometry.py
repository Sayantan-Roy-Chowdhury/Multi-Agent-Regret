# %% [markdown]
# # 12 · Neural Prisoner's Dilemma: behavior, regret geometry, and LLC
# 
# The motivating notebook is `11_llc_game_type.ipynb`. Its strongest idea is to
# compare joint and frozen-player localized regret estimates. Here we test that
# idea outside the original grid game, including counterexamples to overly broad
# game-type labels. These are exact expected-payoff gradients, not sampled RL.
# 
# Each player has a separate **1 → 8 tanh → 1 sigmoid MLP**, 25 trainable parameters,
# with constant input 1. All parameters train. Actions are C/D for the PD games.
# Eight identical initial seeds are reused across games. Training uses 4,000
# simultaneous updates at eta .2, with payoffs divided by a common game payoff range.
# The extragradient control uses two field evaluations per update.
# 
# **Hypotheses fixed before the main run:** (1) potential geometry need not produce
# cooperation; (2) general-sum PD can exhibit either or both additivity identities;
# (3) rotation alone does not imply cycles; (4) saturation can hide high regret;
# (5) regret cusps and smooth flat minima require different local-volume exponents.
# The temptation sweep and quadratic comparison are mechanistic follow-ups.
# 
# We call b(E[f]−f*) a **localized energy proxy** unless a valid local minimum and
# appropriate asymptotic regime are established. Negative values measure downhill
# drift, not negative complexity. Finite sigmoid weights never realize exact pure
# PD equilibrium. Nonsmooth regret exponents are explicitly distinguished from
# the analytic-loss LLC of singular learning theory.
# 
# Run this file in VS Code using `# %%` cells or open the accompanying executed
# `.ipynb`. Every code cell is followed by its captured output and interpretation.
# The default uses saved results; `--recompute` repeats the experiments. CPU affinity
# is restricted to at most four available cores; numerical libraries use one thread.

# %%
# Setup and exact evaluator checks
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

# %% [markdown]
# **Executed output**
# 
# ```text
# {'max_gradient_error': 2.9321579886332216e-12, 'parameters_per_agent': 25, 'games': 5}
# Torch threads: 1 ; allowed cores: [0]
# Raw PD payoff matrices: ([[3, 0], [5, 1]], [[3, 5], [0, 1]])
# ```
# 
# The MLP gradients agree with closed-form policy gradients and finite differences.
# Both players' regrets use the same payoff normalization, preserving strategic
# interaction identities. Input-weight/bias redundancy and the single output per
# player deliberately make parameter space much larger than behavioral space.

# %%
# Experiment A: learn five games from the same initial weights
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

# %% [markdown]
# **Executed output**
# 
# ```text
#                                  median_nashconv  min_nashconv  max_nashconv  median_J1  median_J2
# game              method                                                                          
# asymmetric_pd     simultaneous          0.001613      0.001494      0.001746   1.014209   1.018898
# coordination      simultaneous          0.001520      0.001430      0.001580   0.998479   0.998479
# donation_pd       simultaneous          0.001622      0.001503      0.001749   0.006585   0.006080
# matching_pennies  extragradient         0.013505      0.007782      0.030789   0.000020  -0.000020
#                   simultaneous          0.513815      0.209782      0.685235  -0.019766   0.019766
# prisoners_dilemma simultaneous          0.001612      0.001494      0.001743   1.012146   1.011442
# Coordination conventions: action 0 5 ; action 1 3
# PD cooperation probabilities:
#  seed        p        q
#     0 0.003821 0.004093
#     1 0.003460 0.003984
#     2 0.003791 0.003893
#     3 0.004308 0.003868
#     4 0.003808 0.003913
#     5 0.004007 0.004430
#     6 0.004092 0.004585
#     7 0.004155 0.003983
# ```
# 
# Potential games can converge to socially poor behavior: all eight standard
# PD runs approach mutual defection, with payoff near 1 rather than the cooperative
# payoff 3. Coordination chooses both conventions. Matching pennies remains
# exploitable under simultaneous gradients; extragradient reduces the median final
# gap substantially. This is an optimizer comparison at equal updates, not equal
# field-evaluation cost, and does not establish universal convergence.

# %%
# Experiment B: regret cross-curvature identifies strategic interactions
geometry=e.geometry(states) if RECOMPUTE or not (OUT/'data'/'geometry.csv').exists() else pd.read_csv(OUT/'data'/'geometry.csv')
print(geometry[geometry.step==0].groupby('game')[['cross_sum','cross_diff','anti_norm','rotation_fraction']].median().to_string(float_format=lambda x:f'{x:.6g}'))
print('Maximum exact cross-Hessian identity error:',geometry.cross_identity_error.max())
for game in ['prisoners_dilemma','asymmetric_pd']:
    d=training[(training.game==game)&(training.method=='simultaneous')]
    monotone=sum(bool((g.sort_values('step')[['p','q']].diff().dropna()<=1e-12).all().all()) for _,g in d.groupby('seed'))
    print(game,': monotonically decreasing cooperation at recorded checkpoints',monotone,'/ 8')

# %% [markdown]
# **Executed output**
# 
# ```text
#                    cross_sum  cross_diff   anti_norm  rotation_fraction
# game                                                                   
# asymmetric_pd      0.0380788   0.0126929  0.00897525          0.0482977
# coordination         0.30463           0 1.29679e-17        5.23858e-17
# donation_pd       4.2406e-18 3.07816e-18 7.16584e-18        4.46789e-17
# matching_pennies           0     0.30463    0.215406           0.903966
# prisoners_dilemma   0.030463 3.26711e-18 9.56415e-18        5.02495e-17
# Maximum exact cross-Hessian identity error: 2.775557561562892e-17
# prisoners_dilemma : monotonically decreasing cooperation at recorded checkpoints 8 / 8
# asymmetric_pd : monotonically decreasing cooperation at recorded checkpoints 8 / 8
# ```
# 
# For payoff interaction coefficients c₁ and c₂,
# H₁₂(R₁+R₂)=−(c₁+c₂)∇p∇qᵀ/scale and
# H₁₂(R₁−R₂)=−(c₁−c₂)∇p∇qᵀ/scale.
# The learning-field antisymmetric cross-block is proportional to c₁−c₂.
# 
# Standard PD has zero rotational component: it is an exact potential game despite
# conflicting social incentives. Donation PD has both regret combinations separable:
# it is both potential and strategically equivalent to zero-sum, although its actual
# payoffs are not zero-sum. Thus notebook 11's literal labels do not generalize.
# Asymmetric PD has nonzero rotation but still defects. In continuous gradient flow,
# dp/dt=(advantage of C)‖∇p‖²/scale<0, which rules out interior recurrent orbits here.
# Parameter Hessian rank at a nonstationary point also contains policy-map curvature;
# it must not be interpreted as the number of independent strategic directions.

# %%
# Experiment C: flip regret curvature without changing the dilemma
temptation=run_sweep(OUT,recompute=RECOMPUTE)
print(temptation.to_string(index=False,float_format=lambda x:f'{x:.8g}'))

# %% [markdown]
# **Executed output**
# 
# ```text
#   T   c  probability_space_NashConv_cross  median_final_p  median_final_q  median_final_nashconv  nonmonotonic_seeds     anti_norm     cross_sum    cross_diff
# 3.2 0.8                              -0.5    0.0025324454    0.0025802289           0.0016233135                   0 5.1810037e-18   0.036372004 3.7884834e-18
#   4   0                                -0    0.0031570655     0.003213397           0.0016216696                   0  7.346682e-18 4.5100401e-19 1.2806052e-18
#   5  -1                               0.4    0.0039143506    0.0039837385           0.0016117174                   0 8.6374215e-18   0.029097603 2.4215219e-18
# ```
# 
# With R=3, S=0, P=1, varying temptation T through 4 changes the sign of
# NashConv's mixed curvature. All three games retain strictly dominant defection
# and almost the same final regret. Geometry is informative about interaction, but
# the sign of a cross-curvature alone does not determine the learned outcome.

# %%
# Experiment D: joint and frozen-player localized energy
if RECOMPUTE or not (OUT/'data'/'localized_energy.csv').exists():
    energy,interactions=e.llc_experiments(states)
else:
    energy=pd.read_csv(OUT/'data'/'localized_energy.csv')
    interactions=pd.read_csv(OUT/'data'/'interactions.csv')
print('Joint NashConv proxies at seed 0 (eight independent chains):')
print(energy[(energy.setting=='main')&(energy.f=='sum')&(energy.block=='joint')][['game','step','f_star','proxy','se','half_shift']].to_string(index=False,float_format=lambda x:f'{x:.7g}'))
print('\nInteraction: I = joint - player 1 only - player 2 only')
print(interactions[(interactions.setting=='main')&(interactions.step==0)][['game','f','I','I_se','I_max_abs','step_gap']].to_string(index=False,float_format=lambda x:f'{x:.7g}'))

# %% [markdown]
# **Executed output**
# 
# ```text
# Joint NashConv proxies at seed 0 (eight independent chains):
#              game  step      f_star       proxy           se   half_shift
# prisoners_dilemma     0   0.3978603   -3.027225   0.05927337   -0.2396019
# prisoners_dilemma  4000 0.001589121 0.002170931 0.0003352987 -0.001347959
#       donation_pd     0   0.3083564  -0.9993392   0.03462669   -0.1387961
#       donation_pd  4000   0.0015993 0.002208287 0.0003341429 -0.001336497
#      coordination     0   0.1885254    -7.17378    0.1129685   -0.3337162
#      coordination  4000 0.001515664  0.00320481 0.0005493412  0.001116352
#  matching_pennies     0   0.2334257    -12.7196   0.08823123   -0.2370577
#  matching_pennies  4000    0.605014   -7.878039   0.09122841   -0.3732589
#     asymmetric_pd     0   0.3945399   -3.390347   0.06226247   -0.2522403
#     asymmetric_pd  4000 0.001592201 0.002173698 0.0003399598 -0.001384643
# 
# Interaction: I = joint - player 1 only - player 2 only
#              game    f             I         I_se    I_max_abs     step_gap
# prisoners_dilemma  sum     0.1429289  0.003685002    0.1603402  0.007025362
# prisoners_dilemma diff  5.453971e-15 2.336202e-15 1.526557e-14 3.885781e-16
#       donation_pd  sum  6.245005e-15 2.718341e-14 1.221245e-13 2.775558e-16
#       donation_pd diff -7.771561e-15 2.721361e-15 1.498801e-14 2.775558e-16
#      coordination  sum     -2.371559   0.04505351     2.591912   0.06332487
#      coordination diff  2.331468e-15 3.339908e-15 1.509903e-14 2.220446e-16
#  matching_pennies  sum  2.065015e-14 2.212167e-14 1.154632e-13 2.775558e-17
#  matching_pennies diff      4.179293   0.06213212     4.404276    0.1267477
#     asymmetric_pd  sum     0.1998381   0.00485656    0.2228368  0.009217482
#     asymmetric_pd diff   0.002193694 0.0006508746  0.004541209  0.001055883
# ```
# 
# The sampler follows notebook 11: b=100, gamma=100, step .001,
# 1,000 burn-in steps and 3,000 retained steps, eight chains. Each chain's noise is
# shared between joint and frozen-player configurations. The saved SE is across
# independent chains; `half_shift` compares retained halves as a drift diagnostic.
# 
# The predicted additive combinations cancel at numerical precision, including PD's
# regret difference and both donation-PD combinations. This tests factorization of
# the localized sampling problem. A near-zero interaction by itself is not a proof
# of separability; saturation or cancellation can hide interactions. Initial PD
# proxies are negative because the reference is on a slope. Small positive endpoint
# proxies do not establish a finite-weight Nash minimum or an asymptotic LLC.

# %%
# Experiment E: sampler sensitivity and a local quadratic explanation
quad=e.quadratic_predictions(states)
comparison=quad.merge(energy[(energy.setting=='main')&(energy.f=='sum')&(energy.block=='joint')][['game','step','proxy','se']],on=['game','step'])
print(comparison[['game','step','proxy','se','quadratic_ula','drift','curvature']].to_string(index=False,float_format=lambda x:f'{x:.7g}'))
print('\nStep-size/localization sensitivity at initialization:')
print(energy[(energy.step==0)&(energy.f=='sum')&(energy.block=='joint')][['game','setting','proxy','se','half_shift']].to_string(index=False,float_format=lambda x:f'{x:.7g}'))

# %% [markdown]
# **Executed output**
# 
# ```text
#              game  step       proxy           se  quadratic_ula         drift   curvature
# prisoners_dilemma     0   -3.027225   0.05927337      -3.034547     -2.951363 -0.08190723
# prisoners_dilemma  4000 0.002170931 0.0003352987    0.002915965 -0.0002130748 0.003050739
#       donation_pd     0  -0.9993392   0.03462669     -0.9770158    -0.9375506 -0.03872051
#       donation_pd  4000 0.002208287 0.0003341429    0.002958502 -0.0002159782 0.003095043
#     asymmetric_pd     0   -3.390347   0.06226247      -3.409312     -3.318598 -0.08936531
#     asymmetric_pd  4000 0.002173698 0.0003399598    0.002897873 -0.0002135344 0.003033547
# 
# Step-size/localization sensitivity at initialization:
#              game     setting      proxy         se  half_shift
# prisoners_dilemma        main  -3.027225 0.05927337  -0.2396019
#       donation_pd        main -0.9993392 0.03462669  -0.1387961
#      coordination        main   -7.17378  0.1129685  -0.3337162
#  matching_pennies        main   -12.7196 0.08823123  -0.2370577
#     asymmetric_pd        main  -3.390347 0.06226247  -0.2522403
# prisoners_dilemma   half_step  -2.975649 0.05697675  0.06376989
# prisoners_dilemma finer_local    -29.499  0.1924172  -0.7475819
#       donation_pd   half_step -0.9653198 0.03357883  0.04574097
#       donation_pd finer_local  -9.493674   0.112555  -0.4298879
#  matching_pennies   half_step  -12.60848  0.1164916   0.3406251
#  matching_pennies finer_local  -136.9364  0.2642445    -0.52948
# ```
# 
# For local gradient g and Hessian H, precision is Q=bH+gamma I.
# The Gaussian mean shift is −bQ⁻¹g. We compare the exact quadratic drift-plus-curvature
# formula with sampling, including the known ULA discretization covariance. The
# negative initial signal is mostly downhill drift, while the low-regret endpoint
# has a much smaller curvature contribution. This comparison assumes the local
# quadratic approximation remains accurate; it is not used at best-response cusps.
# 
# Halving the step also doubles burn-in and draws, preserving simulated Langevin
# time. A second setting uses b=gamma=1,000. Dependence on localization is expected
# for these finite-resolution statistics. Neither these checks nor across-chain
# SEs establish asymptotic LLC convergence or complete mixing.

# %%
# Experiment F: a highly cooperative plateau can be strategically bad
if RECOMPUTE or not (OUT/'data'/'saturation.csv').exists():
    saturation,saturation_energy=e.saturation(states)
else:
    saturation=pd.read_csv(OUT/'data'/'saturation.csv')
    saturation_energy=pd.read_csv(OUT/'data'/'saturation_energy.csv')
print(saturation[saturation.step.isin([0,1500])].to_string(index=False,float_format=lambda x:f'{x:.8g}'))
print('\nLocalized NashConv estimates at the two original reference policies:')
print(saturation_energy[(saturation_energy.f=='sum')&(saturation_energy.block=='joint')][['condition','f_star','proxy','se','grad_norm']].to_string(index=False,float_format=lambda x:f'{x:.8g}'))

# %% [markdown]
# **Executed output**
# 
# ```text
#             condition  step            p            q     nashconv    field_norm
# saturated_cooperation     0    0.9999999    0.9999999   0.79999988 6.5285319e-08
# saturated_cooperation  1500    0.9999999    0.9999999   0.79999988 6.5286352e-08
#     flattened_restart     0   0.83366247   0.83366247   0.61146223   0.080102629
#     flattened_restart  1500  0.011613067  0.012335966   0.00484711  0.0043179938
#     trained_defection     0 0.0038214798 0.0040928416 0.0015891206  0.0014554243
#     trained_defection  1500 0.0027277837  0.002914894  0.001131716  0.0010434698
# 
# Localized NashConv estimates at the two original reference policies:
#             condition       f_star          proxy            se     grad_norm
# saturated_cooperation   0.79999988 -1.3280035e-07 3.4827873e-08 9.7927976e-08
#     trained_defection 0.0015891206   0.0021709305 0.00033529871  0.0014611533
# ```
# 
# We deliberately initialize both MLPs at cooperation probability 1−10⁻⁷.
# This is a constructed saturation control, not an outcome discovered by the main
# runs. It has near-maximal PD regret but tiny weight gradients and a tiny localized
# energy. Scaling output weights and biases by .1 changes the starting policy and
# restores usable gradients; subsequent training approaches defection. This supports
# a representational accessibility mechanism. It does not improve welfare, and it
# is not a same-policy optimizer intervention. Finite continuation alone is not
# proof that the unmodified plateau can never be escaped.

# %%
# Experiment G: a corner and a flat minimum have different exponents
controls=run_controls(OUT)
print(controls[(controls.gamma==100)&controls.n_beta.isin([100.,1e6])][['objective','n_beta','finite_temperature_energy','local_volume_exponent']].to_string(index=False,float_format=lambda x:f'{x:.8g}'))
print('Figure:',OUT/'figures'/'llc_controls.png')

# %% [markdown]
# **Executed output**
# 
# ```text
#                 objective  n_beta  finite_temperature_energy  local_volume_exponent
# matching_pennies_nashconv     100                  1.9618647                      2
# matching_pennies_nashconv 1000000                          2                      2
#          squared_nashconv     100                 0.75448045                      1
#          squared_nashconv 1000000                 0.99996667                      1
#          smooth_quadratic     100                 0.66666667                      1
#          smooth_quadratic 1000000                    0.99995                      1
#      quartic_flat_minimum     100                 0.04673163                    0.5
#      quartic_flat_minimum 1000000                 0.48343517                    0.5
# Figure: /home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/results/12_pd_regret_geometry/figures/llc_controls.png
# ```
# 
# For matching pennies, p=½+x and q=½+y give normalized NashConv=|x|+|y|.
# Its sublevel area scales as epsilon²: exponent 2. Squaring NashConv changes the
# exponent to 1; a smooth quartic x⁴+y⁴ has exponent ½. These deterministic
# quadrature controls avoid MCMC uncertainty. The cusp Hessian is undefined at the
# minimum and zero away from the kinks, whereas the quartic Hessian is zero at its
# minimum. A zero Hessian therefore does not imply a zero local-volume exponent.
# These are exact policy-space exponents, not empirical neural LLC estimates.
# At a regular MLP policy map the nuisance parameter directions preserve the local
# exponent, but finite-temperature weight-space localization need not match the
# policy-space numbers.

# %%
# Visual synthesis and saved evidence
e.figures(training,geometry,energy,interactions,saturation)
print('Saved figures:',OUT/'figures')
print('All tables, settings, and selected weights:',OUT/'data')
print('Further experiment: 13_repeated_pd_geometry.py / .ipynb')

# %% [markdown]
# **Executed output**
# 
# ```text
# Saved figures: /home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/results/12_pd_regret_geometry/figures
# All tables, settings, and selected weights: /home/sayantanrc/Documents/Iliad Intensive/Multi Agent Regret/experiments/results/12_pd_regret_geometry/data
# Further experiment: 13_repeated_pd_geometry.py / .ipynb
# ```
# 
# The evidence supports three distinct ingredients: strategic interaction
# (cross-player derivatives), accessibility of useful policy changes (policy-map
# saturation and history occupancy), and the local shape of the chosen regret loss
# (smooth curvature versus kinks). A single LLC-style number conflates these.
# 
# Limitations: small exact-payoff MLP games, eight training seeds, primarily seed 0
# for expensive Langevin comparisons, no sampled trajectories, and no claim about
# language-model agents. The original notebook's 906-parameter grid game has extra
# navigation and occupancy bottlenecks absent from a one-shot game. For history
# effects and cooperation see experiment 13. Sources:
# [Lau et al., LLC](https://proceedings.mlr.press/v258/lau25a.html),
# [Balduzzi et al., differentiable games](https://arxiv.org/abs/1802.05642),
# and the exact derivations in `pd_theory_notes.md`.
