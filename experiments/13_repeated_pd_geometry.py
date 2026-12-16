# %% [markdown]
# # 13 · Repetition changes the geometry of the Prisoner's Dilemma
#
# **Question.** A one-shot PD is a potential game, despite its conflicting interests.
# Does conditioning on past play create rotational learning geometry, and does
# repetition alone make independent MLP agents discover cooperation?
#
# This is an exploratory extension of notebook 11. All rewards and best responses
# are exact; all MLP weights train by simultaneous own-return gradient ascent.
# Returns and regrets use normalized discounted *stage-payoff units*.
# We compare random initialization to an explicitly cooperative, soft-grim prior.
# This is a basin-accessibility experiment, not evidence that cooperation emerges
# from random initialization. Six paired seeds per condition.

# %%
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/mpl-repeated-pd')
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
if hasattr(os, 'sched_getaffinity'):
    available=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,available[:1])
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
if not (HERE/'repeated_pd.py').exists(): HERE=HERE/'experiments'
sys.path.insert(0,str(HERE))
from repeated_pd import *
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass
OUT=HERE/'results'/'13_repeated_pd_geometry'
for sub in ['data','figures']: (OUT/sub).mkdir(parents=True,exist_ok=True)
CONFIG=dict(seeds=list(range(6)),discounts=[0.,.4,.6,.9,.98],initializations=['random','reciprocal'],
            steps=3000,learning_rate=.3,checkpoints=[0,100,500,1500,3000],width=WIDTH,
            parameters_per_player=D,training='simultaneous exact own-return gradient ascent',
            reward_normalization='(1-discount) discounted sum',cpu_threads=1)
(OUT/'data'/'config.json').write_text(json.dumps(CONFIG,indent=2))
print(f'{D} trainable parameters per player; 60 paired training runs; one CPU thread.')
print('Payoffs CC=(3,3), CD=(0,5), DC=(5,0), DD=(1,1). State order initial,CC,CD,DC,DD.')

# %% [markdown]
# **Observed output from the recorded run:**
# ```text
# 43 trainable parameters per player; 60 paired training runs; one CPU thread.
# Payoffs CC=(3,3), CD=(0,5), DC=(5,0), DD=(1,1). State order initial,CC,CD,DC,DD.
# ```

# %% [markdown]
# ## Exact evaluator checks and the cooperative-equilibrium threshold
# Against an exact grim trigger, deviating once gives
# (1-delta)*5 + delta*1. Cooperation gives 3, so the threshold is delta=1/2.
# Enumerating all 32 deterministic five-state policies is an exact unrestricted
# best response: a fixed memory-one opponent induces a finite discounted MDP.

# %%
control=[]
for delta in [0.,.4,.5,.6,.9,.98]:
    grim=torch.tensor([1.,1.,0.,0.,0.])
    dd=torch.zeros(5)
    j=returns(grim,grim,delta)
    r=best_response(grim,grim,delta)-j
    expected=max(0.,2.-4.*delta)
    assert abs(float(r.max())-expected)<1e-12
    assert torch.allclose(returns(dd,dd,delta),torch.ones(2),atol=1e-12)
    control.append(dict(discount=delta,grim_return=float(j[0]),grim_regret=float(r[0]),formula_regret=expected))
# discounted occupancy agrees with expected return; brute finite-horizon sum agrees.
t=init(3); p,q=policy(t[0]),policy(t[1]); delta=.9
occ=occupancy(p,q,delta)
assert abs(float(occ.sum())-1)<1e-12
assert torch.allclose(occ@PAY,returns(p,q,delta),atol=1e-12)
s=outcome(p[0],q[0]); transition=outcome(p[1:],q[1:]); accum=torch.zeros(2)
for k in range(400):
    accum+=(1-delta)*delta**k*(s@PAY);s=s@transition
assert torch.allclose(accum,returns(p,q,delta),atol=1e-12)
# Autodiff vs central differences for a random own-player coordinate.
w=init(4).requires_grad_(True);g=field(w,.6).detach();h=1e-5
wp=w.detach().clone();wm=wp.clone();wp[0,7]+=h;wm[0,7]-=h
fd=(metrics(wp,.6)[0][0]-metrics(wm,.6)[0][0])/(2*h)
assert abs(float(fd-g[0,7]))<1e-8
control=pd.DataFrame(control);control.to_csv(OUT/'data'/'exact_controls.csv',index=False)
print(control.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
print(f'Occupancy, finite-horizon evaluation, all-D, and gradient checks passed; gradient error={abs(float(fd-g[0,7])):.2e}.')

# %% [markdown]
# **Observed output from the recorded run:**
# ```text
#  discount  grim_return  grim_regret  formula_regret
#  0.000000     3.000000     2.000000        2.000000
#  0.400000     3.000000     0.400000        0.400000
#  0.500000     3.000000     0.000000        0.000000
#  0.600000     3.000000     0.000000        0.000000
#  0.900000     3.000000     0.000000        0.000000
#  0.980000     3.000000     0.000000        0.000000
# Occupancy, finite-horizon evaluation, all-D, and gradient checks passed; gradient error=1.79e-12.
# ```

# %% [markdown]
# ## Simultaneous MLP learning
# Random initialization uses small Gaussian weights. The reciprocal prior exactly
# embeds cooperation probability .95 initially/after CC and .05 otherwise, plus
# small seeded weight perturbations. No supervised training or opponent shaping
# occurs during the experiment. Both players take their own old-profile gradients.

# %%
records=[];meta=[];initial=[]
for kind in CONFIG['initializations']:
    for delta in CONFIG['discounts']:
        for seed in CONFIG['seeds']:
            meta.append(dict(initialization=kind,discount=delta,seed=seed));initial.append(init(seed,kind))
theta=torch.stack(initial)
discounts=torch.tensor([x['discount'] for x in meta])
snapshots={};tic=time.time()
for step in range(CONFIG['steps']+1):
    if step in CONFIG['checkpoints']:
        snapshots[str(step)]=theta.numpy().copy()
        with torch.no_grad():
            j,b,r,occ=metrics(theta,discounts);pol=policy(theta)
        for k,m in enumerate(meta):
            records.append(dict(**m,step=step,J1=float(j[k,0]),J2=float(j[k,1]),
                                R1=float(r[k,0]),R2=float(r[k,1]),nashconv=float(r[k].sum()),
                                cc_occupancy=float(occ[k,0]),mean_cooperation=float((2*occ[k,0]+occ[k,1]+occ[k,2])/2),
                                initial_cooperation=float(pol[k,:,0].mean()),
                                after_cc=float(pol[k,:,1].mean()),after_dd=float(pol[k,:,4].mean())))
    if step==CONFIG['steps']: break
    theta=theta.detach().requires_grad_(True)
    direction=field(theta,discounts)
    theta=(theta+CONFIG['learning_rate']*direction).detach()
    if not torch.isfinite(theta).all(): raise FloatingPointError(f'nonfinite weights at {step}')
train=pd.DataFrame(records)
train.to_csv(OUT/'data'/'training.csv',index=False)
np.savez_compressed(OUT/'data'/'checkpoints.npz',**snapshots)
(OUT/'data'/'run_metadata.json').write_text(json.dumps(meta,indent=2))
print(f'Ran {len(meta)} models for {CONFIG["steps"]} updates in {time.time()-tic:.1f} seconds.')
print('Saved all 300 measurement rows and five full parameter checkpoints per run.')

# %% [markdown]
# **Observed output from the recorded run:**
# ```text
# Ran 60 models for 3000 updates in 8.9 seconds.
# Saved all 300 measurement rows and five full parameter checkpoints per run.
# ```

# %% [markdown]
# ## Do more rounds automatically produce cooperation?
# We report all seeds, with cooperation defined as discounted CC occupancy > .8;
# this is a descriptive cutoff, not a significance test. A cooperative policy can
# still be exploitable: use exact NashConv alongside its behavior.

# %%
final=train[train.step==CONFIG['steps']].copy()
final['cooperative']=final.cc_occupancy>.8
summary=final.groupby(['initialization','discount']).agg(
    return_mean=('J1','mean'),return_sd=('J1','std'),cc_mean=('cc_occupancy','mean'),
    nashconv_mean=('nashconv','mean'),nashconv_max=('nashconv','max'),cooperative_runs=('cooperative','sum'))
summary.to_csv(OUT/'data'/'summary.csv')
print(summary.to_string(float_format=lambda x:f'{x:.6f}'))

# %% [markdown]
# **Observed output from the recorded run:**
# ```text
#                          return_mean  return_sd  cc_mean  nashconv_mean  nashconv_max  cooperative_runs
# initialization discount                                                                                
# random         0.00         1.000572   0.000034 0.000000       0.000389      0.000411                 0
#                0.40         1.000650   0.000060 0.000000       0.000429      0.000442                 0
#                0.60         1.000654   0.000092 0.000000       0.000435      0.000472                 0
#                0.90         1.000622   0.000105 0.000000       0.000420      0.000478                 0
#                0.98         1.000599   0.000084 0.000000       0.000406      0.000459                 0
# reciprocal     0.00         1.000048   0.000011 0.000000       0.000035      0.000041                 0
#                0.40         1.000062   0.000002 0.000000       0.000041      0.000042                 0
#                0.60         2.999567   0.000026 0.999638       0.000076      0.000076                 6
#                0.90         2.666618   0.816445 0.833298       0.183615      0.614231                 5
#                0.98         1.333365   0.816439 0.166657       0.148779      0.892514                 1
# ```

# %% [markdown]
# ## Geometry: repetition can introduce rotation into a stage potential game
# F=(gradient_1 J1, gradient_2 J2), with Jacobian G. The symmetric and
# antisymmetric parts are (G+G.T)/2 and (G-G.T)/2. The latter is zero in the
# one-shot PD but need not be zero after strategies condition on past outcomes.
# All checkpoint spectra are local diagnostics; nonstationary points are not
# classified as stable or unstable equilibria. The regret Hessian uses the active
# best-response branch and is not globally smooth across best-response switches.

# %%
geo=[]
for kind in CONFIG['initializations']:
    for delta in [0.,.4,.9]:
        k=next(k for k,m in enumerate(meta) if m==dict(initialization=kind,discount=delta,seed=0))
        for step in [0,CONFIG['steps']]:
            w=torch.from_numpy(snapshots[str(step)][k])
            row=dict(**meta[k],step=step,**geometry(w,delta));geo.append(row)
geo=pd.DataFrame(geo);geo.to_csv(OUT/'data'/'geometry.csv',index=False)
assert geo.loc[geo.discount==0,'jac_anti_norm'].max()<1e-10
print(geo[['initialization','discount','step','rotation_fraction','jac_anti_norm','regret_cross_norm','hessian_min','hessian_max']].to_string(index=False,float_format=lambda x:f'{x:.6g}'))
print('One-shot antisymmetry check passed. Geometry uses full 86 by 86 weight-space matrices.')

# %% [markdown]
# **Observed output from the recorded run:**
# ```text
# initialization  discount  step  rotation_fraction  jac_anti_norm  regret_cross_norm  hessian_min  hessian_max
#         random         0     0        6.73691e-17    1.62939e-16           0.041421    -0.139936     0.147387
#         random         0  3000        6.17388e-17    1.11689e-19         8.7981e-08 -2.29458e-05  0.000231823
#         random       0.4     0           0.042249      0.0852714          0.0369544    -0.122113     0.126646
#         random       0.4  3000        0.000638182    1.18958e-06        1.93291e-07 -4.21554e-05  0.000234709
#         random       0.9     0          0.0990386       0.186976          0.0406782    -0.140641     0.143974
#         random       0.9  3000         0.00124067    2.29685e-06        4.63437e-07  -2.9821e-05  0.000235626
#     reciprocal         0     0        7.11735e-17    1.24999e-15           0.149159     -4.45853    0.0806851
#     reciprocal         0  3000        5.50819e-17    8.38615e-20        8.04809e-09  -6.8131e-06  0.000217292
#     reciprocal       0.4     0           0.136266       0.779165           0.156513    -0.520107      1.76599
#     reciprocal       0.4  3000        3.22254e-05    5.11391e-08        1.13771e-08 -5.29041e-06  0.000214947
#     reciprocal       0.9     0            0.15323        2.95307            4.49619     -3.78406       5.4044
#     reciprocal       0.9  3000          0.0504824    0.000252027        0.000179272 -0.000565585   0.00098015
# One-shot antisymmetry check passed. Geometry uses full 86 by 86 weight-space matrices.
# ```

# %% [markdown]
# ## Localized energy / LLC diagnostics around trained policies
# As in notebook 11, lambda_hat = n_beta*(E[f]-f(center)); f is regret/5.
# These finite noisy estimates are NOT certified local learning coefficients:
# finite-weight softmax policies do not reach the deterministic PD equilibrium,
# and the centers can be on slopes. Negative values primarily reflect downhill
# drift, not negative dimensionality. Four chains, 600 burn-in and 1400 draws,
# n_beta=100, gamma=500, epsilon=1e-4; common random numbers for block comparisons.
# Chain SE excludes initialization-seed variation and discretization bias.

# %%
energies=[];energy_records=[];tic=time.time()
for kind in CONFIG['initializations']:
    for delta in [.4,.9]:
        k=next(k for k,m in enumerate(meta) if m==dict(initialization=kind,discount=delta,seed=0))
        w=torch.from_numpy(snapshots[str(CONFIG['steps'])][k])
        result=local_energy(w,delta)
        result['checkpoint']=meta[k];energies.append(result)
        for row in result['rows']:
            energy_records.append(dict(**meta[k],**{a:b for a,b in row.items() if a!='chain_values'}))
energy=pd.DataFrame(energy_records)
energy.to_csv(OUT/'data'/'local_energy.csv',index=False)
(OUT/'data'/'local_energy_chains.json').write_text(json.dumps(energies,indent=2))
print(energy[['initialization','discount','config','estimate','chain_se','initial_gradient','window_change']].to_string(index=False,float_format=lambda x:f'{x:.6g}'))
print(f'Local chains completed in {time.time()-tic:.1f}s. Perturbation sizes and every chain estimate are saved.')

# %% [markdown]
# **Observed output from the recorded run:**
# ```text
# initialization  discount    config    estimate    chain_se  initial_gradient  window_change
#         random       0.4 sum_joint  0.00021445 2.93395e-05       0.000140797    0.000123453
#         random       0.4    sum_p1 0.000118243 5.68304e-05       0.000101189     -4.849e-05
#         random       0.4    sum_p2 9.62143e-05  4.3574e-05       9.79003e-05    0.000171931
#         random       0.4    own_p1 0.000118213 5.68201e-05        0.00010117   -4.84233e-05
#         random       0.4    own_p2 9.62375e-05 4.36149e-05       9.79374e-05     0.00017205
#         random       0.9 sum_joint  0.00017936 4.24317e-05       0.000138397    0.000142784
#         random       0.9    sum_p1 0.000117444 3.45571e-05       0.000101176   -3.13414e-05
#         random       0.9    sum_p2 6.19169e-05 6.85827e-05        9.4431e-05    0.000174096
#         random       0.9    own_p1 0.000117542 3.45822e-05       0.000101188   -3.12314e-05
#         random       0.9    own_p2  6.1986e-05 6.86795e-05       9.45279e-05     0.00017435
#     reciprocal       0.4 sum_joint 4.27094e-05 1.46138e-05       4.10359e-05    2.66766e-05
#     reciprocal       0.4    sum_p1 2.62716e-06 1.11748e-05       2.87094e-05    3.94081e-05
#     reciprocal       0.4    sum_p2 4.00824e-05 7.95788e-06       2.93209e-05   -1.27315e-05
#     reciprocal       0.4    own_p1 2.62682e-06 1.11746e-05       2.87088e-05    3.94056e-05
#     reciprocal       0.4    own_p2  4.0082e-05 7.95791e-06       2.93203e-05   -1.27336e-05
#     reciprocal       0.9 sum_joint 0.000652742 3.26917e-05       0.000221743     0.00017346
#     reciprocal       0.9    sum_p1 0.000317774  3.6233e-05       0.000154619    3.63857e-05
#     reciprocal       0.9    sum_p2  0.00033655 3.96281e-05       0.000158943    0.000137957
#     reciprocal       0.9    own_p1 0.000224909 1.95996e-05       8.95574e-05    4.98634e-05
#     reciprocal       0.9    own_p2 0.000246768 2.11406e-05       9.49945e-05    0.000121909
# Local chains completed in 44.4s. Perturbation sizes and every chain estimate are saved.
# ```

# %% [markdown]
# ## Follow-up: are long-horizon failures a step-size artifact?
# The fixed-step pilot above is exploratory. We rerun all reciprocal seeds at
# delta=.9 and .98 with eta=.03 for 30,000 steps: the same eta*steps=900 learning
# time as eta=.3 for 3,000 steps. This tests a specific numerical alternative.

# %%
slowmeta=[m for m in meta if m['initialization']=='reciprocal' and m['discount'] in [.9,.98]]
slowtheta=torch.stack([init(m['seed'],'reciprocal') for m in slowmeta])
slowdiscount=torch.tensor([m['discount'] for m in slowmeta]);tic=time.time()
for step in range(30000):
    slowtheta=slowtheta.detach().requires_grad_(True)
    slowtheta=(slowtheta+.03*field(slowtheta,slowdiscount)).detach()
with torch.no_grad():
    sj,sb,sr,so=metrics(slowtheta,slowdiscount)
slow=pd.DataFrame([dict(**m,learning_rate=.03,steps=30000,J1=float(sj[k,0]),J2=float(sj[k,1]),
                       nashconv=float(sr[k].sum()),cc_occupancy=float(so[k,0]),cooperative=bool(so[k,0]>.8)) for k,m in enumerate(slowmeta)])
slow.to_csv(OUT/'data'/'small_step_control.csv',index=False)
np.savez_compressed(OUT/'data'/'small_step_checkpoints.npz',theta=slowtheta.numpy())
print(slow.groupby('discount').agg(cc_mean=('cc_occupancy','mean'),cooperative_runs=('cooperative','sum'),
                                  nashconv_mean=('nashconv','mean'),nashconv_max=('nashconv','max')).to_string(float_format=lambda x:f'{x:.6f}'))
print(f'Matched-learning-time control completed in {time.time()-tic:.1f}s; all 12 individual seeds saved.')

# %% [markdown]
# **Observed output from the recorded run:**
# ```text
#           cc_mean  cooperative_runs  nashconv_mean  nashconv_max
# discount                                                        
# 0.90     0.999654                 6       0.244414      0.613309
# 0.98     0.992679                 6       0.013825      0.048424
# Matched-learning-time control completed in 55.3s; all 12 individual seeds saved.
# ```

# %% [markdown]
# ## Follow-up: cooperation can conceal large off-path exploitability
# We examine the three cooperative pilot endpoints with NashConv > .1 (chosen
# after seeing the pilot, not a prespecified sample). For each, freeze the other
# player, continue its exploiter's policy gradient, or first multiply the
# exploiter's output weights and bias by .2 to restore exploratory probabilities.
# Every other parameter is initially unchanged; all exploiter weights then train.
# This intervention can hurt immediate return and is not a general learning rule.

# %%
hidden=final[(final.cc_occupancy>.8)&(final.nashconv>.1)].copy()
interventions=[];hidden_policy=[]
for _,row in hidden.iterrows():
    m=dict(initialization=row.initialization,discount=float(row.discount),seed=int(row.seed))
    k=meta.index(m);base=torch.from_numpy(snapshots['3000'][k]);player=0 if row.R1>row.R2 else 1
    p,q=policy(base[0]),policy(base[1]);ds=DETERMINISTIC
    vals=returns(ds,q.expand_as(ds),m['discount'])[:,0] if player==0 else returns(p.expand_as(ds),ds,m['discount'])[:,1]
    idx=int(vals.argmax());br=ds[idx]
    bo=occupancy(br,q,m['discount']) if player==0 else occupancy(p,br,m['discount'])
    fg=field(base.clone().requires_grad_(True),m['discount'])[player].norm().detach()
    hidden_policy.append(dict(**m,exploiter=player+1,own_gradient=float(fg),regret=float(row[f'R{player+1}']),
                              cc_occupancy=float(row.cc_occupancy),best_response_policy=br.tolist(),
                              opponent_policy=(q if player==0 else p).tolist(),best_response_occupancy=bo.tolist()))
    for intervention in ['continue','flatten_output']:
        w=base.clone()
        if intervention=='flatten_output':w[player,36:]*=.2
        initial_j=float(metrics(w,m['discount'])[0][player])
        for step in range(3000):
            w=w.detach().requires_grad_(True);g=field(w,m['discount']);mask=torch.zeros_like(g);mask[player]=1
            w=(w+.3*g*mask).detach()
        jj,bb,rr,oo=metrics(w,m['discount'])
        interventions.append(dict(**m,exploiter=player+1,intervention=intervention,original_regret=float(row[f'R{player+1}']),
                                  initial_return=initial_j,final_return=float(jj[player]),remaining_regret=float(rr[player])))
interventions=pd.DataFrame(interventions)
interventions.to_csv(OUT/'data'/'frozen_interventions.csv',index=False)
(OUT/'data'/'hidden_exploitability.json').write_text(json.dumps(hidden_policy,indent=2))
print(pd.DataFrame(hidden_policy)[['discount','seed','exploiter','cc_occupancy','regret','own_gradient']].to_string(index=False,float_format=lambda x:f'{x:.6g}'))
print(interventions[['discount','seed','exploiter','intervention','original_regret','final_return','remaining_regret']].to_string(index=False,float_format=lambda x:f'{x:.6g}'))

# %% [markdown]
# **Observed output from the recorded run:**
# ```text
#  discount  seed  exploiter  cc_occupancy   regret  own_gradient
#       0.9     2          2      0.999958 0.614216   0.000205622
#       0.9     5          2      0.999975 0.481196   3.12845e-05
#      0.98     5          1      0.999945 0.892496   7.90225e-05
#  discount  seed  exploiter   intervention  original_regret  final_return  remaining_regret
#       0.9     2          2       continue         0.614216       3.45362          0.160612
#       0.9     2          2 flatten_output         0.614216       3.61369       0.000536061
#       0.9     5          2       continue         0.481196             3          0.481195
#       0.9     5          2 flatten_output         0.481196        3.4807       0.000494827
#      0.98     5          1       continue         0.892496       2.99992          0.892485
#      0.98     5          1 flatten_output         0.892496       3.89221       0.000197748
# ```

# %% [markdown]
# ## A local-energy probe of the highly exploitable cooperative endpoint
# For delta=.9, reciprocal seed 2, the large unilateral deviation is remote in
# behavior space. Compare the exploiter's own-regret local diagnostic to its
# regret, and distinguish that from joint NashConv sensitivity to the opponent.

# %%
m=dict(initialization='reciprocal',discount=.9,seed=2);k=meta.index(m)
high_w=torch.from_numpy(snapshots['3000'][k])
high_energy=local_energy(high_w,.9);high_energy['checkpoint']=m
(OUT/'data'/'hidden_local_energy.json').write_text(json.dumps(high_energy,indent=2))
high_geo=geometry(high_w,.9)
(OUT/'data'/'hidden_geometry.json').write_text(json.dumps(high_geo,indent=2))
print(pd.DataFrame(high_energy['rows']).drop(columns=['chain_values']).to_string(index=False,float_format=lambda x:f'{x:.6g}'))
print(f'Local return-field norm={high_geo["field_norm"]:.6g}; full NashConv/5 gradient={high_geo["regret_grad_norm"]:.6g}.')

# %% [markdown]
# **Observed output from the recorded run:**
# ```text
#    config     estimate    chain_se  initial_gradient  window_change  perturbation_rms
# sum_joint     -11.5889    0.039271           1.69813    -0.00675745          0.431598
#    sum_p1     -11.6014   0.0344042           1.69813      0.0054157          0.312489
#    sum_p2    0.0125356   0.0062848        2.1234e-05     -0.0101592          0.295899
#    own_p1  8.70336e-05 1.44342e-05       3.07318e-05   -8.62176e-06          0.296814
#    own_p2 -0.000123535 1.24498e-05       4.11243e-05   -7.39605e-05          0.296254
# Local return-field norm=0.000256693; full NashConv/5 gradient=1.69813.
# ```

# %% [markdown]
# ## Figures and reproducible evidence
# Training curves include each of the six seeds. The geometry plot compares
# matched initial weights across discounts, so initial differences arise from
# repetition itself, before learning changes the policies.

# %%
fig,axes=plt.subplots(2,3,figsize=(13,7))
colors={0.:'#777777',.4:'#d95f02',.6:'#7570b3',.9:'#1b9e77',.98:'#e7298a'}
for i,kind in enumerate(CONFIG['initializations']):
    sub=train[train.initialization==kind]
    for delta,g in sub.groupby('discount'):
        for seed,h in g.groupby('seed'):
            for ax,col in zip(axes[i],['cc_occupancy','nashconv','J1']):
                ax.plot(h.step,h[col],color=colors[delta],alpha=.25,lw=.7)
        means=g.groupby('step')[['cc_occupancy','nashconv','J1']].mean()
        for ax,col in zip(axes[i],means.columns):ax.plot(means.index,means[col],color=colors[delta],label=f'delta={delta}')
    for ax,title in zip(axes[i],['Discounted CC occupancy','Exact NashConv','Player 1 return']):
        ax.set(title=f'{kind}: {title}',xlabel='updates');ax.grid(alpha=.15)
    axes[i,1].set_yscale('symlog',linthresh=.001)
axes[0,0].legend(fontsize=8)
fig.tight_layout();fig.savefig(OUT/'figures'/'training.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4))
for kind in CONFIG['initializations']:
    for step,style in [(0,'--'),(CONFIG['steps'],'-')]:
        g=geo[(geo.initialization==kind)&(geo.step==step)]
        axes[0].plot(g.discount,g.rotation_fraction,style,marker='o',label=f'{kind}, step {step}')
        axes[1].plot(g.discount,g.regret_cross_norm,style,marker='o',label=f'{kind}, step {step}')
axes[0].set(xlabel='discount',ylabel='||antisymmetric G|| / ||G||',title='Learning-field rotation')
axes[1].set(xlabel='discount',ylabel='||cross-player Hessian(NashConv/5)||',title='Regret coupling')
axes[1].set_yscale('symlog',linthresh=1e-4)
axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'figures'/'geometry.png',dpi=160);plt.close(fig)
print('Saved figures/training.png and figures/geometry.png, and all raw CSV/NPZ/JSON evidence.')

# %% [markdown]
# **Observed output from the recorded run:**
# ```text
# Saved figures/training.png and figures/geometry.png, and all raw CSV/NPZ/JSON evidence.
# ```


# %% [markdown]
# ## What the experiments support
#
# 1. **Memory creates strategic rotation.** At identical random initial weights,
#    the antisymmetric fraction of the learning Jacobian rises from numerical zero
#    in the one-shot PD to 0.042 at delta=.4 and 0.099 at delta=.9. The stage game is
#    potential, but its memory-conditioned repeated game need not be. This is about
#    strategic feedback, not merely whether the payoff table is called general-sum.
# 2. **Cooperative equilibria existing is different from finding them.** Exact grim
#    trigger has zero unilateral regret from the initial state for delta>=.5.
#    All 30 random-start runs nevertheless approach defection. Reciprocal priors
#    reach cooperation in 6/6 runs at delta=.6. These are local-basin findings for
#    this architecture, initialization, and independent-gradient algorithm.
# 3. **The apparent high-discount collapse was step-sensitive.** At eta=.3,
#    reciprocal starts cooperate in 5/6 runs at delta=.9 and 1/6 at .98. With
#    eta=.03 and the same eta*steps, both become 6/6. This rejects an interpretation
#    that more repetition intrinsically destroys cooperation. At delta=.9 the
#    smaller-step profiles still have mean NashConv .2444 and maximum .6133.
# 4. **Near-perfect cooperation can hide a profitable distant deviation.** Three
#    selected pilot endpoints have CC occupancy >.99994 but a player's regret is
#    .6142, .4812, or .8925 stage-payoff units. At delta=.9/seed2, the opponent now
#    cooperates with probability .7137 after CD, although this probability began
#    near .05. Punishment eroded in states almost absent from joint play. The exact
#    best response exploits those states. This is a profile-level Nash test, not
#    a claim of subgame-perfect or off-path optimal behavior.
# 5. **A local plateau can belong to one player's loss while joint regret is steep.**
#    At that selected delta=.9/seed2 checkpoint, the raw-return learning-field norm
#    is 0.0002567, while the gradient norm of NashConv/5 is 1.6981. The finite
#    localized energy diagnostic is -11.5889 (chain SE .0393) jointly and -11.6014
#    when only the opponent moves, yet only -0.0001235 (SE .00001245) for the
#    exploiter's own regret. These numbers are not negative complexity or certified
#    LLCs: the joint probe descends a slope, while the exploiter's local parameter
#    changes barely expose its remote best response. The full regret landscape is
#    not flat; the relevant player's accessible local improvement is nearly flat.
# 6. **Restoring exploration tests that mechanism.** With the other player frozen,
#    3,000 ordinary updates leave regrets .1606, .4812, .8925 in the three selected
#    cases. Scaling the exploiter's output weights and bias by .2 before otherwise
#    identical training leaves .000536, .000495, .000198. This intervention supports
#    a saturation bottleneck in these cases; it does not establish a universal cure.
#
# The follow-ups and highlighted seeds were chosen after the pilot, so these are
# exploratory findings. Six initialization seeds and four Langevin chains provide
# limited uncertainty estimates. Chain SE and split-window drift are reported;
# they exclude ULA discretization bias and sensitivity to localization/temperature.
# No asymptotic LLC value is claimed at finite-weight, nonminimum policy profiles.
#
# ![Repeated PD training](results/13_repeated_pd_geometry/figures/training.png)
#
# ![Repeated PD local geometry](results/13_repeated_pd_geometry/figures/geometry.png)
