# Geometry can select an agent's response to betrayal while peaceful play stays the same

The strongest new result is a causal relation between **cross-history learning
geometry and counterfactual behavior**. Two agents can look equally cooperative
in ordinary play, yet their learned responses to one defection differ by almost
four orders of magnitude. The repair-time contrast is confirmed on twenty fresh
seeds with exact first-passage calculations. The related protection against
exploitability also survives a smaller-step control and a fixed invertible
reparameterization of the same MLP policy class.

Open [the executed notebook](14_geometry_selects_behavior.ipynb),
[VS Code cells with results after every block](14_geometry_selects_behavior.py),
or [the full code-and-results report](14_geometry_selects_behavior_results.md).
The [prior-art audit](14_literature_and_theory.md) distinguishes the candidate
contribution from established results. Novelty is not certified.

## 1. A geometric control changes punishment from 7 rounds to 57,563

Each memory-one agent is a fully trainable 43-parameter tanh MLP. For its five
history logits, let J be the parameter Jacobian and K=JJᵀ. Ordinary own-return
ascent gives dz/dt=K∇zJ_return. Off-diagonal K entries transfer an update at one
history to behavior at another history.

We change only that transfer using Kρ=ρK+(1−ρ)diag(K), keeping each instantaneous
diagonal sensitivity. All conditions begin at identical MLP weights and optimize
the same individual payoffs. Even ρ=−.2 is positive definite for five histories,
so it remains an instantaneous own-payoff ascent direction with the opponent
fixed. Simultaneous finite updates need not increase either player's actual return.

At discount 0.9, twenty fresh seeds gave:

| Learning geometry | Mean mutual-cooperation occupancy | Expected rounds to repair one forced defection | Mean exact NashConv |
|---|---:|---:|---:|
| Ordinary coupling, ρ=1 | 99.9795% | **7.49** | 0.072847 |
| Decoupled histories, ρ=0 | 99.9958% | **796.35** | 0.000064 |
| Negative coupling, ρ=−.2 | 99.9957% | **57,562.86** | 0.000068 |

These are exact first-passage expectations with the trained policies frozen,
averaged over forced CD and DC histories. They are not sampled rollout lengths.
Negative coupling produces a metastable punishment region: its escape spectral
gap multiplied by recovery time lies between 0.999970 and0.999992 in all 20 seeds.
The ordinary condition's regret distribution is strongly right-skewed: six of 20 exceed
0.01, while its median is only0.000094. It does not always become exploitable.

![Punishment duration](results/14_geometry_mechanisms/figures/punishment_duration.png)

The geometric interpretation is concrete. Positive history coupling can turn
“cooperate more after mutual cooperation” into “cooperate more after being
exploited.” Negative coupling instead makes those responses oppose each other,
creating extremely persistent punishment. No explicit punishment reward or
opponent-shaping objective is added.

## 2. The network can learn peace while eroding the threat that protects it

Write x=P(C after being exploited) and y=P(C after DD). Against a cooperative-start
opponent, unconditional defection beats the cooperative payoff exactly when

\[
x+y>2-1/\delta.
\]

The complete formula also accounts for imperfect initial cooperation. This is
a sufficient exploitability test on perfectly cooperative profiles; finite
asymmetric profiles require comparison with their actual return. Exact NashConv
still enumerates all 32
deterministic best responses, including conditional deviations.

In the ordinary discovery runs at δ=.9, **80.4–87.7% of the accumulated first-order drift
toward this boundary came from gradients at the initial and CC histories**.
The agents were mostly learning peaceful play, but the shared-parameter geometry
transported that learning into rarely visited punishment responses. Removing coupling
prevented every such benchmark crossing in the main experiment.
The integrated first-order drift differs from the actual finite-step score change
by 2.3–6.1% at these events, so this is not an exact finite-step attribution.

The reported crossing is all-D exceeding cooperative payoff 3, not necessarily
the first moment it exceeds the current asymmetric self-play payoff. Final
regret values use the exact best response without that approximation.

## 3. Patient agents discover selective repair, not indiscriminate forgiveness

At discount 0.98, decoupled agents combine **3.003-round recovery** with mean
NashConv **0.000038** over 20 fresh seeds. They keep cooperation after being exploited
low (about 0.027), while cooperation after mutual defection rises to about 0.82.
This resembles probabilistic win-stay/lose-shift. At discount 0.9 they instead
retain near-grim punishment. There is no universal security–resilience tradeoff.

The transition has a local continuation-value explanation. Initially the gradient
toward DD repair is negative even in the patient runs. In all twelve discovery
agents at δ=.98, it becomes positive by update 100; it remains negative atδ=.9.
For an ideal symmetric two-level policy, with CC cooperation a and bad-history
cooperation b, the conditional repair advantage changes sign when

\[
\delta(a^2+3ab-4b^2)>1+b.
\]

At b=.05, improving a from.95 to1 lowers the required discount from 1.01449
(impossible) to 0.921053. A valuable cooperative future opens a new repair direction.
The actual heterogeneous policies use measured gradients; this idealization
explains the mechanism, not their precise crossover location.

For the limiting strategy [1,1,0,0,y], repair time is exactly
H(y)=y⁻²+2y⁻¹−1. The quadratic term comes from needing both agents to restart
cooperation after DD. This connects an interpretable policy coordinate to a
large qualitative difference in behavior.

A three-seed discount sweep places a steep finite-training crossover around
δ=.94–.96. Negative coupling atδ=.98 is bimodal—some pairs repair quickly,
others remain trapped—so “negative coupling always creates grudges” is false.

## 4. The same intrinsic landscape can produce different strategic behavior

A stronger control uses a fixed SPD parameter metric P₀ designed only at
initialization. Since P₀=LLᵀ, this is ordinary gradient ascent under the fixed
invertible coordinates θ=θ₀+Lu. The full policy class and initial policies are
unchanged. At δ=.9 all 20 fresh-seed pairs finish with regret below 7e-5.

A control retaining only the diagonal of P₀ does not reproduce this protection;
its held-out mean regret is 0.3341. The effect is not a simple uniform step-size
change. The relevant correlation structure of the update matters.

Fixed invertible coordinates preserve intrinsic local-volume exponents wherever
those exponents are defined. Yet Euclidean gradient trajectories change. Thus
an intrinsic LLC alone cannot determine qualitative learning behavior. Finite
isotropic Langevin estimates are not invariant under this change because the
localization prior changes.

An exact boundary-policy family makes the limitation sharper: local own-regret
volume exponent 2 and local deterrence remain unchanged while an unvisited
forgiveness coordinate crosses from Nash to exploitable. The finite MLPs only
approximate that boundary; this is not a claimed measurement of neural LLC 2.

## 5. Follow-up hypotheses that failed

We tested rather than retained convenient explanations:

| Hypothesis or extrapolation | Result |
|---|---|
| A single local coefficient identifies strategic robustness | Counterexample: equal boundary-chart exponent on both sides of a global regret boundary |
| The initial DD gradient predicts later repair | False: initially negative, later reverses only in sufficiently patient runs |
| Removing coupling always trades resilience for security | False: patient decoupled agents obtain both |
| Switching to decoupled learning by update 50 is safe | Six discovery seeds suggested this; **six of20 fresh seeds falsified it** |
| Later switching is monotonically worse | False; outcomes depend on the intervening policy trajectory |
| Generic parameter preconditioning explains the improvement | Parameter-diagonal control fails; the specific correlation structure matters |
| Discovery mean regret represents ordinary learning reliably | Fresh-seed mean is smaller; large regret occurs in a minority of runs |

The early-switch result is particularly striking: after only 50 ordinary updates,
all subsequent updates can use decoupled geometry, yet some agents retain large
off-path vulnerabilities after 30,000 total updates. This establishes finite-horizon
path dependence, not an irreversible developmental window.

## What is and is not new

The precise candidate is **history-kernel coupling selecting latent deterrence,
punishment duration, and selective repair, through an exactly identified regret
boundary, at nearly unchanged cooperative behavior**. That combination was not
located in the targeted literature search.

The ingredients have substantial prior art. [POLA](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a882dab38011264d2ca8dba3cca9faf1-Abstract.html)
already shows parameterization-dependent cooperation. [Lyle et al.](https://proceedings.mlr.press/v162/lyle22a.html)
study cross-state gradient interference. [Vinitsky et al.](https://journals.sagepub.com/doi/full/10.1177/26339137231162025)
already suggest forgetting punishment once successful enforcement makes bad
behavior rare. Grim trigger and win-stay/lose-shift are classical, not new strategies.
The search does not certify priority or publication novelty.

All exact formulas were checked against independent value solves or exhaustive
best responses, with errors around 1e-13–1e-14. The study is limited to one small
memory-one game and a cooperative initialization. Reproduce all runs with
`.venv/bin/python experiments/run_deep_pd_experiments.py`, then refresh the
executed artifacts with `.venv/bin/python experiments/build_deep_pd_notebook.py`.
