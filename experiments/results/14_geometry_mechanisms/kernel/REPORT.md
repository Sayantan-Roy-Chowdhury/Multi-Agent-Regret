# Cross-history geometry selects punishment and repair behavior

This is a causal optimization-geometry experiment, not a claim that the intrinsic
payoff game changed. All variants begin at the same MLP weights and all 43 weights
per player remain trainable. The tanh MLP and exact repeated-PD evaluator are the
same as experiment 13. All payoffs below use raw normalized-discounted stage units.

## Geometry intervention

Let z be the five policy logits, J their Jacobian with respect to one agent's
weights, and K=JJᵀ. Ordinary independent payoff ascent gives dz/dt=K grad_z J_i.
We replace K by K_rho=rho*K+(1-rho)*diag(K), using the parameter update
Jᵀ K⁻¹ K_rho grad_z J_i. Thus rho=1 exactly reproduces ordinary parameter ascent;
rho=0 removes transfer between distinct remembered histories while retaining
the instantaneous diagonal sensitivities of that variant's current MLP.

The current kernels differ as trajectories diverge, so this does not hold the
whole speed schedule fixed. It is a deliberate preconditioned-gradient control,
not a claim about a conventional new architecture. For rho=-.2, K_rho is still
positive definite: a five-dimensional correlation matrix has largest eigenvalue
at most five, so I-.2(C-I) has minimum eigenvalue at least .2.

Analytic Jacobian, ordinary-gradient equivalence, and diagonalization checks agree
with autodiff within 7.2e-15. The closed-form all-D response agrees with the exact
Markov evaluator within 1.2e-14 on 40 random profiles.

## Discovery and held-out results

Discovery uses seeds0–5, discounts .6,.9,.98, rho0,.5,1; held-out confirmation uses
seeds100–119, the same discounts, rho0/1. All run eta=.03 for30,000 updates. No
training trajectories are sampled: expected payoffs and best responses are exact.

At discount .9, discovery mean NashConv is .244414 for ordinary geometry, .088685
for half-coupling, and .000064 for diagonal geometry. All eighteen profiles at
this discount are highly cooperative in unperturbed play. Held-out ordinary
mean is only .072847, median .000094, and maximum .904854, so the severe endpoint
vulnerability is a large-regret minority phenomenon rather than a typical-seed claim.
Six of twenty ordinary held-out runs exceed regret .01; none of twenty diagonal
runs do. Every diagonal held-out run across all three discounts has regret below
6.8e-5 and cooperative occupancy above .99986.

Halving eta to .015 and doubling steps to60,000 on held-out seeds100–105 at .9
preserves the contrast: ordinary mean NashConv .086603 versus diagonal .000064.
The same six ordinary eta=.03 runs have mean .224544, confirming numerical
sensitivity in the exact magnitude while preserving the mechanistic difference.

## What the agents do after a defection

Force one CD or DC outcome, then resume both frozen learned policies. Solve the
Markov first-passage equations for rounds until the next CC; average the two
forced states. This is a behavioral intervention without retraining.

| Discount .9, six discovery seeds | Mean rounds to repair | Mean NashConv |
|---|---:|---:|
| Negative coupling rho=-.2 | 55,632 | .000068 |
| Diagonal geometry rho=0 | 803 | .000064 |
| Ordinary geometry rho=1 | 9.72 | .244414 |

All three variants exhibit nearly perfect cooperation before the forced event.
The geometry knob therefore changes counterfactual punishment/repair behavior by
orders of magnitude despite similar peaceful-play behavior.

This effect confirms on the twenty held-out seeds at the same discount .9:
negative coupling requires **57,563** mean rounds (minimum36,141, maximum93,953),
diagonal geometry **796.35**, and ordinary geometry **7.493**. Negative coupling
and diagonal geometry remain above .99995 CC occupancy; ordinary geometry remains
above .99906. The mean ratio of negative-coupling to ordinary recovery time is
approximately7,682. Negative coupling does not create large regret: mean .000068.

For the three non-CC states, form the substochastic transition matrix Q that stops
at first CC. The negative-coupling .9 policies have an escape spectral gap
1−spectral_radius(Q) around1.8e-5. For every held-out seed, this gap times its mean
recovery time lies in [.999970,.999992]. Thus the long response is a quantitatively
identified metastable punishment region, not merely a misleading average from
a short rollout. This first-passage spectral relation is standard Markov-chain
mathematics; the causal link from the training geometry to the resulting
counterfactual response is what is tested here.

This is not a universal security–repair tradeoff. At .98, diagonal geometry learns
**selective repair**: mean cooperation probability after being exploited x=.0271,
but after mutual defection y=.8220. It both maintains deterrence and repairs a
single error in2.99 rounds. This reproduces on20 held-out seeds:3.003 rounds and
NashConv .000038, compared with125.23 rounds and .005228 for ordinary geometry.
At .9, diagonal policies instead keep x≈.0493,y≈.0351, producing long punishment.
Negative coupling at .98 is mixed across seeds: some policies repair in3.16 rounds,
others require78,426. The mean alone does not describe a single qualitative regime.

## Exact behavioral boundary and gradient attribution

For a fixed opponent, let a be its initial cooperation probability, x its
cooperation probability after being exploited, and y its cooperation probability
after DD. Always defecting obtains

    J_allD = 1 + 4*((1-delta)*a + delta*y)/(1-delta*(x-y)).

At a=1, it beats ideal mutual cooperation3 iff x+y>2-1/delta. This is an exact
all-D-versus-cooperative-benchmark boundary, not the complete Nash condition and
not necessarily the first profitable deviation from the actual imperfect pair.

All ordinary discovery pairs at .9 cross this benchmark boundary in one
player's opponent policy by steps61–192, while CC occupancy is .98845–.99472.
No diagonal discovery run crosses it. Summing the actual tangent-kernel transfer
terms along the discrete trajectory attributes80.4–87.7% of the integrated score
increase at the first crossing to gradients from the initial and CC histories.
This percentage is a numerical path attribution with a finite-step residual,
not a formal exact continuous-flow decomposition. Half-coupling delays the first
crossing to steps588–2490.

The important mechanism is that learning better behavior in frequently visited
cooperative histories changes the policy at rarely visited punishment histories
through the positive off-diagonal tangent kernel. The intervention prevents that
transfer. At .98 it also permits a large DD-repair increase without requiring
an equally large increase in forgiveness immediately after exploitation.

The initial two-coordinate logit-kernel correlation between x and y is .4605–.4645
for ordinary MLPs. It becomes zero under diagonalization and negative under the
rho=-.2 control. The accompanying `punishment_repair_geometry.csv` records local
eigenvectors and mobility along jointly increasing versus selectively changing
the two probabilities.

## Reproduction and evidence

`experiments/kernel_mechanism.py` provides `run`, `analyze`, `shock_response`,
`transfer_summary`, and `figures`. Use one computational thread and core1. To
reproduce held-out tests, call

```python
run(seeds=range(100,120), rhos=(0.,1.), out_dir=OUT/'heldout')
run(steps=60000, eta=.015, seeds=range(100,106), discounts=(.9,),
    rhos=(0.,1.), out_dir=OUT/'half_step')
run(seeds=range(6), discounts=(.9,), rhos=(-.2,0.,1.),
    out_dir=OUT/'temporal', record_every=100)
run(seeds=range(100,120), discounts=(.9,.98), rhos=(-.2,),
    out_dir=OUT/'negative_heldout')
```

Raw trajectories, all five policy probabilities per player, exact regrets,
checkpoints, source-state gradients, transfer integrals, and benchmark crossing
events are saved for every run. `behavioral_geometry.png` was visually inspected.
The much broader ideas of learning geometry, function-approximation interference,
and punishment forgetting are already studied. Any novelty claim must be limited
to the specific exact boundary, causal paired interventions, selective-repair
transition, and counterfactual behavior established here, after literature review.
