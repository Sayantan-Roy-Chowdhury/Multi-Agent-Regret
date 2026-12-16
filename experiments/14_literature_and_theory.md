# Geometry, forgiveness, and hidden exploitability: theory and prior-art audit

Prepared 2026-12-15. This is a targeted literature audit, not an exhaustive proof
of priority. The defensible novelty language is **a candidate mechanistic result
not located in this search**, rather than “a phenomenon never found before.”

## What is already known

| Closest work | Relevant established result | Consequence for our claim |
|---|---|---|
| [Vinitsky et al. (2023), social norms from public sanctions](https://journals.sagepub.com/doi/full/10.1177/26339137231162025) | Their classifier-freezing ablation loses collective return when learning continues. One proposed explanation is forgetting how to sanction behaviors once successful enforcement makes them rare; the authors explicitly leave alternative mechanisms unresolved. | “Cooperation can undermine punishment through forgetting” is **not new**. An exact, causally isolated kernel mechanism would be a narrower contribution. |
| [Lyle et al. (2022), Learning Dynamics and Generalization in Deep RL](https://proceedings.mlr.press/v162/lyle22a.html) | Cross-state gradient interference is analyzed using kernels; policy-gradient networks exhibit strong effects of updates at one state on other states. | The identity `dz/dt = K grad_z J` and unvisited-state generalization are **not new**. |
| [Zhao et al. (2022), Proximal Learning With Opponent-Learning Awareness](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a882dab38011264d2ca8dba3cca9faf1-Abstract.html) | Behaviorally equivalent neural parameterizations can yield different LOLA updates and different cooperation outcomes. POLA addresses parameterization dependence. | “Same policy, different parameter geometry, different social outcome” is **not new** in general. Our independent learners, cross-history decomposition, and latent exploitability require separate evaluation. |
| [Fujimoto and Kaneko (2019), exploitation as symmetry breaking](https://arxiv.org/abs/1905.06602) | Symmetric learning rules can produce asymmetric exploitation, with punishment oscillations and sensitive attraction basins. | Exploitation, symmetry breaking, and complicated basin geometry are **not new**. |
| [Wolfe and Plotkin (2026), reactive-strategy learning](https://arxiv.org/abs/2610.15054) | Heterogeneous learning rates change reactive-strategy populations from defection to generous tit-for-tat. A transient distribution of reciprocity near minimal forgiveness predicts the outcome. | A generic metric/learning-rate explanation of qualitative cooperation is **not new**. This October 2026 paper is particularly close to the behavioral framing. |
| [Askenazi-Golan et al., bounds of algorithmic collusion, version 3 (2026)](https://arxiv.org/abs/2411.12725) | A broad class of independent learning dynamics in repeated general games can obtain a Folk-Theorem-style payoff set. | Learnability of cooperative repeated-game equilibria is **not new**; failure of one initialization does not refute these existence/convergence results. |
| [Bhandari and Russo, Global Optimality Guarantees for Policy Gradient Methods](https://pubsonline.informs.org/doi/10.1287/opre.2021.0014) | Policy-gradient objectives can have suboptimal local minima without additional structural conditions. | A locally stable but globally exploitable policy is not automatically a new optimization phenomenon. |

The main candidate is narrower: **in exact independent MLP learning, quantify how
cross-history kernel coupling transports ordinary cooperation updates into
off-path forgiveness; connect that transport to an explicit profitable-deviation
boundary; and selectively remove that coupling at identical initial weights while
preserving each history's instantaneous diagonal sensitivity.** The qualitative
contrast is secure versus exploitable cooperation, potentially with nearly
indistinguishable self-play rewards. No claim of priority is established here.

## An exact, interpretable boundary for unconditional exploitation

Take the standard PD payoffs R=3, S=0, T=5, P=1 and discount `delta`. Returns below
are `(1-delta)` times the discounted sum, in raw stage-payoff units.

Freeze an opponent's memory-one policy. Let

- `a` be its initial probability of cooperation;
- `x` be its probability of cooperation after **it cooperated and was exploited**;
- `y` be its probability of cooperation after mutual defection.

Against an unconditional defector, let `c_t` be the frozen opponent's probability
of cooperating at round t. Then

\[
c_0=a,\qquad c_{t+1}=y+(x-y)c_t.
\]

Its discounted cooperation frequency is therefore

\[
\bar c=(1-\delta)\sum_{t\ge0}\delta^t c_t
=\frac{(1-\delta)a+\delta y}{1-\delta(x-y)}.
\]

The unconditional defector earns `1+4 c_bar`, so

\[
J_D=1+4\frac{(1-\delta)a+\delta y}{1-\delta(x-y)}.
\]

The denominator is positive for delta<1. At a=1, relative to perfect mutual
cooperation this becomes

\[
J_D-3=\frac{2[1-2\delta+\delta(x+y)]}{1-\delta(x-y)}.
\]

Consequently the exact all-D exploitation threshold on the cooperative face is

\[
\boxed{x+y>2-\delta^{-1}.}
\]

The sum has a concrete behavioral meaning: forgiveness immediately after being
exploited, plus willingness to restart cooperation after both defected. Either
can weaken deterrence. The threshold is a straight line in these two off-path
coordinates, even though returns are rational functions of the policies.

This formula was independently checked against `repeated_pd.returns` for 500
random opponent profiles at delta in {.1,.4,.6,.9,.98}, seed71. Maximum error was
**1.78e-14**. It is an algebraic diagnostic, not a fitted classifier.

Indexing in the existing code uses global outcome order initial,CC,CD,DC,DD:
for a frozen player1, x=p[2], y=p[4]; for a frozen player2, x=q[3], y=q[4].
If a differs appreciably from1, use the full formula and compare against the
actual self-play return rather than comparing against3. The exact numerator for
`J_D-3` is `2*[2*(1-delta)*a+delta*(x+y)-1]`.

**Limit:** this checks one particular deviation. A conditional best response can
be profitable below this boundary, so the inequality is sufficient for failure
of cooperative deterrence, not a complete characterization of Nash equilibrium.
Enumeration of all deterministic memory-one policies remains necessary.

## A local cooperative face has neutral punishment directions

The exact cooperative face has p0=q0=pCC=qCC=1. Self-play remains at CC forever,
so both returns equal3 regardless of the remaining six off-path policy entries.
Those six directions are exactly invisible to the on-path return at this face.

Let `Vbar_i(s)` be normalized continuation return under the current pair, beginning
with the next decision after previous joint outcome s. The advantage of
cooperating rather than defecting once at the beginning is

\[
A_1=3-5(1-\delta)-\delta\bar V_1(DC),\qquad
A_2=3-5(1-\delta)-\delta\bar V_2(CD).
\]

At the cooperative face, the direct probability gradients are

\[
\partial_{p_0}J_1=A_1,\qquad
\partial_{p_{CC}}J_1=\frac{\delta}{1-\delta}A_1,
\]

and similarly for player2. The off-path probability gradients vanish there.
Positive A_i implies that sufficiently small on-path defections decrease return
when continuation behavior remains near the reference. This is a local condition;
it does not exclude a large coordinated change in a player's entire policy.

There is an important distinction between this exact boundary statement and the
MLP experiment. Finite sigmoid logits never attain probability1. Near the face,
off-path histories are rare rather than literally impossible. Both on-path
logit gradients and occupancy-weighted off-path gradients can be small at similar
orders. Whether transferred on-path gradients dominate direct off-path learning
must be measured; it does not follow from occupancy alone.

## The kernel gives an exact decomposition of punishment drift

For one agent write its five logits as z(theta), its logit Jacobian as L, and
the behavioral gradient as g=grad_z J. Ordinary parameter ascent obeys

\[
\dot\theta=L^Tg,\qquad \dot z=LL^Tg=Kg.
\]

For the experiment's tanh network,

\[
h_{sa}=\tanh(W_{as}+b_a),\quad
d_{sa}=v_a(1-h_{sa}^2),\quad z_s=\sum_a v_ah_{sa}+c,
\]

and the exact kernel is

\[
K_{st}=\mathbf1_{s=t}\sum_a d_{sa}^2
+\sum_a d_{sa}d_{ta}+\sum_a h_{sa}h_{ta}+1.
\]

This equation decomposes the mechanism into state-specific input weights, shared
hidden biases, output weights, and output bias. Its off-diagonal terms couple
different remembered histories. Their signs and magnitudes are measurable.

The time derivative of the exact cooperative-face all-D margin
`m=x+y-(2-1/delta)` is

\[
\dot m=x(1-x)(Kg)_x+y(1-y)(Kg)_y.
\]

Split each sum into initial/CC histories and the three off-path histories to
separate transferred cooperation learning from direct punishment learning. A
positive kernel entry alone is insufficient: all gradient contributions matter.
Near a=1, a predicted crossing of m=0 links local parameter geometry to the
qualitative availability of a profitable persistent-defection strategy. Away
from that limit, differentiate the full J_D and actual self-play value instead.

## A causal geometry control and what it does not establish

Let D=diag(K) and

\[
M_\rho=(1-\rho)D+\rho K,\qquad 0\le\rho\le1.
\]

Replacing the parameter update by

\[
\dot\theta=L^TK^{-1}M_\rho g
\]

gives exactly `dot z=M_rho g` when L has full row rank. At rho1 it is ordinary
parameter ascent. At rho0 it removes cross-history coupling while preserving
the five instantaneous diagonal sensitivities. The same initial network weights,
payoffs, policies, and objectives are retained. A small ridge creates an
approximation whose error should be verified numerically.

This is a positive-semidefinite parameter-metric intervention: on the output
subspace it corresponds to

\[
P_\rho=L^TK^{-1}M_\rho K^{-1}L,
\qquad \dot\theta=P_\rho\nabla_\theta J.
\]

One can add a positive metric on the nullspace without changing the update.
It is not an architecture change. A state-dependent preconditioner also need
not arise from one fixed global coordinate transformation. Over time the two
trajectories' networks and diagonal sensitivities will diverge, so “preserves
diagonal sensitivity” is an instantaneous, same-checkpoint claim, not equality
of diagonal sensitivities between independently evolved trajectories.

The strongest empirical test therefore combines (i) exact one-step attribution,
(ii) paired trajectories from identical weights, (iii) a rho dose response,
(iv) smaller-step controls, (v) held-out initial seeds, and (vi) exact deviation
tests. The result would identify a concrete mechanism in this model family,
not establish a universal law of neural cooperation.

### A stronger fixed-coordinate control

At the initial network let `L0` denote its logit Jacobian and `K0=L0 L0^T`.
The constant matrix

\[
P_0=L_0^TK_0^{-1}\operatorname{diag}(K_0)K_0^{-1}L_0
+I-L_0^TK_0^{-1}L_0
\]

is positive definite if L0 has full row rank. Its first term is positive on the
row space of L0, and its second term is the identity on the orthogonal nullspace.
Choose an invertible square root C with `C C^T=P0` and define

\[
\theta=\theta_0+C u.
\]

Ordinary Euclidean gradient ascent in u induces `dot theta=P0 grad_theta J`.
The starting policy, entire representable policy class, payoff function, and
strategic equilibria are unchanged. At initialization,

\[
L_0P_0L_0^T=\operatorname{diag}(K_0),
\]

so the first behavioral step removes history coupling while retaining every
diagonal kernel entry. Later steps need not remain diagonal because the network's
Jacobian evolves. This cleanly tests whether the initial geometry and its induced
trajectory suffice; it does not silently replace the policy class or introduce
opponent shaping. `diag(P0)` and a scalar-time rescaling are relevant controls
for whether correlations, rather than overall step magnitude, drive the effect.

## Why LLC and optimizer geometry must be kept distinct

A local sublevel-volume exponent is invariant under a smooth invertible
coordinate transformation with nonsingular Jacobian and smooth positive prior.
Euclidean gradient dynamics are not: a coordinate change induces a new metric.
Thus an LLC alone cannot generally specify the learning trajectory. This is a
general geometric observation, not a newly established theorem here.

At a nonminimum or a sigmoid endpoint at infinite logits, the finite localized
energy from notebooks12–13 is not automatically such an invariant exponent.
Its Gaussian localization is defined in the chosen coordinates and can change
with the metric or parameterization. A changed finite estimate after a geometry
intervention is not evidence that intrinsic model complexity changed.

The exact memory-one family
`p=[1,1,0,1,b], q=[1,1,1,0,b]` varies only recovery after DD and coincides with
tit-for-tat at b0. Its single-defection alternation cost can stay fixed while
its all-D vulnerability changes through the threshold above. This is a useful
controlled construction. Tit-for-tat variants, forgiveness, neutral off-path
behavior, and local versus global optimality all have substantial prior art;
the targeted search did not identify this exact family analyzed via a local
regret-volume exponent, but that absence is not a priority certificate.

## Search scope and remaining checks before a novelty claim

Queries covered policy-gradient repeated games, off-path punishment, neural
parameterization, tangent-kernel interference, forgetting sanctions, local policy
optima, tit-for-tat forgiveness, and exploitation/symmetry breaking. The audit
used primary papers and proceedings where available, including relevant 2026
preprints. It did not systematically exhaust citations, all economics working
papers, every memory-one classification, or unpublished work.

Before presenting this as new research, inspect the POLA supplementary examples,
the memory-one best-response literature, and forward/backward citations of the
sanction-forgetting and kernel-interference papers. The candidate contribution
should be phrased at the level of the measured mechanism, controlled intervention,
and predictive boundary, with the preceding work explicitly credited.

## Post-hoc mechanism: reliable cooperation can create the incentive to repair

The learned long-horizon decoupled policies distinguish histories: cooperation
after being exploited stays low, whereas cooperation after DD rises. To understand
how a repair incentive can appear during learning, first consider the simpler
symmetric two-level policy with cooperation probability a after CC and b after
every other joint outcome. Let V_good and V_bad be unnormalized discounted
continuation values. Since next-round CC has probability a² or b²,

\[
V_{\rm good}-V_{\rm bad}
=\frac{3a-a^2-3b+b^2}{1-\delta(a^2-b^2)}.
\]

After a non-CC history, the conditional advantage of choosing C instead of D is

\[
A_{\rm bad}=-(1+b)
+\frac{\delta b(3a-a^2-3b+b^2)}{1-\delta(a^2-b^2)}.
\]

Its sign has the especially simple criterion

\[
\boxed{A_{\rm bad}>0
\iff \delta(a^2+3ab-4b^2)>1+b.}
\]

At a=.95 and b=.05, the critical discount is 1.01449, so conditional repair is
disfavored for every valid discount. As a approaches1, the threshold becomes

\[
\delta>\frac{1+b}{1+3b-4b^2}.
\]

For b=.05 this is delta>.921053: a sufficiently reliable cooperative continuation
can reverse the repair advantage at delta=.98, but not at delta=.9. This explains
why an initially negative DD gradient need not predict the eventual behavior.
At **exact** a=1, ordinary self-play never visits DD and its on-policy gradient is
zero regardless of this conditional advantage. The formula describes incentives
conditional on visiting the bad history and the limiting sign near cooperation,
not a nonzero gradient on an unreachable history.

This two-level model is an explanatory idealization: after learning the MLPs need
not have equal probabilities at DD and CD/DC. It does not analytically determine
the entire training trajectory or prove a universal discount bifurcation.

## Post-hoc mechanism: selective DD forgiveness removes a quadratic repair bottleneck

Now take exact symmetric memory-one policies whose four conditional probabilities
after CC,CD,DC,DD are `[1,0,0,y]`. After a forced CD or DC outcome, both players
defect once, entering DD. From DD they reach CC only when both cooperate, with
probability y². An asymmetric attempt returns to DD one round later. Thus

\[
H_{DD}=1+(1-y)^2H_{DD}+2y(1-y)(1+H_{DD}),
\]

and the first-CC recovery time after the forced asymmetric outcome is

\[
\boxed{H(y)=1+H_{DD}=\frac1{y^2}+\frac2y-1.}
\]

This is an **undiscounted first-passage statistic of frozen policies**, distinct
from discounted return or welfare. The inverse-square term captures a coordination
bottleneck: both players must attempt repair together. At y=.035, H=872.47 rounds;
at y=.82, H=2.926 rounds. These are illustrative values near the learned means,
not exact fits to heterogeneous MLP endpoints with nonzero CD/DC probabilities.

Both controls are implemented in `repair_theory.py`. Calling `run(out)` returns
`advantages`, `repair`, and `summary`, and writes every check and table under
`results/14_geometry_mechanisms/repair_theory/` by default. Across 500 random
two-level policies, the conditional-advantage formula agrees with independent
four-state value solves within **4.71e-13**. The recovery formula agrees with
independent transient-chain solves within **2.72e-13 relative error** on the
reported y grid. These checks used one CPU core and one numerical thread.
