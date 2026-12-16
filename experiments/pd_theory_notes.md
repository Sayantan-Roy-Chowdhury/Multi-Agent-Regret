# Analytical controls for neural Prisoner's Dilemma and regret geometry

These derivations complement notebook 11. They describe exact matrix-game identities; the empirical study must separately establish sampling accuracy and behavior across seeds.

## 1. The relevant classification is strategic, not literal payoff sum

Let `p(theta1)` and `q(theta2)` be probabilities of the first action. Rows index player 1 and columns index player 2, for **both** payoff matrices A and B. Write

\[
J_i=a_i+b_i p+d_i q+c_i pq,\qquad
c_1=A_{00}-A_{01}-A_{10}+A_{11},\quad
c_2=B_{00}-B_{01}-B_{10}+B_{11}.
\]

On a smooth best-response branch, and in fact for mixed differences even across branches,

\[
\nabla_{12}^2(R_1+R_2)=-(c_1+c_2)\nabla p\,\nabla q^T,
\qquad
\nabla_{12}^2(R_1-R_2)=-(c_1-c_2)\nabla p\,\nabla q^T.
\]

This follows because each best-response value depends only on the opponent's policy. Therefore:

- `c1 + c2 = 0`: NashConv separates over players; the game is strategically zero-sum.
- `c1 - c2 = 0`: regret difference separates; the game is an exact potential game.
- Both zero: both properties hold. This is a meaningful overlapping class, not an error.

Literal zero-sum and identical-interest games are sufficient special cases, not necessary conditions. More generally this is a statement about the *represented strategy space*: a restricted or saturated policy map can hide strategic interactions. Separate player-specific payoff normalizations can turn an exact-potential test into a weighted-potential test; use one common scale when comparing these identities.

For the simultaneous payoff-gradient field `F=(grad_1 J1, grad_2 J2)`, its cross Jacobian blocks are

\[
D_2F_1=c_1\nabla p\nabla q^T,\qquad
(D_1F_2)^T=c_2\nabla p\nabla q^T.
\]

The symmetric cross component is `(c1+c2)/2` times this outer product; the antisymmetric cross component is `(c1-c2)/2` times it. Thus the two regret cross-Hessians directly identify the potential and rotational interaction components. Diagonal blocks of the field Jacobian are symmetric. Nonstationary Jacobian eigenvalues are local linearizations, not equilibrium stability labels.

The strategic-equivalence terminology is supported by [Hwang and Rey-Bellet, *Simple Characterizations of Potential Games and Zero-sum Equivalent Games*](https://www.es.re.kr/eng/upload/jetem%2031-1-1.pdf) and their [strategic-decomposition paper](https://arxiv.org/abs/1602.06648).

## 2. Standard Prisoner's Dilemma is potential, although cooperation is socially better

Use `A=[[R,S],[T,P]]`, `B=A.T`, with `T>R>P>S`; p and q now mean cooperation. Set `d=P-S>0` and `c=R-S-T+P`. Defection is strictly dominant. Exactly,

\[
R_1=p(d-cq),\qquad R_2=q(d-cp),
\]
\[
R_1+R_2=d(p+q)-2cpq,\qquad R_1-R_2=d(p-q).
\]

Every symmetric two-action game has `c1=c2`, so it is an exact potential game. For the standard payoffs `(R,S,T,P)=(3,0,5,1)`, `c=-1`, hence

\[
\mathrm{NashConv}=p+q+2pq,\qquad \Phi=-p-q-pq.
\]

The neural learning field is the gradient of `Phi(p(theta1),q(theta2))`, so its antisymmetric part vanishes identically. Independent gradient ascent tends toward mutual defection, which has low regret and lower welfare than mutual cooperation. Potential geometry therefore does **not** imply prosocial cooperation.

The donation game has `(R,S,T,P)=(b-k,-k,b,0)`, with `b>k>0`. Its cross coefficient is zero:

\[
J_1=bq-kp,\quad J_2=bp-kq,\quad R_1=kp,\quad R_2=kq.
\]

Both regret combinations separate. There is a genuine welfare externality, but each player's own incentive is independent of the opponent. This game is both potential and strategically zero-sum. An LLC-based classifier that equates these labels with literal identical interests or literal zero-sum payoffs will misclassify it.

**Useful experiment:** vary temptation T while preserving `T>R>P>S`. `c=R+P-S-T` changes sign at `T=R+P-S`. All games still learn dominant defection, but NashConv's cross curvature changes sign and passes through exact separability. Strategic behavior can stay fixed while interaction geometry changes qualitatively.

## 3. A tiny localized estimator can mean successful defection or unsuccessful cooperation

A sigmoid policy has `dp/dz=p(1-p)`. In standard PD, own-regret derivative is

\[
\partial R_1/\partial z_1=(1+q)p(1-p).
\]

It is tiny near both p=0 and p=1. Near mutual defection, regret approaches 0; near mutual cooperation, NashConv approaches 4 raw payoff units even as the gradients vanish. A finite neighborhood of saturated network weights can therefore appear flat at either the good or bad *strategic* endpoint. Welfare reverses that ordering.

There is no finite-logit exact PD equilibrium: p=q=0 requires logits tending to minus infinity. Consequently a finite-temperature estimator at a trained saturated checkpoint is a **localized excess-loss statistic**, not automatically an asymptotic LLC at a finite minimum. Positive finite estimates do not by themselves establish a basin or count truly singular directions. Flattening logits is a causal intervention on representational accessibility, not a change in Nash incentives.

## 4. Matching-pennies equilibrium is a cusp that Hessian rank misses

For `A=[[1,-1],[-1,1]]`, `B=-A`, put `x=2p-1`, `y=2q-1`. Then

\[
J_1=xy,\quad B_1=|y|,\quad B_2=|x|,\quad
\mathrm{NashConv}=|x|+|y|.
\]

At the mixed equilibrium, the local loss has two absolute-value directions. Its two-dimensional sublevel area is proportional to `epsilon^2`, so the corresponding local volume exponent is 2, not the quadratic rank heuristic 1. A routine Hessian at the tie is not a meaningful curvature measurement; autodiff may return zeros or a branch-dependent result. For an MLP whose two policy outputs have nonzero separate parameter gradients, the map is locally a submersion and the remaining parameter directions are nuisance directions, preserving this exponent with a smooth positive local prior.

Changing the loss to `R1^2+R2^2` instead gives leading term `x^2+y^2`, with exponent 1. Thus even a fixed equilibrium and policy map have different local coefficients for different regret losses. This is an objective effect, not evidence that one game became more complex. These are volume-exponent calculations for a piecewise-analytic regret objective; the direct analogy with statistical LLC requires its usual assumptions.

## 5. What the localized estimator actually measures

Let `kappa=n_beta`. For a local quadratic expansion

\[
f(w_*+\delta)=f_*+g^T\delta+\tfrac12\delta^TH\delta,
\quad Q=\kappa H+\gamma I\succ0,
\]

the localized Gaussian has mean `-kappa Q^-1 g` and covariance `Q^-1`. Its exact excess-loss statistic is

\[
\widehat\lambda_{\rm quad}
=\frac\kappa2\operatorname{tr}(HQ^{-1})
-\kappa^2g^TQ^{-1}g
+\frac{\kappa^3}{2}g^TQ^{-1}HQ^{-1}g.
\]

At a centered minimum, each eigenvalue h contributes `0.5*kappa*h/(kappa*h+gamma)`. On a locally linear slope it becomes `-kappa^2*||g||^2/gamma`. These controls distinguish curvature, drift, and localization resolution. A payoff rescaling changes this finite-temperature statistic unless kappa is adjusted, even though an actual asymptotic local volume exponent is unchanged. The Gaussian formula is predictive only while the sampled region remains inside the quadratic approximation.

For separable f, independent localization priors and common random numbers make the joint and per-player Langevin chains factorize, giving the additivity identity path by path. This is valuable even away from minima, but then it is an identity of a sampling statistic, not an LLC theorem. A vanishing interaction estimate at one center and one sampler setting is **not** a converse theorem proving separability: cancellations, finite sampling, poor mixing, unrepresented policies, and saturation can all hide interactions.

Use the [published LLC paper by Lau et al.](https://proceedings.mlr.press/v258/lau25a.html) for the singular-learning motivation and estimation framework. The formulas above are direct derivations for the specific regret objectives.

## 6. Claims from notebook 11 that should be narrowed in new results

- Replace “sum splits iff zero-sum / difference splits iff common-interest” with “sum splits for strategically zero-sum games / difference splits for exact potential games,” on a sufficiently expressive product strategy domain.
- “Positive estimate implies own-regret basin” is too strong at a nonstationary saturated checkpoint.
- “LLC approximately zero means degenerate Nash basin” is too strong; a flat exploitable plateau can produce the same value.
- “Getting out takes a rare large move” needs a specified optimizer, neighborhood, horizon, and intervention. A tiny nonzero deterministic gradient can eventually escape, and changing output temperature changes the accessible scale.
- A finite Hessian at a best-response tie does not diagnose the cusp geometry.
- One-step matrix-game potential structure need not survive unrestricted history-dependent repeated-game policies: conditional future occupancy changes the policy-level incentives. Recompute cross derivatives for any repeated-game construction.
