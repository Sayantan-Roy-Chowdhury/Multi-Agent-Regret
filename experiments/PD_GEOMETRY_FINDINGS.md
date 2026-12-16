# What these experiments say about behavior and regret geometry

The central hypothesis supported by these experiments is that **strategic
interaction, access to useful deviations, and the local shape of the regret
objective are different properties**. One scalar LLC-style estimate does not
identify all three. The most revealing counterexample is a learned repeated-PD
policy that appears cooperative but is highly exploitable, with a nearly invisible
own-policy improvement direction and a steep joint-regret direction.

Open the executed experiments:

- [12 · One-shot games, saturation, and LLC controls](12_pd_regret_geometry.ipynb)
  or [VS Code cells with output after every block](12_pd_regret_geometry.py).
- [13 · Repeated Prisoner's Dilemma](13_repeated_pd_geometry.ipynb)
  or [VS Code cells with output after every block](13_repeated_pd_geometry.py).
- [Experiment 12 code-plus-results report](12_pd_regret_geometry_results.md).
- [Mathematical derivations and qualifications to notebook 11](pd_theory_notes.md).

All computations used at most four CPU cores in aggregate; each numerical worker
used one thread. The experiments use independent trainable tanh MLPs, exact
expected-return gradients, and exact best responses. Regret means the unilateral
deviation gap at a policy profile, not accumulated online regret. These are small
neural-policy games, not experiments on language-model agents.

## 1. General-sum does not mean rotational, and potential does not mean cooperative

Each one-shot agent has 25 trainable parameters. Five games share the same eight
initial seeds, with 4,000 updates each. Standard PD uses payoffs R=3, S=0, T=5,
P=1. With cooperation probabilities p and q, its raw regrets are

\[
R_1=p(1+q),\quad R_2=q(1+p),\quad
R_1-R_2=p-q,\quad R_1+R_2=p+q+2pq.
\]

The regret difference separates exactly, and the learning-field Jacobian is
symmetric. Independent learning approaches mutual defection in all eight runs:
median final NashConv/payoff-range **0.001612**, cooperation probabilities around
**0.004**. This is strategically successful and socially worse than mutual
cooperation. Potential geometry does not imply prosocial behavior.

The donation PD has both sum and difference separable. In the initial-weight
Langevin experiment, both interaction estimates are below **1.3e-13** in absolute
value per chain. Its actual rewards are general-sum, but it is both an exact
potential game and strategically equivalent to zero-sum.

**Correction to a broad reading of notebook 11:** regret additivity distinguishes
strategic equivalence properties, not literal payoff labels. A zero interaction
at one sampled point is also not a converse theorem proving separability.

## 2. Geometry can change sign while behavior stays the same

Keeping R=3, S=0, P=1 and changing temptation gives:

| T | Mixed derivative of normalized NashConv in p,q | Final median normalized NashConv |
|---:|---:|---:|
| 3.2 | −0.5 | 0.001623 |
| 4.0 | 0 | 0.001622 |
| 5.0 | +0.4 | 0.001612 |

All 24 runs decrease cooperation at every recorded checkpoint. The asymmetric PD
also has nonzero rotational geometry but decreases cooperation in all eight runs.
For strict dominance, dp/dt equals the negative cooperation advantage times a
nonnegative policy-sensitivity factor, so continuous gradient flow cannot cycle
through interior policies here. Rotation alone is insufficient to predict cycles.

Matching pennies behaves differently: simultaneous updates end at median
normalized NashConv **0.5138**, versus **0.01351** for extragradient. This comparison
uses equal updates; extragradient costs two field evaluations per update.

## 3. A flat regret neighborhood can hide a very bad policy

A constructed PD policy with p=q=1−10⁻⁷ has normalized NashConv **0.8000** and
learning-field norm **6.53e-8**. After 1,500 ordinary updates its regret is still
0.8000. Its joint localized energy proxy is **−1.33e-7 ± 3.48e-8** chain SE:
essentially flat at this resolution despite maximal total PD regret.

Flattening output logits by a factor of 0.1, then using the same training horizon,
reduces the gap to **0.004847**. This intervention changes the policy as well as
its parameter sensitivity. It supports a saturation mechanism; it does not
establish failure for infinite training time, nor does defection improve welfare.

Finite sigmoid weights cannot represent the pure PD Nash equilibrium exactly.
Consequently these measurements are finite-temperature localized energy proxies,
not established asymptotic LLCs at finite local minima. The saved sensitivity
checks vary Langevin step size and localization; local quadratic predictions
separate curvature from downhill drift.

## 4. Repetition creates new interaction geometry but does not ensure cooperation

The repeated game uses independent 43-parameter MLPs observing the initial state
or the previous joint outcome. A fixed opponent induces a discounted finite MDP;
enumeration of all 32 deterministic five-state policies gives an exact best
response, including against unrestricted history-dependent deviations.

The exact grim-trigger control is a Nash equilibrium for discount δ≥0.5. But
**none of 30 randomly initialized training runs** learns cooperation, across five
discount factors. A deliberately reciprocal initialization enters a cooperative
region: all six runs cooperate at δ=0.6.

At identical random initial weights, the antisymmetric fraction of the learning
Jacobian increases from approximately zero at δ=0 to **0.0422** at δ=0.4 and
**0.0990** at δ=0.9. Conditioning future actions on history changes the policy-level
game; one-shot potential structure need not survive repetition.

An initial apparent collapse at long horizons was not robust: reducing the step
from .3 to .03, with ten times as many updates, restored cooperation in **6/6 runs
at both δ=.9 and δ=.98**. Horizon effects must be separated from discretization
effects. These counts are six-seed observations, not population probabilities.

## 5. The strongest finding: cooperative play conceals an off-path regret cliff

In the selected δ=.9, reciprocal-initialization, seed-2 endpoint:

- Discounted mutual-cooperation occupancy is **0.99995795**.
- Player 2's exact unilateral regret is **0.614216** stage-payoff units.
- Both players' raw payoff-gradient field has norm **0.0002567**.
- The gradient of joint NashConv divided by payoff range 5 has norm **1.6981**.
  These norms have different payoff scaling; dividing the field by 5 puts them
  in common units, producing a ratio around **33,000**.
- Joint localized energy is **−11.5889 ± 0.0393**; moving only player 1 gives
  **−11.6014 ± 0.0344**. Player 2's own-regret probe is only
  **−0.0001235 ± 0.00001245**.

The high-gradient direction mostly changes player 1's responses to histories
rarely encountered during mutual cooperation, lowering player 2's best-response
value. Player 2's actual own-policy gradient barely discovers the profitable
deviation. Thus joint regret can be steep while the learner's relevant unilateral
direction is nearly flat. The large negative statistic is downhill drift, not
negative complexity.

This mechanism appears in three post-hoc selected cooperative/high-regret
endpoints. With the opponent frozen, 3,000 ordinary updates leave own regrets
**0.1606, 0.4812, 0.8925**. Flattening the learner's output weights and bias by .2
before the same continuation leaves **0.000536, 0.000495, 0.000198**. These are
selected mechanistic interventions, not an unbiased success-rate estimate.

Small-step training still produces cooperative but exploitable profiles, so the
off-path issue survives the numerical control. At δ=.9 its six-run mean NashConv
is **0.2444** raw stage-payoff units despite high mutual-cooperation occupancy.

## 6. A regret cusp and a degenerate minimum are not the same kind of flatness

At matching-pennies equilibrium, normalized NashConv is |x|+|y| in local policy
coordinates. Its sublevel-volume exponent is **2**, despite a zero Hessian away
from the kinks. Squaring NashConv gives exponent **1**. The smooth quartic
x⁴+y⁴ has a zero Hessian at its minimum but exponent **0.5**.

Deterministic quadrature confirms the corresponding high-inverse-temperature
limits. At inverse temperature=localization=100 the respective finite energies
are **1.9619, 0.7545, 0.04673**: the quartic's true degeneracy is particularly easy
to hide with strong localization. The cusp is nonsmooth, so its volume exponent
is not presented as a direct application of analytic-loss LLC theory.

## Verification and practical interpretation

One-shot gradients agree with finite differences within **3e-12**. Independent
repeated-game Bellman checks agree with enumerated best responses within **1e-12**;
occupancy and return identities agree within **1.6e-14**. Independent gradient and
Jacobian checks are within **1.9e-10**. Use `validate_pd_geometry.py` to reproduce
the independent checks. CSVs, JSON settings, selected model weights, and figures
are stored in the two experiment result directories.

Training behavior uses eight seeds for one-shot games and six for repeated games;
most expensive geometry/LLC probes use selected checkpoints. Chain SEs quantify
between-chain variation, not discretization bias or global mixing guarantees.
No broad inference about large neural agents is justified by these small games.

The resulting research hypothesis is that **blockwise regret geometry, measured
together with best-response occupancy and policy sensitivity, is more informative
than either game labels or a joint LLC-style number alone**. A useful next study
would test whether exposing rare best-response histories prevents these cooperative
but exploitable solutions without relying on an output-temperature reset.

The LLC framework follows [Lau et al.](https://proceedings.mlr.press/v258/lau25a.html);
the symmetric/antisymmetric learning-field decomposition follows
[Balduzzi et al.](https://arxiv.org/abs/1802.05642). The specific identities and
experimental findings above are derived and tested in the accompanying files.
