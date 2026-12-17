# A learner cannot hold an exploit sharper than 2/η

The main result of notebooks 15–19: in a grid Prisoner's Dilemma, **whether a
gradient learner exploits a partner who always cooperates is decided by the
sharpness of the defecting basin of its regularised regret, compared with 2/η,
the largest curvature that gradient descent with step η can settle in.**

- **Layout:** two layouts with identical payoffs and identical regrets for every
  canonical behaviour differ about 35-fold in this sharpness.
- **Representation:** one input bit changes it 8–10-fold, with the game
  unchanged.
- **Step size:** the step alone flips a noisy learner from 55 % to 100 %
  defection at the same temperature and prior. The same temperature and prior
  mean the same continuum stationary law, i.e. the same ground state of the
  Witten Laplacian.
- **Two learners (notebook 19):** every player that ends clearly defecting has
  ηS below 2, or oscillates about 2 with the largest step. Mutual defection is
  1.6–2 times flatter than exploitation. A player whose step is too large for
  the reference minimum can keep defecting at a flatter point near ηS = 2
  instead of leaving.

Notebooks:
- [15: grid PD under learning noise](15_grid_pd.ipynb)
- [16: where defection sits in weight space](16_weight_space_volume.ipynb)
- [17: one input bit](17_one_input_bit.ipynb)
- [18: sharpness against step size](18_sharpness_and_step_size.ipynb)
- [19: exploitation is sharper than mutual defection](19_exploitation_sharper_than_mutual_defection.ipynb)

Settings and the predictions recorded before each test are in
[parameters.yaml](../parameters/parameters.yaml), under `experiments.grid_pd`.
Novelty is not certified (section 8).

## 1. Same game, opposite behaviour

The game is a 5×5 grid with horizon 8. Each player is paid every step according
to the PD label of the cells the two players occupy: R=3, S=0, T=5, P=1, and 0
off both labelled cells. Each player is a 5→32→32→5 MLP that sees both
positions and the time. Learning is exact simultaneous gradient ascent with
step η = 0.3, with or without Langevin noise and weight decay.

Two layouts put the defection cell D at the same distance from home. In one, D
lies on the wall. In the other, D is an interior cell. The returns and regrets of
"stay home" (C), "walk to D and stay" (D) and all their combinations are
identical in the two layouts.

| | D on the wall | D in the interior |
|---|---|---|
| noisy learners, both players (notebook 16 §2) | DD in every run | never DD with the prior |
| one learner vs a stay-home partner, prior, T = 10⁻³ (16 §5) | D 100 % | **C 100 %**, from either start |
| exit rate from D (principal Dirichlet eigenvalue, 16 §5) | < 6×10⁻⁵ per update | 0.01–0.07 per update |
| LLC of own regret at DD (16 §6) | 0.001–0.003 | 0.09–0.16 |

The interior learner cooperates with a partner it could exploit for a return
of 1.0 instead of 0.6.

## 2. The defecting minimum exists, but it is too sharp for the step

The test (notebook 18 §2):
- One learner, pretrained to walk to D and stay, faces a frozen stay-home
  partner.
- There is no noise. The learner descends V = −J₁ + (a/2)‖θ‖².
- Every run has the same flow time η·t.
- S is the top eigenvalue of ∇²V at the defecting minimum, computed by Lanczos
  on exact Hessian-vector products.

| weight decay a | 0.003 | 0.01 | 0.03 | 0.04 | 0.05 | 0.1 |
|---|---|---|---|---|---|---|
| S of the interior D minimum (near flow, η ≤ 0.1) | 2.6 | 7.2 | 15.3 | 17.1 | none | none |
| D held at η = 0.03 / 0.05 / 0.1 | yes | yes | yes | yes | no | no |
| D held at η = 0.3 (2/η = 6.7) | **yes** | **no** | **no** | | | no |
| S of the wall D minimum (η = 0.3, held) | 0.07 | 0.20 | 0.48 | | | 1.1 |

Gradient flow never raises V, so a learner that loses D at η = 0.3 but keeps
it at η ≤ 0.1 is losing it to the step. Where η = 0.3 fails, V rises on
hundreds of updates. The learner is thrown into the cooperative basin, whose
sharpness is about 0.2, and the trajectory shows the edge-of-stability pattern:
sharpness climbs to 2/η, then the learner is ejected.

Two tests were pre-registered:

- **Threshold.** Steps of 0.8, 0.9, 1.1 and 1.25 × 2/S at a = 0.01 and 0.03.
  - The *onset* of overshooting is exactly at 2/S at both decays: V rises on
    3–15 updates below it and on 157–1386 above it.
  - Behaviour: 6 of 8 predictions held. At a = 0.01 the learner falls out of D
    above 2/S, as predicted.
  - At a = 0.03 it rides the edge of stability inside D, with sharpness pinned
    near 2/η (the self-stabilisation of Damian et al.). D is lost only at larger
    steps.
- **Fresh seeds.** Three new pretrained pairs per interior layout. Prediction:
  η = 0.3 holds D if and only if the sharpness measured at η = 0.1 is below 6.7.
  - **9 of 9 correct** in `zone_pd_d1`, where every seed lands on a defecting
    minimum of the same sharpness (2.6 / 7.2 / 15.3).
  - In the d = 2 interior layout, the defect pretraining did not produce a
    defector for the fresh seeds, so those runs do not test the criterion.

## 3. Why it is sharp: two adjacent decisions pull on the same weights

Defecting from an interior cell takes two decisions at adjacent inputs: move up
at home, then stay on D. At the defecting minimum (notebook 18 §2):

| | interior | interior + on-D bit | wall |
|---|---|---|---|
| cosine between the two decisions' margin gradients | **−0.95** | −0.6 | **+0.9** |
| pull of the home decision / weight-decay force | about 20 | about 10 | 1.1–1.5 |
| S / a | 500–970 | 50–100 | 11–23 |

In the interior, whatever makes the network surer to leave home makes it less
sure to stay on D. At the minimum the two pulls nearly cancel, and each is about
20 times stronger than the weight decay that balances the rest. The minimum is a
taut rope, and the curvature across it is the sharpness. Under decay the
learner compromises: it leaves home with probability 0.81 at a = 0.03.

The curvature is essentially rank one. The trace of ∇²V in excess of the decay
part (8.0, 16.8) about equals the top eigenvalue (7.2, 15.3). The top
eigenvector trades the two decisions against each other: +2.5 against −0.48 in
log-probability.

On the wall, "always go up" serves both cells. The sharpest direction is the
radial one, and the minimum is slack.

## 4. One criterion across networks: η κ a < 2

The sharpness grows roughly in proportion to the decay, S ≈ κa, with κ a
property of the representation:

| network | κ |
|---|---|
| wall layouts | 11–23 |
| interior + on-D or on-C input bit | 50–100 |
| interior, plain or with the far-cell null bit | 500–970 |

At η = 0.3 the outcome follows 0.3·S < 2 wherever a defecting minimum exists,
across all seven networks and four decays. The only exception is a learner whose
*starting point* was too sharp. It lost D at the first update, then returned to
the flat minimum for good.

This is the mechanism behind notebook 17's result. An input bit that tells home
from D removes the tug-of-war. The defecting minimum becomes 8–10 times flatter,
and the population stops cooperating: CC 0–0.6 % of the time against 60 %. A
bit that does not separate the two cells changes nothing.

## 5. Three regimes, and where the Witten Laplacian enters

Noisy learning with step η and weight decay a is the update
θ ← θ − η∇V + √(2ηT) ξ. Its continuum limit has stationary law e^{−V/T}, the
ground state of the Witten Laplacian −T²Δ + W with W = ¼‖∇V‖² − (T/2)ΔV.

- **Low-lying spectrum (Morse).** Near gradient flow, the interior defecting
  minimum vanishes between a = 0.04 and 0.05. Just past that point the learner
  lingers in defection before drifting off: the slow passage of a saddle-node
  bifurcation. One exponentially small eigenvalue leaves the spectrum there
  (mechanism M).
- **Stability window (mechanism S).** Between a ≈ 0.009, where S = 2/0.3, and
  0.045, the minimum exists but η = 0.3 cannot hold it.

  With the prior N(0, I/c), the decay is a = cT, so these thresholds in a become
  temperatures. With c = 50, notebook 16's prior scan crosses all three regimes:

  | T | a = 50T | regime | interior learners |
  |---|---|---|---|
  | 10⁻⁴ | 0.005 | D minimum held | DD 100 % |
  | 3×10⁻⁴ | 0.015 | stability window | 55 / 45 split |
  | 10⁻³ | 0.05 | no D minimum | cooperation |
- **Ground state.** At T = 3×10⁻⁴ the noisy single learner defects 55 % of the
  time at η = 0.3, switching 44–61 times per chain, almost independently of ±10 %
  in T. At η = 0.1, with the same T, prior and diffusion time, it defects
  **100 %** of the time in every chain from both starts. That is the continuum
  Gibbs prediction (an energy margin of about 0.3/T ≈ 1000 nats). The large-step
  learner is not at the Witten ground state because the defecting basin is
  sharper than 2/η.
- **Out of sample: the prior precision.** At T = 10⁻³ the precision c moves the
  decay a = cT. These were recorded before the runs.
  - **c = 25 (a = 0.025, S ≈ 13.5): both predictions held.**
    - η = 0.1 (ηS ≈ 1.35): D 100 % in every chain from both starts, return
      0.95.
    - η = 0.3 (ηS ≈ 4): D 42 % (home start) and 44 % (defect start), with 88
      and 101 switches per chain.
    - The defecting checkpoints of the η = 0.3 run have median sharpness 12.6,
      far past the edge.
  - **c = 5 (a = 0.005, S ≈ 4): the prediction failed. Follow-up tests traced
    the failure to the same edge, reached through the noise.** The prediction
    said D above 90 % at η = 0.3. The result was D 27 % (home start) and 16 %
    (defect start), although defecting pays far more (return 0.99 against 0.61
    at home).
    - **It is a step-size effect.** At η = 0.1, with the same T, prior and
      diffusion time, the learner defects 96 % and 98 % of the time.
    - **It is not the Gibbs law.** With c fixed, lowering T to 7×10⁻⁴ and
      5×10⁻⁴ should have raised the log odds of D by 167 and 390 nats. They
      moved by −0.6 and +1.6 (D 17 % and 64 %).
    - **The noise carries the weights to where defection is sharp.** At c = 5 the
      noise holds the weights at the prior's radius √(P/c) ≈ 17, against 6 at
      the noiseless minimum. There the sharpness of the defecting cloud
      fluctuates widely. In the η = 0.1 chains its median is 5.7 (10–90 %:
      3.5–9.0), and 34 % of the time it is above 2/0.3.
    - **Autopsy of the exits.** Restarted at η = 0.3 from the η = 0.1 states,
      all 6 defecting chains left D within 50 updates. 17 of 23 exits (74 %;
      the recorded prediction was at least 60 %) came within 20 updates of a
      sharpness of at least 6.7. At η = 0.1 none of the 8 chains left D
      (prediction: at most 1), although the sharpness swung between 2 and 14.
    - **The exits are not thermal.** Along the sharpest direction the D
      boundary lies 0.1–0.4 away. That is 7–10 standard deviations of the
      Witten-corrected spread, so escape by noise alone would take about 10⁶
      updates. A parameter-free exit rate that added "certain exit whenever
      ηS ≥ 2" also failed (section 7). Single crossings of the edge are
      survived; exits follow sustained spells past it.
    - The defecting checkpoints of the η = 0.3 run look flat (median 2.6, 10 of
      11 below 2/η) only because they are the survivors.
    - So at weak priors defection is lost to the edge of stability of the noisy
      cloud rather than of the noiseless minimum.
- **The step's correction is the Witten potential.** To first order in η, the
  stationary law of the update is

  ρ_η ∝ exp[−(V − ηW)/T].

  Over a quadratic basin with Hessian H this multiplies the basin's weight by
  e^{−η tr H/4}. This was checked exactly on a 1-D double well: −0.0044 exact
  against −0.0042 predicted at η = 0.0025. In the network this weight
  correction is under 1 nat.
- **The edge of stability is a Morse transition of V − ηW.** The same term also
  changes the curvature. At a minimum of V, ∇‖∇V‖² = 0 and ∇²(¼‖∇V‖²) = ½H².
  So as T → 0 the minimum is still a critical point of V − ηW, with Hessian
  H(I − ηH/2), whose eigenvalues λ(1 − ηλ/2) vanish at ηλ = 2.
  - On a quadratic basin this is exact at every η: the update has stationary
    variance T/(λ(1 − ηλ/2)) along each eigen-direction, which is the Gibbs law
    of V − ηW.
  - So a minimum of V can hold the learner only if it is also a minimum of the
    Witten-corrected regret. The edge ηλ_max = 2 is where it turns into a
    saddle.
  - In the double well, the spread inside the sharp basin follows
    λ(1 − ηλ/2) to within 10 % up to ηλ ≈ 1.6. That is 4.5 times the continuum
    value, which predicts no change at all.
  - The sharp basin's mass drains much faster than the first-order weight
    factor says: 0.4 % instead of 13 % at ηλ = 1.15. The large steps on its
    steep walls fling the chain over the barrier.

  Interior defection is a minimum of V. When η κ a > 2 it is a saddle of
  V − ηW, and the learner cannot stay in it.

## 6. Two learners

In notebook 15's fixed-norm two-learner game (no decay, T = 10⁻³, η = 0.3),
mutual defection is sharp and cooperation flat:

| state | median own sharpness | 90th percentile | 2/η |
|---|---|---|---|
| DD | 3.8 | 6.63 | 6.67 |
| CC | 0.09 | | |

The DD values crowd against the stability bound. This suggests that the
irreversible cycle CC → one-sided defection → DD → CC is driven by ejections
from the edge of stability into the flat cooperative basin. The cycle itself
replicates on fresh seeds and noise: entropy production 0.033 per step against
0.037, and at most 0.01 for a reversible null.

**Small steps for two learners.** This repeats notebook 16's two-learner game
with the prior (c = 50, T = 3×10⁻⁴, a = 0.015, S ≈ 9.5) at η = 0.1 instead of
0.3, for the same diffusion time:

| | η = 0.3 | η = 0.1 |
|---|---|---|
| DD (time share after the first quarter) | 55.5 % | 78.8 % (by quarter: 0.04 / 0.56 / 0.88 / 0.95) |
| CC | 6.1 % | 0 % |
| one-sided defection | 6.8 % | 0 % |
| seeds in DD at the end | 5 of 8 | **8 of 8** |

The recorded prediction was DD above 80 % after the first quarter and at least
6 of 8 seeds in DD at the end. The second part held. The first was missed
narrowly: 78.8 %, still rising at the end. The direction is unambiguous: with a
step that can hold the defecting basin, the cooperation and one-sided states of
the η = 0.3 game disappear.

At T = 10⁻³ (a = 0.05, where there is no defecting minimum) a six times smaller
step, η = 0.05, changes nothing, as predicted: DD 0 % of the time as at
η = 0.3, CC 58 % and NN 39 % (against 60 % and 34 %), and 7 of 8 seeds end in
CC. There the learners cooperate because of the decay, not because of the step.

**The fixed-norm cycle at η = 0.1 (notebook 18 §5).** The recorded prediction:
if the direct DD → CC jumps are ejections at the edge of stability, then at
η = 0.1 (2/η = 20) mutual defection is stable. Counted from the same diffusion
time:

| | η = 0.3 | η = 0.1 |
|---|---|---|
| DD (time share) | 33–38 % | **93 %** |
| direct DD → CC jumps (8 seeds) | 19–23 | **0** |
| entropy production at lag 1 | 0.033–0.037 | **0.000** |
| mean DD episode (diffusion time) | 66–76 | 746 (8 of 9 last to the end) |

All three predictions held, and all 8 seeds end in DD. But player 1's own
sharpness at the DD checkpoints is the same at both steps: median 3.85 with
10.6 % above 6.67 at η = 0.1, against 3.78 and 10 % at η = 0.3. So most of the
DD states that η = 0.1 holds for good could be held at η = 0.3 too, by the 2/η
bound. That is unlike the weak prior of section 5, where a third of the η = 0.1
cloud lay past it. The step ends the cycle, but the checkpoints do not show how
(section 9).

**The cross-player terms do not matter for stability at DD.** At 10 DD
checkpoints of the η = 0.3 run:
- Each player's own sharpness is 4.2–5.8.
- The linearised *joint* update, cross-player derivatives included, has its
  largest eigenvalue at 1.01–1.03.
- That eigenvalue is exactly one player's own most negative curvature (−0.05
  to −0.09; these are noisy points slightly off the minimum). Its eigenvector
  lies entirely on that player.

So the stability of mutual defection is decided player by player, by each
player's own sharpness against its own step.

**Mutual defection is flatter than exploitation (notebook 19 §2).** The
noiseless procedure of section 2, with both players learning from DD (seed 0):

| a | 0.003 | 0.01 | 0.015 | 0.02 | 0.025 | 0.03 | 0.04 |
|---|---|---|---|---|---|---|---|
| S of DD (D share) | 1.6 (0.97) | 4.1 (0.90) | 5.3 (0.84) | 6.0 (0.76) | splits | 1.7 (0.28) | 1.5 (0.28) |
| S of exploitation (D share) | 2.6 (0.99) | 7.2 (0.97) | 9.8 (0.95) | 12.0 (0.93) | 13.8 (0.91) | 15.3 (0.89) | 17.1 (0.82) |

Against a defector the payoff gaps that hold defection in place are smaller
(P − S = 0.2 per step, against T − R = 0.4). So the DD minimum is 1.6–2 times
flatter than exploitation, and it vanishes sooner, between a = 0.02 and 0.025.
At 0.025 the symmetric pair splits into one defector (S 9.5) and one
retreating player. At 0.03 and 0.04 both retreat to a flat symmetric point
where each stands on D 28 % of the time.

**Unequal and larger steps (notebook 19 §3–5).** The recorded predictions
compared each player's step with the sharpness of a reference minimum: 7.2
(exploitation) for the first set, then 4.1 (DD) and 7.2 at a = 0.01, and 5.3 and
9.8 at a = 0.015 with noise. Most failed. The bound itself held:
every player that ends clearly defecting (D > 0.75) has ηS ≤ 0.6 at step 0.1
and ηS ≤ 1.77 at step 0.3. At step 0.6 its ηS is 1.4–2.6 (median 2.1): it sits
at the edge and oscillates about it.
The predictions failed because the learners reached flatter points than the
reference minima, in two ways:
- **Self-stabilisation at DD.** A player with step 0.6 at DD does not leave. It
  keeps D 0.90 at a sharpness of 3.2–3.6 instead of the minimum's 4.1, with
  ηS ≈ 2 (noiseless, 7 of 8 seeds, both orders). With noise at a = 0.015 the
  same happens: player 2 with η = 0.6 against η = 0.15 holds DD 99 % of the
  time, at sharpness 3.06 (median; noiseless minimum 5.3), giving up a little
  defection (D 0.79 against 0.87).
- **The partner's drift flattens exploitation.** A stay-home partner facing an
  exploiter drifts to D 0.33. Against it, exploitation has S = 5.9, not 7.2, and
  an η = 0.3 exploiter keeps defecting in 8 of 8 seeds (0.3 × 5.9 = 1.77).

When both noisy players have η = 0.6, nobody holds D. They pass through it in
brief spells (median 12 updates, longest 72, against 225–275 at η = 0.3), DD
fills 2.2 % of the time, and the one-sided states caught at checkpoints sit at
ηS ≈ 4.

**Where only exploitation has a minimum (notebook 19 §6).** At a = 0.03 the DD
minimum is gone and the exploitation minimum is not. With η = 0.1, so that
exploitation can be held (0.1 × 15.3 = 1.5), the prediction was a game of
chicken: one-sided defection and no DD.
- Mutual defection vanished, as predicted: 0 % of the time in both runs,
  against 78.8 % at a = 0.015.
- One-sided defection mostly did not appear. At c = 100, T = 3×10⁻⁴: 0 % of
  the time, and 0 of 8 seeds end with one defector. At c = 30, T = 10⁻³: 22 %,
  and 5 of 8 seeds (3 clearly: D 0.75–0.80 against 0.30–0.37), with no role
  swaps, still rising at the end.
- Instead the learners settle at the flat symmetric point of partial defection
  that the noiseless pair retreats to (D 0.28 each, regret 0.25). One-sided
  defection appears only when the noise breaks that symmetry.

## 7. Hypotheses that failed

| Hypothesis or prediction | Result |
|---|---|
| Volume at infinity (cones) decides behaviour through the ground state (entropy against energy) | Direction right, mechanism wrong: the learners are not at the ground state at η = 0.3, and the step size decides |
| The interior "cooperative phase" is entropic | It is weight decay acting through sharpness: stability window at T = 3×10⁻⁴, no D minimum at T = 10⁻³ |
| Noiseless loss of interior D under decay = the minimum disappears | Only for a ≥ 0.045; below that the minimum exists and is too sharp for the step |
| The flat 55 / 45 split at T = 3×10⁻⁴ is a noise-driven rate balance | It is edge-of-stability chaos; at η = 0.1 it becomes 100 % D |
| An on-D input bit enlarges the defection cone towards the wall's | ×3.3 only, and an on-C bit does the same |
| The separating bits bring back mutual defection (DD most of the time) | They end cooperation, but defection returns mostly one-sided |
| D is lost at exactly 1.1× and 1.25× the critical step 2/S | Onset exact, but at a = 0.03 the learner self-stabilises inside D |
| The finite step penalises steep regions, ∝ exp[(J − η‖∇J‖²/4)/T] (an early sign error) | The correct first-order law involves the Witten potential and drains *sharp* basins |
| Late switches are an angular clock on the growing sphere (notebook 15) | Switching rate flat while the norm grows; late switches are label flicker |
| With a weak prior (c = 5, a = 0.005, ηS ≈ 1.2) the learner keeps defecting above 90 % | D 16–27 %: the noise holds the weights where the defecting cloud is often past the edge (section 5) |
| c = 5: the loss of D is entropic, so D at η = 0.1 stays within 10 points of η = 0.3 | D 96–98 % at η = 0.1: a step-size effect |
| c = 5: the mix is the Gibbs law with a T-independent volume term (log odds of D +167 nats at T = 7×10⁻⁴) | −0.6 and +1.6 nats at 7×10⁻⁴ and 5×10⁻⁴ |
| c = 5: (a) the defecting valley has a sharp rim; (b) the first-order Witten weight e^{−η tr H/4} penalises D | (a) 1 of 10 checkpoints above 6.7 (too small a sample; the autopsy found 34 %); (b) tr H of D exceeds that of C by only 2–5 |
| Parameter-free exit rate: thermal crossing along the top eigenvector, plus certain exit whenever ηS ≥ 2 | Failed in 4 of 5 runs: thermal escape is negligible (d/σ ≈ 7–10) and single crossings of the edge are survived |
| Two learners at η = 0.1, T = 3×10⁻⁴: DD above 80 % after the first quarter | 78.8 %, rising to 95 % in the last quarter; 8 of 8 seeds DD at the end |
| Unequal steps from DD at a = 0.01, using S = 7.2: the η = 0.3 player is thrown out | Both defect in 8 of 8 seeds for every pair: DD has S = 4.1, not 7.2 |
| With both reference sharpnesses (4.1, 7.2): a player leaves wherever ηS > 2 there (6 predictions) | 1 of 6 held: an η = 0.6 player self-stabilises at DD (S 3.2–3.6), and a drifting partner flattens exploitation (S 5.9) |
| Noisy, steps (0.15, 0.6): player 2 has D > 0.5 less than 15 % of the time, DD below 10 % | 99 % and 97.8 %: player 2 holds DD at S 3.06, at the edge 2/0.6 = 3.33 |
| Noisy, steps (0.6, 0.6): each player has D > 0.5 less than 15 % of the time | 18–21 %, made of brief spells (median 12 updates) |
| At a = 0.03 the PD plays like chicken: one-sided defection at least 25 % of the time, at least 5 of 8 seeds | 0 % and 22 % of the time, 0 and 5 of 8 seeds: the learners settle at a flat symmetric partial-defection point |

## 8. Limits and relation to known results

**Limits**
- One game family: 5×5 grid, horizon 8, PD payoffs.
- One network width. Prior precisions c = 50 (most runs), 25 and 5.
- The mechanism is established mainly with one learner against a frozen
  partner.
- Hessians are evaluated at the endpoints of noiseless runs and at checkpoints
  of noisy ones, mostly for one player's own block.
- Two-learner evidence: the cycle analysis, the small-step runs and notebook 19.
  The sharpness of the DD minimum against decay is from one seed.

**Known results**
- That gradient descent can only settle at minima with λ_max < 2/η is classical
  linear stability. Its role in selecting flat minima: Wu, Ma & E 2018. The edge
  of stability: Cohen et al. 2021. Self-stabilisation: Damian et al. 2023.
- First-order corrections to the invariant measure of the Euler–Maruyama scheme
  are known in numerical analysis: Talay & Tubaro 1990; Abdulle, Vilmart &
  Zygalakis 2014.
- Step-size conditions for convergence in games: Mescheder et al. 2017; WoLF
  (Bowling & Veloso 2002).

**What may be new** is the chain from representation to strategic behaviour:
1. Adjacent decisions compete for shared weights (frustration).
2. The competition makes exploitation a sharp, rank-one basin under weight
   decay.
3. The stability bound of the learning step then rules exploitation out.

The result is a single criterion, η κ a < 2, that predicts whether a learner
exploits a cooperator across layouts, representations, decays and step sizes.

## 9. Open questions

All runs recorded in `parameters.yaml` have finished. Questions the results
leave open, with the test that would answer each:
- **What ends mutual defection at η = 0.3 in the fixed-norm cycle?** At η = 0.1
  DD lasts, yet its checkpoints are no sharper than at η = 0.3. Test: the exit
  autopsy of section 5, restarted at η = 0.3 from the DD states of the η = 0.1
  run, with both players' sharpness followed at every update.
- **Is the symmetric partial-defection point of section 6 a minimum?** Test:
  each player's own Hessian at the endpoints of the c = 100 run.
- **Does the symmetry breaking at T = 10⁻³ end with one defector in every
  seed?** Test: continue the c = 30 run.
- **Where do the noiseless (0.6, 0.6) and (0.3, 0.6) runs settle?** Four
  players end past the edge, at partial defection. Test: continue those runs.
