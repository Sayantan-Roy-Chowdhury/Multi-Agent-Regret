# A learner cannot hold an exploit sharper than 2/η

The main result of notebooks 15–18: in a grid Prisoner's Dilemma, **whether a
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

Notebooks:
- [15: grid PD under learning noise](15_grid_pd.ipynb)
- [16: where defection sits in weight space](16_weight_space_volume.ipynb)
- [17: one input bit](17_one_input_bit.ipynb)
- [18: sharpness against step size](18_sharpness_and_step_size.ipynb)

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
- **The step's correction is the Witten potential.** To first order in η, the
  stationary law of the update is

  ρ_η ∝ exp[−(V − ηW)/T].

  Over a quadratic basin with Hessian H this multiplies the basin's weight by
  e^{−η tr H/4}. This was checked exactly on a 1-D double well: −0.0044 exact
  against −0.0042 predicted at η = 0.0025. Here, though, the correction is
  under 1 nat. The defecting basin is lost to the instability ηλ_max > 2, which
  no finite order of the expansion captures.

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

*Small-step tests of the two-learner game are in section 9.*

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

## 8. Limits and relation to known results

**Limits**
- One game family: 5×5 grid, horizon 8, PD payoffs.
- One network width and one prior precision (c = 50).
- The mechanism is established mainly with one learner against a frozen
  partner.
- Hessians are evaluated at the endpoints of noiseless runs.
- Two-learner evidence is the cycle analysis and the small-step runs.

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

## 9. Pending results

To be filled in as the runs finish: the fresh-seed count, and the two-learner
small-step tests (prior at T = 3×10⁻⁴ with η = 0.1; T = 10⁻³ with η = 0.05; the
fixed-norm cycle with η = 0.1).
