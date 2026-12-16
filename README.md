# Multi-agent regret: how two neural agents learn a small grid game

Two independently parameterised neural policies learn a 3 × 3 grid game with **exact** simultaneous
policy-gradient ascent: no sampling, every gradient computed by differentiating the dynamic program. Throughout
training we measure each player's exact return $J_i$, its best-response value $B_i$ against the frozen opponent, and
its **unilateral regret** $R_i = B_i - J_i$ (how much it could gain by deviating alone). We then ask how these
quantities evolve under three reward structures and what the local learning dynamics look like.

> Regret here is a deviation gap at one policy profile, not cumulative online regret. NashConv = R₁ + R₂.

## Layout

```
parameters/              every setting, in one file
  parameters.yaml
  README.md              what each parameter means and its value
experiments/             the experiments, step by step, as notebooks
  core.py                shared library: games, exact DP, policies, training, diagnostics
  01_validation.ipynb … 08_analytical_controls.ipynb
  results/<notebook>/    runs/ (metrics + weights), figures/, data/ (tables, cached arrays)
Previous Markdown files/ the original protocol, plans, logs and reports (unchanged)
```

## Running

Use the project's `.venv` as the Jupyter kernel and run any notebook top to bottom from the `experiments/` folder.
Training runs and expensive analyses are **cached** in `experiments/results/`, so every notebook re-executes in
5–25 s. To recompute something, delete its folder in `results/<notebook>/runs/` or its file in
`results/<notebook>/data/`. A full retrain of everything takes about 20 minutes on one CPU thread. Notebook 01
is the test suite: every check raises an error on failure.

## The game

Each player starts on the middle row (P1 left, P2 right). Both move simultaneously for 4 steps and observe both
positions and the time. Only the final cells matter: each player ends at goal **A** (top-middle), goal **B**
(bottom-middle) or **N** (neither).

* **coordination**: both get 1 if they end at the same goal, ¼ if only one reaches a goal;
* **zero-sum**: P1 wins (+1) by matching P2's goal, P2 wins by avoiding it;
* **general-sum**: both want to meet, but meeting at A pays (2, 1) and meeting at B pays (1, 2).

Each player is a 5 → 16 → 16 → 5 ReLU MLP (453 parameters) trained with η = 0.1. All values are in
[parameters/README.md](parameters/README.md).

## Experiments

### 01 · Validation (E0): is the evaluator correct?

Exhaustive transition and reward checks, scripted equilibria, brute-force enumeration on a tiny game, closed-form
2 × 2 games, occupancy conservation, non-negative regret, Monte Carlo agreement (20,000 episodes) and
finite-difference gradients. **All pass.** A 25-step single-agent sanity pilot (Game A) improves only slightly,
as expected for sparse reward.

### 02 · Coordination pilot (E1): seed 0, 500 updates

The return rose from 0.099 to 0.370, yet **max regret rose** from 0.282 to 0.318. P1's regret fell while P2's grew,
because P1's improvement raised P2's best-response value faster than P2's own return
(ΔR₂ = ΔB₂ − ΔJ = 0.310 − 0.271). Both drifted towards goal A, but only 24 % of episodes ended together, so
navigation was the bottleneck. Final outcomes were almost exactly independent across players (TV 0.0009 from the
product of marginals). → `results/02_coordination_pilot/figures/`

### 03 · Coordination mechanisms

* Averaging out the opponent's position changes J by −0.007 (P1), −0.003 (P2), −0.010 (both): conditioning helps,
  but only modestly.
* **Freezing one player** from step 250 lets the other reduce its own regret (P2: 0.305 → 0.241;
  P1: 0.278 → 0.209), while the frozen player's regret rises. A moving opponent keeps opening deviation
  opportunities.
* A 3.3× smaller step at matched learning time gives the same result (J 0.372 vs 0.370), so this is not a
  step-size artefact.

### 04 · Coordination long runs: the pilot was an early transient

All five discovery seeds reach max regret ≈ 10⁻⁴ and P(same goal) > 0.9997 by update 5000, crossing 0.05 between
updates 650 and 750 (criterion 5/5). Both conventions appear (A in 2 seeds, B in 3). A tabular control starting from
the same policy also learns (max regret 0.031) but more slowly per parameter step.

### 05 · Reward structure: the main result

| reward mode | fresh seeds 10–19 meeting the pre-set criterion | median final max regret | conventions A / B |
|---|---|---|---|
| coordination | **10/10** reach low regret (95 % CI 0.69–1) | 1.3 × 10⁻⁴ | 6 / 4 |
| general-sum | **10/10** reach low regret (95 % CI 0.69–1) | 1.5 × 10⁻⁴ | 5 / 5 |
| zero-sum | **10/10** stay highly exploitable (95 % CI 0.69–1) | 1.99993 (max possible 2) | n/a |

* **Cooperative and mixed-motive games learn reliable conventions; the zero-sum game does not**, although an exact
  minimax equilibrium with zero regret exists. In every zero-sum run (15/15) one player wins almost surely, but which
  one varies (P1 wins 6 of 10 fresh seeds).
* **Conventions do not transfer:** coordination policies from different seeds score 0.99984–0.99985 together when
  they share a convention and 0.0001–0.0013 when they do not.
* **No policy-space cycles** were detected in cross-checkpoint surfaces (exploratory, resolution-limited).

### 06 · Local geometry of the learning field

Full 906 × 906 Jacobians of the learning field $F = (\nabla_1 J_1, \nabla_2 J_2)$ at six checkpoints. They are
validated by finite differences (error ≤ 2.5 × 10⁻⁶) and by exact identities (symmetric for coordination;
negative-transpose cross blocks for zero-sum). All checkpoints are nonstationary, so spectra are local linearisations,
not stability labels. In the zero-sum endpoint the loser's field norm is 4 × 10⁻⁷ against the winner's 6 × 10⁻⁴,
although its regret is ≈ 2. Its policy Jacobian is *not* small (largest singular value 32). Regret slices: NashConv
≈ 2 everywhere with variation below 10⁻⁸.

### 07 · Why the zero-sum loser stops learning

The loser's only useful deviation is reaching the other goal, which has probability 5 × 10⁻¹⁰ and gradient
norm 10⁻⁸ under its own policy. With the winner frozen, plain continuation leaves its regret at 1.9999.
**Flattening its softmax** (output layer × 0.1) and continuing brings regret to 0.0003–0.0005 in all three seeds
tested. Small eigenvector or random kicks, a smaller step size and a tabular policy do not fix the problem. This
supports a softmax/navigation bottleneck on the reward-relevant goal. It does not prove that is the only cause.

### 08 · Analytical controls

Closed-form 2 × 2 games show: rotation in matching pennies (eigenvalues ±i/4); a genuine saddle with exact invariant
lines in binary coordination; that return ascent can *increase* one player's regret even with identical interests;
and that regret can approach 2 while the gradient vanishes. Also stated: in the coordination grid no finite network
weights give exactly zero regret, so the low-regret endpoints are approximate equilibria.

### 12–13 · Neural Prisoner's Dilemma, repetition, and regret geometry

[Read the findings](experiments/PD_GEOMETRY_FINDINGS.md). These extensions test notebook 11's LLC/additivity ideas
on exact one-shot and repeated games, using trainable tanh MLP policies. Both provide VS Code `# %%` files with
captured results after every code block, plus executed notebooks:

* [12: one-shot games and LLC controls](experiments/12_pd_regret_geometry.ipynb)
  ([VS Code](experiments/12_pd_regret_geometry.py)): potential geometry can lead to defection; donation PD satisfies
  both strategic additivity identities; changing temptation flips regret cross-curvature without changing the
  learned outcome; saturation hides high regret; sharp regret minima differ from smooth degenerate minima.
* [13: repeated Prisoner's Dilemma](experiments/13_repeated_pd_geometry.ipynb)
  ([VS Code](experiments/13_repeated_pd_geometry.py)): memory creates rotational interactions, numerical step size
  affects cooperation, and nearly perfect cooperation can hide substantial exploitability through rare histories.

Numerical workers use one thread, with total experimental execution capped at four CPU cores. Experiment 12
reuses saved results by default; `--recompute` reruns its sweeps. Run
`.venv/bin/python experiments/run_repeated_pd_cells.py` to reproduce experiment 13 with recorded outputs, or
`.venv/bin/python experiments/validate_pd_geometry.py` for independent evaluator/derivative checks.
Finite-temperature measurements away from minima are labeled **localized energy proxies**, not certified LLCs.

### 14 · Geometry selects punishment, forgiveness, and repair

[Read the causal findings](experiments/14_FINDINGS.md), or open the
[executed notebook](experiments/14_geometry_selects_behavior.ipynb) /
[VS Code cells with recorded outputs](experiments/14_geometry_selects_behavior.py).
Changing cross-history update geometry at identical initial MLP policies changes
expected recovery from one forced defection from 7.49 to 796 to 57,563 rounds
at discount .9, over twenty fresh seeds per condition, despite nearly identical
peaceful play. Exact regret boundaries and source decomposition connect this
behavior to how cooperation updates alter unvisited punishment responses.
Patient decoupled agents instead learn selective repair, combining three-round
recovery with low exploitability. Fixed-coordinate controls, step-size controls,
fresh seeds, failed follow-up hypotheses, and a
[prior-art audit](experiments/14_literature_and_theory.md) qualify the conclusion.
The precise mechanistic combination is a candidate research contribution, not
a certified claim of novelty. Recompute all runs sequentially on one core with
`.venv/bin/python experiments/run_deep_pd_experiments.py`.
