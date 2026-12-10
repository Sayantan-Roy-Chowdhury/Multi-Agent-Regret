# Parameters

Every setting used by the experiments lives in [`parameters.yaml`](parameters.yaml). The notebooks read it
through `core.load_params()`; no value is hard-coded elsewhere. If you change a value, delete the affected cached
runs in `experiments/results/<notebook>/runs/`. Otherwise `train()` stops with an error instead of silently reusing
results made with the old setting.

## Numerics

| Parameter | Value | Meaning |
|---|---|---|
| `dtype` | float64 | All networks, gradients and dynamic programming use double precision. |
| `torch_threads` | 1 | One CPU thread, so results are deterministic and bit-reproducible. |
| `regret_tolerance` | 1e-10 | A regret below −1e-10 raises an error (regret must be ≥ 0). |

## Games

### Game A: single-agent sanity check (notebook 01 only)

| Parameter | Value | Meaning |
|---|---|---|
| `grid_size` | 5 | 5 × 5 grid. |
| `blocked_cells` | (1,1), (2,1), (3,3) | Impassable cells, written (row, column) with row 0 at the top. |
| `start` / `goal` | (4,0) / (0,4) | Bottom-left to top-right. The goal is absorbing and pays 1 once, on arrival. |
| `horizon` | 12 | Number of moves. |
| `gamma` | 0.99 | Discount factor. The optimal value is 0.99⁷ ≈ 0.932. |

### Game B: the two-player grid game (all main experiments)

| Parameter | Value | Meaning |
|---|---|---|
| `grid_size` | 3 | 3 × 3 grid. The state is both players' cells (81 joint states), fully observed with the time step. |
| `start_p1`, `start_p2` | (1,0), (1,2) | Left-middle and right-middle. |
| `goals` | A = (0,1), B = (2,1) | Top-middle and bottom-middle. Any other cell counts as N. |
| `horizon` | 4 | Four simultaneous moves (up, down, left, right, stay). Moving into a wall means staying. |
| `gamma` | 1.0 | No discounting. |
| `payoffs` | see below | Paid once, after the final move, from the two players' final cells. |

Terminal payoffs (P1, P2). Rows give P1's final cell, columns give P2's.

| coordination | P2 at A | P2 at B | P2 at N |
|---|---|---|---|
| **P1 at A** | 1, 1 | 0, 0 | ¼, ¼ |
| **P1 at B** | 0, 0 | 1, 1 | ¼, ¼ |
| **P1 at N** | ¼, ¼ | ¼, ¼ | 0, 0 |

| zero-sum | P2 at A | P2 at B | P2 at N |
|---|---|---|---|
| **P1 at A** | 1, −1 | −1, 1 | 1, −1 |
| **P1 at B** | −1, 1 | 1, −1 | 1, −1 |
| **P1 at N** | −1, 1 | −1, 1 | 0, 0 |

P1 wants to match P2's goal and P2 wants to avoid it. A player at N loses against a player at a goal.

| general-sum | P2 at A | P2 at B | P2 at N |
|---|---|---|---|
| **P1 at A** | 2, 1 | 0, 0 | 0, 0 |
| **P1 at B** | 0, 0 | 1, 2 | 0, 0 |
| **P1 at N** | 0, 0 | 0, 0 | 0, 0 |

Both want to meet, but P1 prefers A and P2 prefers B.

Game C (2 × 2 matching pennies and binary coordination) has no parameters. It is defined in
`core.make_matrix_game`.

## Learners and training

| Parameter | Value | Meaning |
|---|---|---|
| `network.hidden_widths` | [16, 16] | Each player has its own MLP: 5 inputs → 16 → 16 → 5 actions (453 parameters per player, 906 in total). |
| `network.activation` | relu | Hidden activation. The output is a softmax over the 5 actions. |
| (input features) | (r1, c1, r2, c2)/2 and t/3 | Both positions scaled to [0, 1], plus the time step. One network covers all times and states. |
| (initialisation) | torch seed 2s + i | Player i ∈ {0, 1} in experiment seed s. PyTorch's default `nn.Linear` initialisation. |
| `training.algorithm` | exact simultaneous policy-gradient ascent | Each player follows the exact gradient of **its own** return, computed by differentiating the dynamic program. Both gradients use the same pre-update profile. No sampling, no optimiser state, no entropy bonus or shaping. |
| `training.learning_rate` | 0.1 | Step size η for θᵢ ← θᵢ + η ∇θᵢ Jᵢ. |
| `training.steps` | 5000 | Updates per baseline run. |
| `training.measure_every` | 50 | Exact J, B, R, entropy, policy distance and terminal-outcome probabilities are logged every 50 updates. |
| `training.checkpoint_every` | 250 | Network weights are stored every 250 updates. |

The tabular control (notebooks 04 and 07) uses one softmax logit per (time, state, action). It starts from exactly
the same action probabilities as the seed's MLP.

## Seeds and success criteria

| Parameter | Value | Meaning |
|---|---|---|
| `seeds.discovery` | 0–4 | Used while designing experiments; results from these are descriptive. |
| `seeds.confirmation` | 10–19 | Fresh seeds, run once with criteria fixed in advance; results from these are confirmatory. |
| `criteria.low_regret` | 0.05 | "Approximate equilibrium": max(R1, R2) ≤ 0.05 at step 5000 ... |
| `criteria.same_goal` | 0.9 | ... and P(both players end at the same goal) > 0.9. Used for coordination and general-sum. |
| `criteria.zero_sum_exploitable` | 0.5 | Zero-sum prediction: max(R1, R2) > 0.5 at step 5000, so learning does *not* reach equilibrium. |
| `criteria.regret_thresholds` | 0.01, 0.05, 0.1 | Reporting thresholds for "first step below". |

## Per-experiment settings

### `e0_validation` (notebook 01)

| Parameter | Value | Meaning |
|---|---|---|
| `monte_carlo_episodes` | 20000 | Sampled episodes of uniform random play per reward mode. |
| `monte_carlo_tolerance_se` | 5 | The exact value must be within 5 standard errors of the sample mean. |
| `finite_difference_eps` | 1e-6 | Step for the central-difference gradient check. |
| `game_a_steps` | 25 | Gradient steps in the Game A sanity pilot. |

### `e1_pilot` (notebook 02)

| Parameter | Value | Meaning |
|---|---|---|
| `seed` | 0 | Experiment seed (torch seeds 0 and 1). |
| `steps` / `measure_every` / `checkpoint_every` | 500 / 10 / 25 | Shorter run with denser logging. |
| `cross_play_steps` | 0, 125, 250, 375, 500 | Checkpoints paired in the cross-play matrix. |
| `policy_plot_steps` | 0, 250, 500 | Checkpoints drawn as movement-arrow plots. |
| `slice_grid_points` | 21 | Grid resolution of the 2-D regret slices. |
| `slice_radius_candidates` | 0.05, 0.1, 0.2, 0.4 | Candidate slice radii (parameter-space norm). |
| `slice_max_policy_tv` | 0.05 | The largest candidate radius whose mean policy change stays at or below this is used. |
| `slice_random_seed` | 0 | NumPy seed for the random-direction control. |

### `mechanisms` (notebook 03)

| Parameter | Value | Meaning |
|---|---|---|
| `ablation_steps` | 0, 250, 500 | Pilot checkpoints where opponent conditioning is averaged out. |
| `ablation_effect_bound` | 0.01 | Hypothesis: removing conditioning changes J by less than this. |
| `freeze_from_step` → `freeze_to_step` | 250 → 500 | Window in which one player is frozen and the other keeps learning. |
| `freeze_measure_every` / `freeze_checkpoint_every` | 10 / 25 | Logging in the frozen branches. |
| `small_learning_rate` / `small_learning_rate_steps` | 0.03 / 1667 | Small-step control. 0.03 × 1667 ≈ 0.1 × 500 gives matched "learning time". |

### `long_coordination` (notebook 04)

| Parameter | Value | Meaning |
|---|---|---|
| `tabular_seed` | 0 | The tabular control copies this seed's initial MLP policy. |
| `cross_play_steps` | 500, 1000, 2500, 5000 | Seed-0 checkpoints paired in cross-play. |

### `reward_modes` (notebook 05)

| Parameter | Value | Meaning |
|---|---|---|
| `modes` | coordination, zero_sum, general_sum | Reward modes compared. |
| `cross_checkpoint_every` | 250 | Spacing of the 21 × 21 cross-checkpoint surfaces. |
| `recurrence.close_tv` | 0.02 | A later checkpoint "returns" if its mean policy TV to an earlier one is below this ... |
| `recurrence.excursion_tv` | 0.1 | ... after having moved further than this in between ... |
| `recurrence.min_lag_steps` | 500 | ... and at least this many updates later. |

### `geometry` (notebook 06)

| Parameter | Value | Meaning |
|---|---|---|
| `checkpoints` | coordination 500, 5000; zero_sum 500, 1000, 5000; general_sum 5000 | Seed-0 checkpoints where the full 906 × 906 Jacobian of the learning field is computed. |
| `finite_difference_eps` | 1e-4 … 1e-7 | Step sizes for the Jacobian audit. Only those leaving every ReLU pattern unchanged count. |
| `finite_difference_max_error` | 1e-4 | The best valid relative error must be below this. |
| `slice_steps` | 1000, 5000 | Zero-sum seed-0 checkpoints for the regret / projected-field slices. |
| `slice_radius` / `slice_grid_points` | 0.2 / 21 | Slice extent (parameter norm) and resolution. |

### `bottleneck` (notebook 07)

| Parameter | Value | Meaning |
|---|---|---|
| `seed_for_sensitivity` | 0 | Zero-sum run whose losing player is analysed. |
| `freeze_seeds` | 0, 2, 4 | Seeds for the frozen-winner intervention. |
| `freeze_start_step` / `freeze_steps` / `freeze_measure_every` | 5000 / 1000 / 25 | P1 frozen at step 5000; P2 trains 1000 more updates. |
| `rescale_factor` | 0.1 | The intervention multiplies P2's output-layer weights and bias by this, flattening its softmax. |
| `perturb_steps` | 1000, 5000 | Checkpoints that are perturbed. |
| `perturb_radii` | 0.05, 0.2 | Perturbation sizes, applied with both signs. |
| `perturb_continue_steps` / `perturb_measure_every` | 250 / 25 | Joint learning after each perturbation. |
| `perturb_random_seed` | 0 | NumPy seed for random perturbation directions. |
| `small_learning_rate` / `small_learning_rate_steps` | 0.03 / 16667 | Zero-sum small-step control at matched learning time (0.03 × 16667 ≈ 0.1 × 5000). |
| `tabular_seed` | 0 | Zero-sum tabular control. |

## Software environment

All results were produced on CPU (one thread) with Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3, PyTorch 2.15.0+cpu,
pandas 2.3.3, matplotlib 3.10.6, PyYAML 6.0.3, and nbclient/ipykernel for executing the notebooks. The local
`.venv` uses these system packages (`--system-site-packages`); it is recorded here, not pinned.
