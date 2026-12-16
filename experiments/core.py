"""Core library for the multi-agent regret experiments.

Everything the notebooks need, in six short sections:
  1. games        grid games A/B and 2x2 matrix games, built from parameters/parameters.yaml
  2. exact DP     returns J, best-response values B, regrets R = B - J, state occupancies
  3. policies     MLP / tabular policies, each stored as one flat parameter vector per player
  4. training     simultaneous exact policy-gradient ascent, with cached runs on disk
  5. diagnostics  behaviour summaries, cross-play, minimax solver, learning-field Jacobians
  6. plotting     small helpers shared by the notebooks

Terminology: J_i is player i's exact expected return, B_i the value of its best response to the
frozen opponent (over all time-dependent Markov policies) and R_i = B_i - J_i >= 0 its unilateral
regret. NashConv = R_1 + R_2. These are deviation gaps, not cumulative online regret.
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
PARAMS_FILE = ROOT / 'parameters' / 'parameters.yaml'
RESULTS = ROOT / 'experiments' / 'results'

MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])   # up, down, left, right, stay
LABELS = 'ABN'                                                 # goal A, goal B, no goal


def load_params():
    return yaml.safe_load(PARAMS_FILE.read_text())


PARAMS = load_params()
torch.set_num_threads(PARAMS['numerics']['torch_threads'])


# ============================================================================ 1. games

@dataclass(eq=False)
class Game:
    transition: np.ndarray   # [S, A1, A2] -> next state index
    reward: np.ndarray       # [H, S, A1, A2, 2] reward to each player
    mu: np.ndarray           # [S] initial state distribution
    gamma: float
    states: np.ndarray       # [S, d] grid coordinates of each state
    name: str
    grid_size: int = 1
    labels: np.ndarray = None  # [S, 2] goal label (0=A, 1=B, 2=N) of each player, Game B only

    @property
    def horizon(self):
        return len(self.reward)


def move(position, action, size, blocked=()):
    """Grid move; moving off the grid or into a blocked cell means staying put."""
    new = tuple(int(v) for v in np.asarray(position) + MOVES[action])
    allowed = all(0 <= v < size for v in new) and new not in blocked
    return new if allowed else tuple(int(v) for v in position)


def make_game_a(params=PARAMS):
    """Single-agent navigation to an absorbing goal (player 2 is a dummy with one action)."""
    p = params['games']['A']
    n, goal = p['grid_size'], tuple(p['goal'])
    blocked = {tuple(c) for c in p['blocked_cells']}
    states = np.array([(r, c) for r in range(n) for c in range(n) if (r, c) not in blocked])
    index = {tuple(map(int, s)): i for i, s in enumerate(states)}
    S = len(states)
    transition = np.zeros((S, 5, 1), dtype=int)
    reward = np.zeros((p['horizon'], S, 5, 1, 2))
    for s, pos in enumerate(map(lambda v: tuple(map(int, v)), states)):
        for a in range(5):
            dest = pos if pos == goal else move(pos, a, n, blocked)
            transition[s, a, 0] = index[dest]
            reward[:, s, a, 0, 0] = float(pos != goal and dest == goal)   # paid once, on arrival
    mu = np.zeros(S)
    mu[index[tuple(p['start'])]] = 1
    return Game(transition, reward, mu, p['gamma'], states, 'A', n)


@lru_cache(maxsize=None)
def make_game_b(mode='coordination'):
    """Two players on a 3x3 grid; only the final cells (A, B or N) are rewarded."""
    p = PARAMS['games']['B']
    n, H = p['grid_size'], p['horizon']
    payoff = np.array(p['payoffs'][mode], dtype=float)                   # [3, 3, 2]
    goal_cells = {tuple(p['goals']['A']): 0, tuple(p['goals']['B']): 1}
    label = lambda cell: goal_cells.get(tuple(cell), 2)
    cell_id = lambda cell: n * cell[0] + cell[1]
    cells = [(r, c) for r in range(n) for c in range(n)]
    states = np.array([a + b for a in cells for b in cells])            # (r1, c1, r2, c2)
    S = len(states)                                                      # state id = n^2*cell1 + cell2
    transition = np.empty((S, 5, 5), dtype=int)
    reward = np.zeros((H, S, 5, 5, 2))
    for s, st in enumerate(states):
        for a in range(5):
            for b in range(5):
                c1, c2 = move(st[:2], a, n), move(st[2:], b, n)
                transition[s, a, b] = n * n * cell_id(c1) + cell_id(c2)
                reward[-1, s, a, b] = payoff[label(c1), label(c2)]
    mu = np.zeros(S)
    mu[n * n * cell_id(p['start_p1']) + cell_id(p['start_p2'])] = 1
    labels = np.array([[label(st[:2]), label(st[2:])] for st in states])
    return Game(transition, reward, mu, p['gamma'], states, 'B_' + mode, n, labels)


def make_matrix_game(mode='zero_sum'):
    """One-shot 2x2 game ("Game C"): matching pennies, or binary coordination."""
    v = np.array([[1., -1.], [-1., 1.]]) if mode == 'zero_sum' else np.eye(2)
    reward = np.stack((v, -v if mode == 'zero_sum' else v), axis=-1)[None, None]
    return Game(np.zeros((1, 2, 2), dtype=int), reward, np.ones(1), 1., np.zeros((1, 1)), 'C_' + mode)


# ============================================================================ 2. exact dynamic programming
# A policy for player i is an array [H, S, A_i] of action probabilities.

def check_policies(game, policies):
    for i, p in enumerate(policies):
        if p.shape != (game.horizon, len(game.mu), game.transition.shape[i + 1]):
            raise ValueError(f'policy {i} has shape {p.shape}')
        if not np.isfinite(p).all() or p.min() < 0 or not np.allclose(p.sum(-1), 1, rtol=0, atol=1e-12):
            raise ValueError(f'policy {i} is not a probability distribution')


def evaluate(game, policies):
    """Exact expected returns [J1, J2] by backward induction."""
    check_policies(game, policies)
    p, q = policies
    v = np.zeros((len(game.mu), 2))
    for t in reversed(range(game.horizon)):
        values = game.reward[t] + game.gamma * v[game.transition]
        v = np.einsum('sa,sb,sabk->sk', p[t], q[t], values)
    return game.mu @ v


def best_response(game, policies, player):
    """Best-response value against the frozen opponent, with greedy actions and top-two action gaps."""
    check_policies(game, policies)
    w = np.zeros(len(game.mu))
    actions, margins = [], []
    for t in reversed(range(game.horizon)):
        v = game.reward[t, ..., player] + game.gamma * w[game.transition]
        q = (np.einsum('sb,sab->sa', policies[1][t], v) if player == 0
             else np.einsum('sa,sab->sb', policies[0][t], v))
        ordered = np.sort(q, axis=-1)
        margins.append(ordered[:, -1] - ordered[:, -2] if q.shape[-1] > 1 else np.full(len(w), np.inf))
        actions.append(q.argmax(-1))
        w = q.max(-1)
    return game.mu @ w, np.array(actions[::-1]), np.array(margins[::-1])


def regret_metrics(game, policies):
    J = evaluate(game, policies)
    B = np.array([best_response(game, policies, i)[0] for i in range(2)])
    R = B - J
    if not np.isfinite(R).all() or R.min() < -PARAMS['numerics']['regret_tolerance']:
        raise ValueError(f'invalid regret {R}')
    return dict(J=J, B=B, R=R, nashconv=float(R.sum()), max_regret=float(R.max()))


def occupancy(game, policies):
    """State distribution at each time t = 0..H, shape [H+1, S]."""
    check_policies(game, policies)
    d = [game.mu.copy()]
    for t in range(game.horizon):
        weights = d[-1][:, None, None] * policies[0][t, :, :, None] * policies[1][t, :, None, :]
        d.append(np.bincount(game.transition.ravel(), weights=weights.ravel(), minlength=len(game.mu)))
    return np.array(d)


def uniform_policies(game):
    return tuple(np.full((game.horizon, len(game.mu), a), 1 / a) for a in game.transition.shape[1:])


def returns_torch(game, policies):
    """Differentiable version of `evaluate` for torch policies."""
    tr = torch.as_tensor(game.transition)
    reward = torch.as_tensor(game.reward, dtype=torch.float64)
    v = torch.zeros((len(game.mu), 2), dtype=torch.float64)
    for t in reversed(range(game.horizon)):
        values = reward[t] + game.gamma * v[tr]
        v = torch.einsum('sa,sb,sabk->sk', policies[0][t], policies[1][t], values)
    return torch.as_tensor(game.mu, dtype=torch.float64) @ v


def occupancy_torch(game, policies):
    d = torch.as_tensor(game.mu, dtype=torch.float64)
    out, tr = [d], torch.as_tensor(game.transition).flatten()
    for t in range(game.horizon):
        weights = d[:, None, None] * policies[0][t, :, :, None] * policies[1][t, :, None, :]
        d = torch.zeros_like(d).scatter_add(0, tr, weights.flatten())
        out.append(d)
    return torch.stack(out)


def goal_marginals_torch(game, policies):
    """Differentiable [player, A/B/N] probabilities of each player's final cell."""
    d = occupancy_torch(game, policies)[-1]
    return torch.stack([torch.stack([d[torch.as_tensor(game.labels[:, i] == k)].sum() for k in range(3)])
                        for i in range(2)])


# ============================================================================ 3. policies

def features(game):
    """Network input for every (time, state): grid coordinates scaled to [0, 1] plus t / (H-1)."""
    states = torch.tensor(game.states, dtype=torch.float64) / max(game.grid_size - 1, 1)
    time = lambda t: torch.full((len(states), 1), t / max(game.horizon - 1, 1), dtype=torch.float64)
    return torch.stack([torch.cat((states, time(t)), dim=-1) for t in range(game.horizon)])


def layer_shapes(n_inputs, n_actions=5, widths=tuple(PARAMS['network']['hidden_widths'])):
    sizes = [n_inputs, *widths, n_actions]
    return [(sizes[k + 1], sizes[k]) for k in range(len(sizes) - 1)]


def init_mlp(n_inputs, torch_seed, n_actions=5):
    """PyTorch-default initialisation of the MLP, returned as one flat float64 vector."""
    shapes = layer_shapes(n_inputs, n_actions)
    with torch.random.fork_rng():
        torch.manual_seed(torch_seed)
        layers = [torch.nn.Linear(n_in, n_out) for n_out, n_in in shapes]
    return torch.cat([p.detach().double().flatten() for layer in layers for p in layer.parameters()])


def mlp_policy(theta, x, n_actions=5):
    """Softmax policy of the ReLU MLP whose weights are packed in `theta`."""
    return mlp_logits(theta, x, n_actions).softmax(-1)


def mlp_logits(theta, x, n_actions=5):
    """Output logits of the ReLU MLP whose weights are packed in `theta`."""
    shapes, h, offset = layer_shapes(x.shape[-1], n_actions), x, 0
    for k, (n_out, n_in) in enumerate(shapes):
        weight = theta[offset:offset + n_out * n_in].view(n_out, n_in)
        offset += n_out * n_in
        bias = theta[offset:offset + n_out]
        offset += n_out
        h = F.linear(h, weight, bias)
        if k < len(shapes) - 1:
            h = torch.relu(h)
    return h


def mlp_preactivations(theta, x):
    """Hidden-layer pre-activations (used to check that ReLU activation patterns are unchanged)."""
    shapes, h, offset, out = layer_shapes(x.shape[-1]), x, 0, []
    for n_out, n_in in shapes[:-1]:
        weight = theta[offset:offset + n_out * n_in].view(n_out, n_in)
        offset += n_out * n_in
        h = F.linear(h, weight, theta[offset:offset + n_out])
        offset += n_out
        out.append(h)
        h = torch.relu(h)
    return out


def make_policy(game, architecture='mlp', alpha=None, theta0=None):
    """Return a function theta -> action probabilities [H, S, A].

    alpha (MLP only): lazy/rich output scaling of Chizat & Bach (2019). The logits become
    alpha * (f(theta) - f(theta0)), so the policy starts uniform; train() then uses step size eta / alpha^2.
    Large alpha -> lazy (near-linearised) training, small alpha -> rich (feature-learning) training."""
    if architecture == 'mlp':
        x = features(game)
        if alpha is None:
            return lambda theta: mlp_policy(theta, x)
        base = mlp_logits(theta0.detach(), x)
        return lambda theta: (alpha * (mlp_logits(theta, x) - base)).softmax(-1)
    shape = (game.horizon, len(game.mu), -1)
    return lambda theta: theta.view(shape).softmax(-1)


def initial_thetas(game, seed, architecture='mlp'):
    """Player i of experiment seed s uses torch seed 2s+i. The tabular control starts from exactly
    the same action probabilities as the MLP (its logits are the MLP's log-probabilities)."""
    x = features(game)
    thetas = [init_mlp(x.shape[-1], 2 * seed + i) for i in range(2)]
    if architecture == 'tabular':
        thetas = [mlp_policy(theta, x).log().flatten() for theta in thetas]
    return thetas


# ============================================================================ 4. measurement and training

def policy_tv(p, q):
    """Total-variation distance between action distributions, per (time, state)."""
    return 0.5 * np.abs(p - q).sum(-1)


def entropy(p):
    return -(p * np.log(np.maximum(p, np.finfo(float).tiny))).sum(-1)


def terminal_outcomes(game, final_distribution):
    """[3, 3] matrix of P(P1 ends at A/B/N, P2 ends at A/B/N)."""
    index = 3 * game.labels[:, 0] + game.labels[:, 1]
    return np.bincount(index, weights=final_distribution, minlength=9).reshape(3, 3)


def average_over_opponent(game, p, player):
    """Remove all dependence on the opponent's position (keep own position and time)."""
    cells = game.grid_size ** 2
    shaped = p.reshape(game.horizon, cells, cells, -1)
    mean = shaped.mean(axis=2 if player == 0 else 1, keepdims=True)
    return np.broadcast_to(mean, shaped.shape).reshape(p.shape).copy()


def measure(game, policies, initial):
    """One row of exact diagnostics for a Game-B policy profile."""
    m = regret_metrics(game, policies)
    d = occupancy(game, policies)
    if not np.allclose(d.sum(-1), 1, atol=1e-12, rtol=0):
        raise ValueError('occupancy does not conserve probability')
    out = terminal_outcomes(game, d[-1])
    row = {f'{k}{i + 1}': float(m[k][i]) for k in 'JBR' for i in range(2)}
    row.update(nashconv=m['nashconv'], max_regret=m['max_regret'], same_goal=out[0, 0] + out[1, 1])
    for i, p in enumerate(policies):
        marginal = out.sum(axis=1 if i == 0 else 0)
        row[f'entropy{i + 1}'] = entropy(p).mean()
        row[f'tv_initial{i + 1}'] = policy_tv(p, initial[i]).mean()
        row[f'opponent_conditioning_tv{i + 1}'] = policy_tv(p, average_over_opponent(game, p, i)).mean()
        row.update({f'goal_{x}{i + 1}': marginal[k] for k, x in enumerate(LABELS)})
    row.update({f'outcome_{x}{y}': out[a, b] for a, x in enumerate(LABELS) for b, y in enumerate(LABELS)})
    return row


@dataclass
class Run:
    """A finished training run: its config, logged metrics and stored parameter checkpoints."""
    path: Path
    config: dict
    metrics: pd.DataFrame
    checkpoint_steps: list
    thetas: list            # thetas[i] has shape [n_checkpoints, n_params]

    @property
    def game(self):
        return make_game_b(self.config['mode'])

    @property
    def final(self):
        return self.metrics.iloc[-1]

    def theta(self, step):
        k = self.checkpoint_steps.index(step)
        return [torch.tensor(t[k]) for t in self.thetas]

    def policies(self, step):
        alpha = self.config.get('alpha')
        theta0 = initial_thetas(self.game, self.config['seed']) if alpha is not None else [None, None]
        return [make_policy(self.game, self.config['architecture'], alpha, t0)(theta).detach().numpy()
                for theta, t0 in zip(self.theta(step), theta0)]


def load_run(path):
    path = Path(path)
    ck = np.load(path / 'checkpoints.npz')
    return Run(path, json.loads((path / 'config.json').read_text()), pd.read_csv(path / 'metrics.csv'),
               ck['steps'].tolist(), [ck['theta1'], ck['theta2']])


def train(path, mode='coordination', seed=0, steps=None, eta=None, architecture='mlp', start_step=0,
          freeze=None, init=None, init_note='seeded', measure_every=None, checkpoint_every=None, alpha=None):
    """Simultaneous exact own-return gradient ascent; returns the cached run if it already exists.

    Both players' gradients are computed at the same (pre-update) profile, then both step:
        theta_i <- theta_i + eta * grad_{theta_i} J_i.
    init       optional pair of flat parameter vectors to start from (default: seeded initialisation)
    init_note  short description of `init`, stored in config.json and checked when loading the cache
    freeze     index (0 or 1) of a player whose parameters stay fixed
    alpha      lazy/rich output scale (see make_policy); the step size becomes eta / alpha^2.
               The policy is centred on the seed's initial weights, also when resuming from `init`.
    """
    T = PARAMS['training']
    config = dict(mode=mode, seed=seed, architecture=architecture, start_step=start_step,
                  steps=T['steps'] if steps is None else steps, eta=T['learning_rate'] if eta is None else eta,
                  freeze=freeze, init=init_note,
                  measure_every=measure_every or T['measure_every'],
                  checkpoint_every=checkpoint_every or T['checkpoint_every'])
    if alpha is not None:
        if architecture != 'mlp':
            raise ValueError('alpha scaling needs the MLP')
        config['alpha'] = alpha      # only stored when used, so existing cached configs still match
    step_size = config['eta'] / alpha ** 2 if alpha is not None else config['eta']
    path = Path(path)
    if (path / 'metrics.csv').exists():
        run = load_run(path)
        if run.config != config:
            raise ValueError(f'Cached run {path} was made with {run.config}, not {config}. '
                             'Delete the folder to recompute it.')
        return run

    game = make_game_b(mode)
    thetas = [t.detach().clone() for t in (init if init is not None else initial_thetas(game, seed, architecture))]
    centres = initial_thetas(game, seed) if alpha is not None else [None, None]
    policy_fns = [make_policy(game, architecture, alpha, c) for c in centres]
    initial = [f(t).detach().numpy() for f, t in zip(policy_fns, thetas)]
    end, rows, ck_steps, ck = config['steps'], [], [], ([], [])
    for k in range(start_step, end + 1):
        leaves = [t.detach().requires_grad_(True) for t in thetas]
        probs = [f(t) for f, t in zip(policy_fns, leaves)]
        J = returns_torch(game, probs)
        grads = [torch.autograd.grad(J[i], leaves[i], retain_graph=i == 0)[0] for i in range(2)]
        if not all(torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f'non-finite gradient at step {k}')
        if k in (start_step, end) or k % config['measure_every'] == 0:
            row = dict(step=k, **measure(game, [p.detach().numpy() for p in probs], initial))
            row.update(grad_norm1=float(grads[0].norm()), grad_norm2=float(grads[1].norm()))
            rows.append(row)
        if k in (start_step, end) or k % config['checkpoint_every'] == 0:
            ck_steps.append(k)
            for i in range(2):
                ck[i].append(thetas[i].numpy().copy())
        if k == end:
            break
        thetas = [t if i == freeze else t.add(g, alpha=step_size) for i, (t, g) in enumerate(zip(thetas, grads))]

    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / 'checkpoints.npz', steps=np.array(ck_steps), theta1=np.array(ck[0]), theta2=np.array(ck[1]))
    (path / 'config.json').write_text(json.dumps(config, indent=2))
    pd.DataFrame(rows).to_csv(path / 'metrics.csv', index=False)   # written last: marks the run complete
    return load_run(path)


def pilot_run():
    """The 500-step seed-0 coordination pilot (notebook 02)."""
    E = PARAMS['experiments']['e1_pilot']
    return train(RESULTS / '02_coordination_pilot' / 'runs' / 'e1_pilot_seed0', seed=E['seed'], steps=E['steps'],
                 measure_every=E['measure_every'], checkpoint_every=E['checkpoint_every'])


def baseline_run(mode, seed):
    """The standard 5000-step run of one reward mode and seed. Coordination discovery seeds belong
    to notebook 04; everything else to notebook 05."""
    long_coord = mode == 'coordination' and seed in PARAMS['seeds']['discovery']
    folder = '04_coordination_long_runs' if long_coord else '05_reward_modes'
    return train(RESULTS / folder / 'runs' / f'{mode}_seed{seed}', mode=mode, seed=seed)


def first_step_below(run, threshold, column='max_regret'):
    hit = run.metrics.loc[run.metrics[column] <= threshold, 'step']
    return int(hit.iloc[0]) if len(hit) else None


# ============================================================================ 5. diagnostics

def cross_play(game, profiles_p1, profiles_p2):
    """Exact J and R for every pairing of a P1 policy with a P2 policy: arrays [n1, n2, 2]."""
    J = np.zeros((len(profiles_p1), len(profiles_p2), 2))
    R = np.zeros_like(J)
    for a, p in enumerate(profiles_p1):
        for b, q in enumerate(profiles_p2):
            m = regret_metrics(game, [p, q])
            J[a, b], R[a, b] = m['J'], m['R']
    return J, R


def matrix_equilibrium(a):
    """Minimax strategies and value of the zero-sum matrix game `a` (row player maximises)."""
    n, m = a.shape
    opts = dict(method='highs')
    row = linprog(np.r_[np.zeros(n), -1], A_ub=np.c_[-a.T, np.ones(m)], b_ub=np.zeros(m),
                  A_eq=[np.r_[np.ones(n), 0]], b_eq=[1], bounds=[(0, None)] * n + [(None, None)], **opts)
    col = linprog(np.r_[np.zeros(m), 1], A_ub=np.c_[a, -np.ones(n)], b_ub=np.zeros(n),
                  A_eq=[np.r_[np.ones(m), 0]], b_eq=[1], bounds=[(0, None)] * m + [(None, None)], **opts)
    if not (row.success and col.success) or abs(row.x[-1] - col.x[-1]) > 1e-8:
        raise RuntimeError('minimax LP failed')
    p, q = row.x[:-1], col.x[:-1]
    return p, q, float(p @ a @ q)


def minimax_equilibrium(game):
    """Backward-induction minimax policies and values of a finite-horizon zero-sum Markov game."""
    if not np.allclose(game.reward[..., 0] + game.reward[..., 1], 0, atol=1e-13):
        raise ValueError('game is not zero-sum')
    H, S = game.horizon, len(game.mu)
    p = np.zeros((H, S, game.transition.shape[1]))
    q = np.zeros((H, S, game.transition.shape[2]))
    v = np.zeros((H + 1, S))
    for t in reversed(range(H)):
        a = game.reward[t, ..., 0] + game.gamma * v[t + 1, game.transition]
        for s in range(S):
            p[t, s], q[t, s], v[t, s] = matrix_equilibrium(a[s])
    return p, q, v


def learning_field(game, z, policy, n1):
    """F(z) = (grad_1 J_1, grad_2 J_2) at the concatenated parameters z = (theta_1, theta_2)."""
    J = returns_torch(game, [policy(z[:n1]), policy(z[n1:])])
    g1 = torch.autograd.grad(J[0], z, create_graph=True, retain_graph=True)[0]
    g2 = torch.autograd.grad(J[1], z, create_graph=True)[0]
    return torch.cat((g1[:n1], g2[n1:]))


def field_jacobian(game, z, policy, n1):
    """F and its full Jacobian DF (one backward pass per row)."""
    z = z.detach().clone().requires_grad_(True)
    field = learning_field(game, z, policy, n1)
    rows = [torch.autograd.grad(field[k], z, retain_graph=True)[0] for k in range(len(z))]
    return field.detach().numpy(), torch.stack(rows).numpy()


def finite_difference_check(game, z, policy, n1, DF, eps_list, seed=0):
    """Compare DF @ d with central differences of F along a random direction d. Only step sizes
    that leave every ReLU activation pattern unchanged are valid comparisons."""
    x = features(game)
    d = torch.randn(z.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    d /= d.norm()
    masks = lambda w: [h > 0 for th in (w[:n1], w[n1:]) for h in mlp_preactivations(th, x)]
    base, records = masks(z), []
    for eps in eps_list:
        plus, minus = (z + eps * d).requires_grad_(True), (z - eps * d).requires_grad_(True)
        same = all(torch.equal(a, b) and torch.equal(a, c) for a, b, c in zip(base, masks(plus), masks(minus)))
        fd = ((learning_field(game, plus, policy, n1) - learning_field(game, minus, policy, n1)) / (2 * eps)).detach().numpy()
        exact = DF @ d.numpy()
        records.append(dict(eps=eps, relu_patterns_unchanged=same,
                            relative_error=float(np.linalg.norm(fd - exact) / max(np.linalg.norm(exact), 1e-12))))
    return records


def policy_singular_values(game, theta, policy):
    """Singular values of d(policy probabilities)/d(theta) and d(centred logits)/d(theta)."""
    probs = lambda th: policy(th).flatten()
    logits = lambda th: (lambda lp: (lp - lp.mean(-1, keepdim=True)).flatten())(policy(th).log())
    jac = lambda f: torch.autograd.functional.jacobian(f, theta, vectorize=True).numpy()
    return dict(probability=np.linalg.svd(jac(probs), compute_uv=False),
                centred_logit=np.linalg.svd(jac(logits), compute_uv=False))


# ============================================================================ 6. plotting helpers

PLAYER_COLORS = ['#257de0', '#f47230']        # player 1 blue, player 2 orange (fixed everywhere)
MODE_COLORS = {'coordination': '#257de0', 'zero_sum': '#f47230', 'general_sum': '#00b894'}
GREY = '#8c8c8c'


def set_style():
    plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .25, 'grid.linewidth': .6,
                         'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2,
                         'legend.frameon': False, 'legend.fontsize': 8, 'axes.titlesize': 10,
                         'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8})


def results_dir(name):
    """experiments/results/<name>/ with figures/ and data/ (tables, arrays); train() adds runs/."""
    out = RESULTS / name
    for sub in ['figures', 'data']:
        (out / sub).mkdir(parents=True, exist_ok=True)
    return out


def save_figure(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / 'figures' / f'{name}.png', dpi=150)


def cached_npz(path, compute):
    """Load `path` if it exists, otherwise compute a dict of arrays and save it there."""
    path = Path(path)
    if path.exists():
        return dict(np.load(path, allow_pickle=False))
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)
    return result


def draw_policy_arrows(ax, game, p, player, t, opponent_cell):
    """Expected movement of `player` at time t from every own cell, with the opponent fixed at
    `opponent_cell`. Moves that hit the wall count as staying; grey text = P(no movement)."""
    n = game.grid_size
    opp = n * opponent_cell[0] + opponent_cell[1]
    for own in range(n * n):
        s = own * n * n + opp if player == 0 else opp * n * n + own
        pos = np.array(divmod(own, n))
        displacement = np.array([np.array(move(pos, a, n)) - pos for a in range(5)])
        dy, dx = p[t, s] @ displacement
        ax.arrow(pos[1], pos[0], .65 * dx, .65 * dy, head_width=.06, length_includes_head=True, color='black')
        ax.text(pos[1], pos[0] + .22, f'{p[t, s][(displacement == 0).all(1)].sum():.2f}', ha='center', fontsize=7, color='grey')
    goals = PARAMS['games']['B']['goals']
    for name, colour in [('A', 'tab:blue'), ('B', 'tab:orange')]:
        r, c = goals[name]
        ax.scatter([c], [r], s=300, c=colour, alpha=.25)
        ax.text(c, r - .25, name, ha='center', fontsize=9)
    ax.set(xlim=(-.5, n - .5), ylim=(n - .5, -.5), xticks=range(n), yticks=range(n))
    ax.grid(alpha=.2)
