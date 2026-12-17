"""Two-player grid games with Prisoner's-Dilemma payoffs on bigger grids (notebooks 15+).

A game is an n x n grid (optionally with walls). Both players move simultaneously for H steps (up, down,
left, right, stay; moving into a wall or off the grid means staying). Every cell carries a label for each
player, C (cooperate), D (defect) or N (neither), and payoffs are a stage game over the two players' labels:

    terminal   paid once, for the cells after the last move (like Game B);
    every      paid after every move (a repeated PD in which a player's position is its action).

Payoffs are divided by `scale` = payoff range x (number of paid steps), so returns, regrets and NashConv are
in units of the payoff range: a regret of 1 is the largest possible.

Everything is exact and batched over K parameter pairs (one pair per training seed, or per Langevin chain):
returns J, best-response values B over all time-dependent Markov policies on the joint state (the best
response may always condition on both positions), regrets R = B - J and occupancies. Policies are ReLU MLPs
whose input is (own row, own column, other row, other column, t) scaled to [0, 1] ('full' observation), or
(own row, own column, t) ('blind').
"""
import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


@contextmanager
def durable(path):
    """Open `path` for binary writing through a temporary file that is fsynced and renamed into place on success.
    The run caches are keyed on files existing, and a crash on 2026-12-16 left zero-length files under the final
    names; with this, a crash leaves either the complete file or none."""
    path = Path(path)
    tmp = path.with_name(path.name + '.part')
    with open(tmp, 'wb') as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])   # up, down, left, right, stay
C, D, N = 0, 1, 2
LABELS = 'CDN'


# ============================================================================ payoff tables

def pd_table(R=3., S=0., T=5., P=1., none=-1., loner=None):
    """[3, 3, 2] stage payoffs over (label of P1, label of P2), labels C, D, N.

    Default: a player that ends on no goal (N) gets `none`, and its partner is paid as if the absent player had
    defected (no cooperation without a partner). With `loner` = sigma (optional PD, Hauert et al. 2002), anyone
    meeting an absent partner, and the absent player itself, gets sigma."""
    own = np.array([[R, S, S], [T, P, P], [none, none, none]], dtype=float)
    if loner is not None:
        own = np.array([[R, S, loner], [T, P, loner], [loner, loner, loner]], dtype=float)
    return np.stack([own, own.T], axis=-1)              # player 2's payoff is the transpose


# ============================================================================ the game

@dataclass(eq=False)
class GridGame:
    name: str
    n: int                                   # grid side
    horizon: int
    table: np.ndarray                        # [3, 3, 2] raw stage payoffs over labels
    goals: dict                              # {player: {'C': [cells], 'D': [cells]}} in (row, col)
    start: tuple                             # ((r1, c1), (r2, c2))
    reward: str = 'terminal'                 # 'terminal' or 'every'
    gamma: float = 1.0
    walls: tuple = ()
    observe: str = 'full'                    # 'full', 'blind', or 'full+d' / 'full+c' / 'full+far' (adds one bit:
                                             # on own D cell / on own C cell / two rows below own start)
    widths: tuple = (32, 32)
    torch_cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        walls = {tuple(w) for w in self.walls}
        self.cells = np.array([(r, c) for r in range(self.n) for c in range(self.n) if (r, c) not in walls])
        index = {tuple(map(int, c)): i for i, c in enumerate(self.cells)}
        self.n_cells = Nc = len(self.cells)
        self.next_cell = np.empty((Nc, 5), dtype=int)
        for i, cell in enumerate(self.cells):
            for a, m in enumerate(MOVES):
                new = (int(cell[0] + m[0]), int(cell[1] + m[1]))
                self.next_cell[i, a] = index.get(new, i) if 0 <= new[0] < self.n and 0 <= new[1] < self.n else i
        self.label = np.full((2, Nc), N, dtype=int)
        for player in (0, 1):
            for name, code in (('C', C), ('D', D)):
                for cell in self.goals[player].get(name, []):
                    self.label[player, index[tuple(cell)]] = code
        self.S = Nc * Nc                                     # joint state s = cell1 * Nc + cell2
        c1, c2 = np.divmod(np.arange(self.S), Nc)
        self.cell_of = np.stack([c1, c2])                    # [2, S]
        n1, n2 = self.next_cell[c1], self.next_cell[c2]       # [S, 5]
        self.next_state = n1[:, :, None] * Nc + n2[:, None, :]   # [S, 5, 5]
        self.s0 = index[tuple(self.start[0])] * Nc + index[tuple(self.start[1])]
        steps_paid = self.horizon if self.reward == 'every' else 1
        paid = sum(self.gamma ** t for t in range(self.horizon)) if self.reward == 'every' else 1.0
        self.range = float(self.table.max() - self.table.min())
        self.scale = self.range * paid                       # J, B, R are in units of the payoff range
        self.steps_paid = steps_paid
        self.stage = self.table[self.label[0][c1], self.label[1][c2]] / self.scale   # [S, 2], paid on arrival
        self.n_inputs = {'full': 5, 'blind': 3, 'full+d': 6, 'full+c': 6, 'full+far': 6}[self.observe]

    # ------------------------------------------------------------------ torch tensors (cached)
    def T(self, name):
        if name not in self.torch_cache:
            value = {'next_state': lambda: torch.as_tensor(self.next_state.reshape(self.S, 25)),
                     'stage': lambda: torch.as_tensor(self.stage, dtype=torch.float64),
                     'x0': lambda: self.features(0), 'x1': lambda: self.features(1)}[name]()
            self.torch_cache[name] = value
        return self.torch_cache[name]

    def features(self, player):
        """[H * S, d] network inputs, own position first."""
        scale = max(self.n - 1, 1)
        own = self.cells[self.cell_of[player]] / scale
        other = self.cells[self.cell_of[1 - player]] / scale
        rows = []
        for t in range(self.horizon):
            time = np.full((self.S, 1), t / max(self.horizon - 1, 1))
            if self.observe == 'blind':
                parts = [own, time]
            else:
                parts = [own, other, time]
            if self.observe in ('full+d', 'full+c'):     # one extra bit: is the player on its own D (or C) cell?
                code = D if self.observe == 'full+d' else C
                parts.append((self.label[player][self.cell_of[player]] == code).astype(float)[:, None])
            elif self.observe == 'full+far':              # control: a bit for a cell that does not separate C from D
                far = (self.start[player][0] + 2, self.start[player][1])
                cells = self.cells[self.cell_of[player]]
                parts.append(((cells[:, 0] == far[0]) & (cells[:, 1] == far[1])).astype(float)[:, None])
            rows.append(np.concatenate(parts, axis=1))
        return torch.as_tensor(np.concatenate(rows), dtype=torch.float64)

    # ------------------------------------------------------------------ policies
    @property
    def layer_shapes(self):
        sizes = [self.n_inputs, *self.widths, 5]
        return [(sizes[k + 1], sizes[k]) for k in range(len(sizes) - 1)]

    @property
    def n_params(self):
        return sum(o * i + o for o, i in self.layer_shapes)

    def init(self, torch_seed):
        """PyTorch-default initialisation of one player's MLP as a flat float64 vector."""
        with torch.random.fork_rng():
            torch.manual_seed(torch_seed)
            layers = [torch.nn.Linear(i, o) for o, i in self.layer_shapes]
        return torch.cat([p.detach().double().flatten() for layer in layers for p in layer.parameters()])

    def logits(self, theta, player):
        """theta [K, P] -> logits [K, H, S, 5]."""
        x = self.T(f'x{player}')
        h, off = x.expand(theta.shape[0], -1, -1), 0
        shapes = self.layer_shapes
        for k, (o, i) in enumerate(shapes):
            W = theta[:, off:off + o * i].view(-1, o, i)
            off += o * i
            b = theta[:, off:off + o]
            off += o
            h = torch.baddbmm(b[:, None, :], h, W.transpose(1, 2))
            if k < len(shapes) - 1:
                h = torch.relu(h)
        return h.view(theta.shape[0], self.horizon, self.S, 5)

    def policy(self, theta, player):
        return self.logits(theta, player).softmax(-1)

    # ------------------------------------------------------------------ exact dynamic programming
    def _arrival(self, t):
        """Stage reward [S, 2] received on arriving in a state after move t (0-based)."""
        stage = self.T('stage')
        if self.reward == 'every' or t == self.horizon - 1:
            return stage * self.gamma ** t if self.reward == 'every' else stage
        return torch.zeros_like(stage)

    def returns(self, p, q):
        """Exact J [K, 2] for policies p, q [K, H, S, 5]."""
        nxt = self.T('next_state')
        V = torch.zeros(p.shape[0], self.S, 2, dtype=torch.float64)
        for t in reversed(range(self.horizon)):
            W = self._arrival(t) + V                         # discounting is inside _arrival
            G = W[:, nxt].view(-1, self.S, 5, 5, 2)
            V = torch.einsum('ksa,ksb,ksabj->ksj', p[:, t], q[:, t], G)
        return V[:, self.s0]

    def best_values(self, p, q):
        """Best-response values B [K, 2]: each player against the other's frozen policy."""
        nxt = self.T('next_state')
        K = p.shape[0]
        W1 = torch.zeros(K, self.S, dtype=torch.float64)
        W2 = torch.zeros(K, self.S, dtype=torch.float64)
        for t in reversed(range(self.horizon)):
            r = self._arrival(t)
            G1 = (r[:, 0] + W1)[:, nxt].view(K, self.S, 5, 5)
            G2 = (r[:, 1] + W2)[:, nxt].view(K, self.S, 5, 5)
            W1 = torch.einsum('ksb,ksab->ksa', q[:, t], G1).max(-1).values
            W2 = torch.einsum('ksa,ksab->ksb', p[:, t], G2).max(-1).values
        return torch.stack([W1[:, self.s0], W2[:, self.s0]], -1)

    def regrets(self, theta1, theta2):
        """J, B, R [K, 2] for parameter batches [K, P] (differentiable)."""
        p, q = self.policy(theta1, 0), self.policy(theta2, 1)
        J, B = self.returns(p, q), self.best_values(p, q)
        return J, B, B - J

    def occupancy(self, p, q):
        """State distribution at t = 0..H, [K, H+1, S]."""
        nxt = self.T('next_state').flatten()
        K = p.shape[0]
        d = torch.zeros(K, self.S, dtype=torch.float64)
        d[:, self.s0] = 1
        out = [d]
        for t in range(self.horizon):
            w = d[:, :, None, None] * p[:, t, :, :, None] * q[:, t, :, None, :]
            d = torch.zeros(K, self.S, dtype=torch.float64).index_add_(1, nxt, w.reshape(K, -1))
            out.append(d)
        return torch.stack(out, 1)

    def label_distribution(self, occ):
        """Joint distribution of (label1, label2): final cells [K, 3, 3] for 'terminal', or the
        reward-weighted average over paid steps for 'every'."""
        idx = torch.as_tensor(3 * self.label[0][self.cell_of[0]] + self.label[1][self.cell_of[1]])
        if self.reward == 'terminal':
            d = occ[:, -1]
        else:
            w = torch.tensor([self.gamma ** t for t in range(self.horizon)], dtype=torch.float64)
            d = (occ[:, 1:] * w[None, :, None]).sum(1) / w.sum()
        return torch.zeros(occ.shape[0], 9, dtype=torch.float64).index_add_(1, idx, d).view(-1, 3, 3)

    # ------------------------------------------------------------------ validation helpers
    def to_core(self):
        """The same game as a core.Game, for checks against core.evaluate / core.best_response."""
        from core import Game
        nxt = self.next_state
        reward = np.zeros((self.horizon, self.S, 5, 5, 2))
        for t in range(self.horizon):
            reward[t] = self._arrival(t).numpy()[nxt]
        mu = np.zeros(self.S)
        mu[self.s0] = 1
        # discounting is already inside the rewards, so the core game uses gamma = 1
        return Game(nxt, reward, mu, 1.0, np.zeros((self.S, 1)), self.name)


def make_game(spec):
    """Build a GridGame from a parameters.yaml spec (a dict)."""
    s = dict(spec)
    table = pd_table(**s.pop('payoffs', {}))
    goals = {0: s.pop('goals_p1'), 1: s.pop('goals_p2')}
    start = (tuple(s.pop('start_p1')), tuple(s.pop('start_p2')))
    widths = tuple(s.pop('widths', (32, 32)))
    walls = tuple(tuple(w) for w in s.pop('walls', []))
    return GridGame(s.pop('name'), s.pop('n'), s.pop('horizon'), table, goals, start, walls=walls,
                    widths=widths, **s)


# ============================================================================ training (batched over seeds)

def measure_batch(game, p, q):
    """Exact diagnostics for K profiles: one dict of [K] arrays."""
    with torch.no_grad():
        J, B = game.returns(p, q), game.best_values(p, q)
        R = B - J
        occ = game.occupancy(p, q)
        L = game.label_distribution(occ)
        ent = [-(x * x.clamp_min(1e-300).log()).sum(-1).mean((1, 2)) for x in (p, q)]
    out = {f'{k}{i + 1}': v[:, i].numpy() for k, v in (('J', J), ('B', B), ('R', R)) for i in range(2)}
    out['nashconv'] = R.sum(1).numpy()
    out['max_regret'] = R.max(1).values.numpy()
    for a in range(3):
        for b in range(3):
            out[f'out_{LABELS[a]}{LABELS[b]}'] = L[:, a, b].numpy()
    for i in range(2):
        marg = L.sum(2 if i == 0 else 1)
        for a in range(3):
            out[f'{LABELS[a]}{i + 1}'] = marg[:, a].numpy()
        out[f'entropy{i + 1}'] = ent[i].numpy()
    return out


def train(game, seeds, steps, eta, path=None, measure_every=50, checkpoint_every=500, init=None,
          init_note='seeded', freeze=None, log=None, temperature=0.0, noise_seed=0, weight_decay=0.0,
          norm='free'):
    """Simultaneous exact own-return gradient ascent for all seeds at once (seeds are independent).

    theta_i <- theta_i + eta * grad_{theta_i} J_i [+ sqrt(2 eta T) xi],  both gradients at the same profile.
    temperature T > 0 adds Langevin noise (xi standard normal, its own stream per player and seed).
    weight_decay a adds -eta * a * theta_i: Langevin then samples exp(-(R_i + a |theta_i|^2 / 2) / T) for a
    frozen opponent, a Gaussian prior that keeps the weights bounded.
    norm='fixed' rescales each noisy update to the norm the noiseless update would have given, so the noise
    moves the weights only along spheres: it removes the outward drift that isotropic noise causes in high
    dimension (|theta|^2 grows by 2 eta T P per step). norm='sphere' keeps every |theta_i| at its initial value:
    Langevin on a sphere, whose stationary law (opponent frozen) has density ~ exp(J_i / T) on the sphere.
    Player i of seed s is initialised with torch seed 2s + i (as in core.py). Cached in `path`."""
    etas = tuple(float(e) for e in eta) if isinstance(eta, (list, tuple)) else (eta, eta)   # per-player steps
    config = dict(game=game.name, seeds=list(seeds), steps=steps, eta=list(etas) if isinstance(eta, (list, tuple)) else eta,
                  measure_every=measure_every, checkpoint_every=checkpoint_every, init=init_note, freeze=freeze)
    if temperature:
        config.update(temperature=temperature, noise_seed=noise_seed)
    if weight_decay:
        config.update(weight_decay=weight_decay)
    if norm != 'free':
        config.update(norm=norm)
    gen = torch.Generator().manual_seed(noise_seed)
    if path is not None and (Path(path) / 'metrics.csv').exists():
        run = load(path)
        if run['config'] != config:
            raise ValueError(f'{path} holds {run["config"]}, not {config}')
        return run
    th = init if init is not None else [torch.stack([game.init(2 * s + i) for s in seeds]) for i in range(2)]
    th = [t.detach().clone() for t in th]
    radius = [t.norm(dim=1, keepdim=True) for t in th]
    rows, ck_steps, ck = [], [], ([], [])
    progress = max(steps // 10, 1) if (path is not None and os.environ.get('GRIDPD_PROGRESS')) else 0
    for k in range(steps + 1):
        if progress and k % progress == 0:                       # opt-in progress line for long background sweeps
            print(f'{time.strftime("%H:%M:%S")} {Path(path).name}: update {k} / {steps}', flush=True)
        leaves = [t.detach().requires_grad_(True) for t in th]
        p, q = game.policy(leaves[0], 0), game.policy(leaves[1], 1)
        J = game.returns(p, q)
        if freeze == 0:                                          # a frozen player's gradient is not needed
            g1, g2 = torch.zeros_like(th[0]), torch.autograd.grad(J[:, 1].sum(), leaves[1])[0]
        elif freeze == 1:
            g1, g2 = torch.autograd.grad(J[:, 0].sum(), leaves[0])[0], torch.zeros_like(th[1])
        else:
            g1, = torch.autograd.grad(J[:, 0].sum(), leaves[0], retain_graph=True)
            g2, = torch.autograd.grad(J[:, 1].sum(), leaves[1])
        if k % measure_every == 0 or k == steps:
            m = measure_batch(game, p.detach(), q.detach())
            m['grad1'], m['grad2'] = g1.norm(dim=1).numpy(), g2.norm(dim=1).numpy()
            for j, s in enumerate(seeds):
                rows.append(dict(step=k, seed=s, **{key: float(v[j]) for key, v in m.items()}))
            if log:
                log(k, m)
        if k % checkpoint_every == 0 or k == steps:
            ck_steps.append(k)
            for i in range(2):
                ck[i].append(th[i].numpy().copy())
        if k == steps:
            break
        step = [e * (g - weight_decay * t) for e, g, t in zip(etas, (g1, g2), th)]
        target = [(t + s).norm(dim=1, keepdim=True) for t, s in zip(th, step)]   # noiseless norms
        if temperature:
            step = [s + (2 * e * temperature) ** .5 * torch.randn(s.shape, generator=gen, dtype=torch.float64)
                    for e, s in zip(etas, step)]
        new = [t + s for t, s in zip(th, step)]
        if norm == 'fixed':
            new = [x * (r / x.norm(dim=1, keepdim=True)) for x, r in zip(new, target)]
        elif norm == 'sphere':                                   # stay on the sphere of the initial radius
            new = [x * (r / x.norm(dim=1, keepdim=True)) for x, r in zip(new, radius)]
        th = [t if i == freeze else x for i, (t, x) in enumerate(zip(th, new))]
    run = dict(config=config, metrics=pd.DataFrame(rows), steps=ck_steps,
               theta=[np.array(ck[0]), np.array(ck[1])])          # theta[i]: [n_checkpoints, K, P]
    if path is not None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with durable(path / 'checkpoints.npz') as f:
            np.savez_compressed(f, steps=np.array(ck_steps), theta1=run['theta'][0], theta2=run['theta'][1])
        with durable(path / 'config.json') as f:
            f.write(json.dumps(config, indent=2).encode())
        with durable(path / 'metrics.csv') as f:              # last: its existence marks a finished run
            f.write(run['metrics'].to_csv(index=False).encode())
    return run


def load(path):
    path = Path(path)
    ck = np.load(path / 'checkpoints.npz')
    return dict(config=json.loads((path / 'config.json').read_text()), metrics=pd.read_csv(path / 'metrics.csv'),
                steps=ck['steps'].tolist(), theta=[ck['theta1'], ck['theta2']])


def thetas_at(run, step, seed_index=None):
    k = run['steps'].index(step)
    th = [torch.as_tensor(run['theta'][i][k]) for i in range(2)]
    return th if seed_index is None else [t[seed_index:seed_index + 1] for t in th]


# ============================================================================ geometry of the regret landscape

def joint(theta1, theta2):
    """Concatenate one parameter pair into z = (theta1, theta2), shape [2P]."""
    return torch.cat([theta1.reshape(-1), theta2.reshape(-1)])


def split(game, z):
    P = game.n_params
    return z[..., :P], z[..., P:]


def objective(game, name):
    """f(z [K, 2P]) -> [K] for name in R1, R2, sum (NashConv), diff (R1 - R2), J1, J2, -J1, -J2."""
    def f(z):
        a, b = split(game, z)
        J, B, R = game.regrets(a, b)
        return {'R1': R[:, 0], 'R2': R[:, 1], 'sum': R.sum(1), 'diff': R[:, 0] - R[:, 1],
                'J1': J[:, 0], 'J2': J[:, 1], '-J1': -J[:, 0], '-J2': -J[:, 1]}[name]
    return f


def field(game, z, create_graph=False):
    """Learning field F(z) = (grad_1 J_1, grad_2 J_2) at a single z [2P]."""
    z = z.detach().requires_grad_(True)
    a, b = split(game, z)
    J = game.returns(game.policy(a[None], 0), game.policy(b[None], 1))[0]
    g1, = torch.autograd.grad(J[0], z, create_graph=create_graph, retain_graph=True)
    g2, = torch.autograd.grad(J[1], z, create_graph=create_graph)
    P = game.n_params
    return torch.cat([g1[:P], g2[P:]]), z


def game_jacobian(game, z):
    """Full Jacobian DF [2P, 2P] of the learning field (row k = gradient of F_k), exact by autograd."""
    F, zz = field(game, z, create_graph=True)
    rows = [torch.autograd.grad(F[k], zz, retain_graph=True)[0] for k in range(len(F))]
    return F.detach(), torch.stack(rows).detach()


def hessian(game, z, name):
    """Full Hessian [2P, 2P] of the objective `name` at z (exact by autograd)."""
    f = objective(game, name)
    zz = z.detach().requires_grad_(True)
    g, = torch.autograd.grad(f(zz[None])[0], zz, create_graph=True)
    return torch.stack([torch.autograd.grad(g[k], zz, retain_graph=True)[0] for k in range(len(g))]).detach()


def decompose(DF, P):
    """Symmetric (potential) and antisymmetric (rotational) parts of the game Jacobian, overall and in the
    cross-player blocks only (the own blocks of DF are Hessians, hence symmetric)."""
    S, A = (DF + DF.T) / 2, (DF - DF.T) / 2
    cross = torch.zeros_like(DF, dtype=torch.bool)
    cross[:P, P:] = cross[P:, :P] = True
    fro = lambda M: float(M.norm())
    return dict(rotation_fraction=fro(A) / max(fro(DF), 1e-300),
                cross_rotation_fraction=fro(A[cross]) / max(fro(DF[cross]), 1e-300),
                cross_norm=fro(DF[cross]), own_norm=fro(DF[~cross]))


def langevin_llc(game, z_star, names, blocks, chains=4, n_beta=100., gamma=100., eps=1e-3, burn_in=200,
                 draws=400, seed=0, shared_noise=True):
    """Localized Langevin estimates lambda_hat = n_beta (E f - f(z*)) at z* [2P] (as in llc.py), for every
    (objective, block) pair; block in {'joint', 'p1', 'p2'} says which player's weights move. All
    configurations share their noise streams when shared_noise (common random numbers).
    Returns a DataFrame with one row per configuration (mean, SE over chains, f*, |grad f(z*)| on the block)."""
    P = game.n_params
    configs = [(f, b) for f in names for b in blocks]
    K = len(configs) * chains
    masks = torch.zeros(K, 2 * P, dtype=torch.float64)
    for c, (_, b) in enumerate(configs):
        rows = slice(c * chains, (c + 1) * chains)
        if b in ('joint', 'p1'):
            masks[rows, :P] = 1
        if b in ('joint', 'p2'):
            masks[rows, P:] = 1
    fs = [objective(game, f) for f in names]
    which = torch.tensor([names.index(f) for f, _ in configs]).repeat_interleave(chains)

    def f_all(z):
        a, b = split(game, z)
        J, B, R = game.regrets(a, b)
        vals = {'R1': R[:, 0], 'R2': R[:, 1], 'sum': R.sum(1), 'diff': R[:, 0] - R[:, 1],
                'J1': J[:, 0], 'J2': J[:, 1], '-J1': -J[:, 0], '-J2': -J[:, 1]}
        stacked = torch.stack([vals[n] for n in names], 1)            # [K, n_names]
        return stacked.gather(1, which[:, None])[:, 0]

    gen = torch.Generator().manual_seed(seed)
    z0 = z_star.detach().expand(K, -1).clone()
    with torch.no_grad():
        f_star = f_all(z0)
    z, trace = z0.clone(), []
    noise_index = torch.arange(chains).repeat(len(configs)) if shared_noise else torch.arange(K)
    for t in range(burn_in + draws):
        leaf = z.detach().requires_grad_(True)
        f = f_all(leaf)
        g, = torch.autograd.grad(f.sum(), leaf)
        if t == 0:
            grad0 = (g * masks).norm(dim=1)
        trace.append(f.detach())
        xi = torch.randn(chains if shared_noise else K, 2 * P, generator=gen, dtype=torch.float64)[noise_index]
        z = z - masks * (eps / 2 * (n_beta * g + gamma * (z - z0)) - eps ** .5 * xi)
        if not torch.isfinite(z).all():
            raise FloatingPointError('Langevin chain diverged')
    tr = torch.stack(trace)[burn_in:]                                  # [draws, K]
    lam = (n_beta * (tr.mean(0) - f_star)).view(len(configs), chains)
    rows = []
    for c, (fname, b) in enumerate(configs):
        rows.append(dict(f=fname, block=b, llc=float(lam[c].mean()), se=float(lam[c].std() / chains ** .5),
                         f_star=float(f_star[c * chains]), grad_norm=float(grad0[c * chains]),
                         chains=lam[c].tolist()))
    return pd.DataFrame(rows)


# ============================================================================ settings, behavioural states, sweeps

def settings():
    from core import load_params
    return load_params()['experiments']['grid_pd']


def game(name, E=None):
    """The game `name` of parameters.yaml -> experiments.grid_pd.games."""
    E = E or settings()
    spec = dict(E['games'][name], name=name, widths=E['widths'])
    return make_game(spec)


STATES = ['CC', 'DD', 'CD', 'DC', 'NN', 'P1 out, P2 D', 'P1 out, P2 C', 'P2 out, P1 D', 'P2 out, P1 C', 'mixed']


def behaviour_state(row, majority=0.5):
    """Behavioural state of a profile from its label shares C1, D1, N1, C2, D2, N2 (a metrics row)."""
    c1, d1, n1, c2, d2, n2 = (row[k] for k in ('C1', 'D1', 'N1', 'C2', 'D2', 'N2'))
    if c1 > majority and c2 > majority:
        return 'CC'
    if d1 > majority and d2 > majority:
        return 'DD'
    if c1 > majority and d2 > majority:
        return 'CD'
    if d1 > majority and c2 > majority:
        return 'DC'
    if n1 > majority and n2 > majority:
        return 'NN'
    if n1 > majority:
        return 'P1 out, P2 ' + ('C' if c2 > d2 else 'D')
    if n2 > majority:
        return 'P2 out, P1 ' + ('C' if c1 > d1 else 'D')
    return 'mixed'


def run_path(out, kind, name, T, split):
    return Path(out) / 'runs' / kind / f'{name}_T{T:g}_{split}'


def noise_job(job):
    """job = (out, name, T, split): one Langevin training batch (all seeds of a split), cached on disk."""
    out, name, T, split = job
    torch.set_num_threads(1)
    E = settings()
    N = E['noise']
    seeds = E['seeds'] if split == 'discovery' else E['confirmation_seeds']
    return train(game(name, E), seeds, N['steps'], E['learning_rate'], path=run_path(out, 'noise', name, T, split),
                 measure_every=N['measure_every'], checkpoint_every=N['checkpoint_every'], temperature=T,
                 noise_seed=N['noise_seed'])['config']


def run_pool(fn, jobs, processes):
    import multiprocessing as mp
    with mp.get_context('fork').Pool(processes) as pool:
        for _ in pool.imap_unordered(fn, jobs):
            pass


# ============================================================================ local structure of a player's own regret

def player_values(game, p, q, player):
    """Player `player`'s value under (p, q) from every time and state: [K, H+1, S]."""
    nxt = game.T('next_state')
    V = torch.zeros(p.shape[0], game.S, dtype=torch.float64)
    out = [V]
    for t in reversed(range(game.horizon)):
        W = game._arrival(t)[:, player] + V
        V = torch.einsum('ksa,ksb,ksab->ks', p[:, t], q[:, t], W[:, nxt].view(-1, game.S, 5, 5))
        out.append(V)
    return torch.stack(out[::-1], 1)


def window_gain(game, p, q, player, k):
    """Largest gain of a deviation that changes `player`'s decisions only during k consecutive steps
    (any start time; adaptive to the state inside the window) and follows its own policy elsewhere.
    k = horizon gives the full regret R. Returns [K] gains in units of the payoff range."""
    nxt = game.T('next_state')
    own, other = (p, q) if player == 0 else (q, p)
    V = player_values(game, p, q, player)
    J = V[:, 0, game.s0]
    best = torch.full_like(J, -float('inf'))
    for t0 in range(0, game.horizon - k + 1):
        W = V[:, t0 + k]
        for t in reversed(range(game.horizon)):
            if t >= t0 + k:
                continue
            G = (game._arrival(t)[:, player] + W)[:, nxt].view(-1, game.S, 5, 5)
            if player == 1:
                G = G.transpose(-1, -2)                      # [K, S, own action, other action]
            Q = torch.einsum('ksb,ksab->ksa', other[:, t], G)
            W = Q.max(-1).values if t >= t0 else (own[:, t] * Q).sum(-1)
        best = torch.maximum(best, W[:, game.s0] - J)
    return best


def deviation_depth(game, p, q, player, tol=1e-9):
    """Smallest window length k whose best k-step deviation gains more than tol (horizon + 1 if none)."""
    depth = torch.full((p.shape[0],), game.horizon + 1)
    for k in reversed(range(1, game.horizon + 1)):
        depth = torch.where(window_gain(game, p, q, player, k) > tol, torch.tensor(k), depth)
    return depth


def own_hessian_extremes(game, z, player, k=4):
    """Largest and smallest eigenvalues of the Hessian of J_player w.r.t. its own weights (other frozen),
    by Lanczos on exact Hessian-vector products. Returns (top [k], bottom [k], |grad|)."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    P = game.n_params
    a, b = split(game, z.detach())
    mine = (a if player == 0 else b).clone().requires_grad_(True)
    theirs = (b if player == 0 else a)

    def J_of(w):
        th = (w, theirs) if player == 0 else (theirs, w)
        return game.returns(game.policy(th[0][None], 0), game.policy(th[1][None], 1))[0, player]
    g, = torch.autograd.grad(J_of(mine), mine, create_graph=True)

    def hv(v):
        v = torch.as_tensor(v, dtype=torch.float64).reshape(-1)
        out, = torch.autograd.grad(g, mine, grad_outputs=v, retain_graph=True)
        return out.detach().numpy()
    op = LinearOperator((P, P), matvec=hv, dtype=np.float64)
    top = eigsh(op, k=k, which='LA', return_eigenvectors=False, tol=1e-6)
    bottom = eigsh(op, k=k, which='SA', return_eigenvectors=False, tol=1e-6)
    return np.sort(top)[::-1], np.sort(bottom), float(g.detach().norm())


def seed_profile(run, step, seed):
    """Parameters z [2P] of one seed of a run at a stored step."""
    j = run['config']['seeds'].index(seed)
    a, b = thetas_at(run, step, j)
    return joint(a[0], b[0])


# ============================================================================ behavioural states over training

STATE_COLORS = {'CC': '#00b894', 'DD': '#d63031', 'CD': '#e17055', 'DC': '#e17055', 'NN': '#b2bec3',
                'P1 out, P2 D': '#6c5ce7', 'P2 out, P1 D': '#a29bfe', 'P1 out, P2 C': '#0984e3',
                'P2 out, P1 C': '#74b9ff', 'mixed': '#fdcb6e'}


def label_states(metrics, majority=0.5):
    """Add a 'state' column (behaviour_state of every logged row)."""
    m = metrics.copy()
    m['state'] = [behaviour_state(r, majority) for _, r in m.iterrows()]
    return m


def episodes(metrics):
    """Maximal runs of one state per seed: seed, state, start, end (first step of the next state, or the
    last logged step), duration, censored (True if the run was still in the state at the end)."""
    rows = []
    for seed, d in metrics.groupby('seed'):
        d = d.sort_values('step')
        steps, states = d.step.to_numpy(), d.state.to_numpy()
        start = 0
        for k in range(1, len(d) + 1):
            if k == len(d) or states[k] != states[start]:
                end = steps[k] if k < len(d) else steps[-1]
                rows.append(dict(seed=seed, state=states[start], start=int(steps[start]), end=int(end),
                                 duration=int(end - steps[start]), censored=k == len(d),
                                 next=states[k] if k < len(d) else None))
                start = k
    return pd.DataFrame(rows)


def time_fractions(metrics, after=0):
    """Fraction of logged rows (per seed, then averaged over seeds) spent in each state, from `after` on."""
    d = metrics[metrics.step >= after]
    frac = d.groupby('seed').state.value_counts(normalize=True).unstack(fill_value=0)
    return frac.reindex(columns=[s for s in STATES if s in frac.columns])


def draw_raster(ax, metrics, title=''):
    """One row per seed, coloured by behavioural state over training."""
    seeds = sorted(metrics.seed.unique())
    for y, seed in enumerate(seeds):
        d = metrics[metrics.seed == seed].sort_values('step')
        steps = d.step.to_numpy()
        width = np.diff(np.r_[steps, steps[-1] + (steps[-1] - steps[-2] if len(steps) > 1 else 1)])
        ax.barh(np.full(len(d), y), width, left=steps, height=.8,
                color=[STATE_COLORS[s] for s in d.state], linewidth=0)
    ax.set(yticks=range(len(seeds)), yticklabels=[f'seed {s}' for s in seeds], xlabel='update', title=title)
    ax.grid(False)


def checkpoint_geometry(game, run, depth_tol=0.01, windows=(1, 2, 3)):
    """Cheap exact landscape diagnostics at every stored checkpoint of a batched run: behavioural state,
    regrets, best k-step deviation gains for each player and the deviation depth (smallest k with gain >
    depth_tol; horizon + 1 if none)."""
    rows = []
    seeds = run['config']['seeds']
    for k_ck, step in enumerate(run['steps']):
        a, b = thetas_at(run, step)
        with torch.no_grad():
            p, q = game.policy(a, 0), game.policy(b, 1)
            m = measure_batch(game, p, q)
            gains = {(i, k): window_gain(game, p, q, i, k).numpy() for i in (0, 1)
                     for k in (*windows, game.horizon)}
        for j, seed in enumerate(seeds):
            row = dict(step=step, seed=seed, **{key: float(v[j]) for key, v in m.items()})
            row['state'] = behaviour_state(row)
            for i in (0, 1):
                for k in (*windows, game.horizon):
                    row[f'gain{i + 1}_k{k}'] = float(gains[i, k][j])
                ks = [k for k in range(1, game.horizon + 1) if (i, k) in gains and gains[i, k][j] > depth_tol]
                row[f'depth{i + 1}'] = min(ks) if ks else (max(windows) + 1 if gains[i, game.horizon][j] > depth_tol
                                                           else game.horizon + 1)
            rows.append(row)
    return pd.DataFrame(rows)


def geometry_job(job):
    """job = (out, kind, name, T, split): checkpoint_geometry of one cached run, saved next to it."""
    out, kind, name, T, split = job
    torch.set_num_threads(1)
    path = run_path(out, kind, name, T, split)
    target = path / 'geometry.csv'
    if not target.exists():
        checkpoint_geometry(game_for(kind, name), load(path)).to_csv(target, index=False)
    return str(target)


def game_for(kind, name):
    """The game of a run folder: a parameters.yaml game, or a constructed one ('construct_<payoff>_d<d>')."""
    if kind == 'construct':
        _, payoff, d = name.split('_')
        return construct_game(int(d[1:]), payoff)
    return game(name)


# ============================================================================ constructed cooperation (stay-home pretraining)

def home_table():
    """Stage payoffs that reward each player for being on its own C cell, whatever the other does."""
    own = np.array([[1., 1., 1.], [0., 0., 0.], [0., 0., 0.]])
    return np.stack([own, own.T], axis=-1)


def with_table(g, table, name):
    """The same grid, horizon, reward timing and networks as g, with another payoff table."""
    return GridGame(name, g.n, g.horizon, table, g.goals, g.start, reward=g.reward, gamma=g.gamma,
                    walls=g.walls, observe=g.observe, widths=g.widths)


def pretrain_home(g, seeds, steps, eta):
    """Train both players (seeded initialisation) to stay on their own C cell; returns the weight batches."""
    run = train(with_table(g, home_table(), g.name + '_home'), seeds, steps, eta, measure_every=steps,
                checkpoint_every=steps)
    return [torch.as_tensor(run['theta'][i][-1]) for i in range(2)]


def construct_game(d, payoff, E=None):
    """Zone game of experiments.grid_pd.construct: D cell d steps above home; payoff 'pd' or 'opd'."""
    E = E or settings()
    C = E['construct']
    h1, h2 = C['home_p1'], C['home_p2']
    spec = dict(name=f'construct_{payoff}_d{d}', n=C['n'], horizon=C['horizon'], reward='every',
                payoffs=C['payoffs'][payoff], start_p1=h1, start_p2=h2,
                goals_p1={'C': [h1], 'D': [[h1[0] - d, h1[1]]]}, goals_p2={'C': [h2], 'D': [[h2[0] - d, h2[1]]]},
                widths=E['widths'])
    return make_game(spec)


def construct_job(job):
    """job = (out, d, payoff, T, split): stay-home pretraining, then (noisy) learning on the PD / optional PD."""
    out, d, payoff, T, split = job
    torch.set_num_threads(1)
    E = settings()
    C = E['construct']
    seeds = E['seeds'] if split == 'discovery' else E['confirmation_seeds']
    g = construct_game(d, payoff, E)
    path = run_path(out, 'construct', g.name, T, split)
    if (path / 'metrics.csv').exists():
        return str(path)
    init = pretrain_home(g, seeds, C['pretrain_steps'], E['learning_rate'])
    train(g, seeds, C['steps'], E['learning_rate'], path=path, measure_every=C['measure_every'],
          checkpoint_every=C['checkpoint_every'], init=init, init_note=f"stay-home pretraining, {C['pretrain_steps']} steps",
          temperature=T, noise_seed=E['noise']['noise_seed'])
    return str(path)


# ============================================================================ escape of one trapped learner (opponent frozen)

def escape_game(d, E=None):
    """5x5 zone PD of experiments.grid_pd.escape: home on row 4, D cell d steps straight up."""
    E = E or settings()
    X = E['escape']
    h1, h2 = X['home_p1'], X['home_p2']
    spec = dict(name=f'escape_d{d}', n=X['n'], horizon=X['horizon'], reward='every', payoffs=X['payoff'],
                start_p1=h1, start_p2=h2, goals_p1={'C': [h1], 'D': [[h1[0] - d, h1[1]]]},
                goals_p2={'C': [h2], 'D': [[h2[0] - d, h2[1]]]}, widths=E['widths'])
    return make_game(spec)


def escape_job(job):
    """job = (out, d, T): stay-home pretraining of the base seeds, then `copies` noisy copies of each in which
    player 1 learns (Langevin, temperature T) against a frozen player 2."""
    out, d, T = job
    torch.set_num_threads(1)
    E = settings()
    X = E['escape']
    g = escape_game(d, E)
    path = Path(out) / 'runs' / 'escape' / f'{g.name}_T{T:g}'
    if (path / 'metrics.csv').exists():
        return str(path)
    base = pretrain_home(g, X['seeds'], X['pretrain_steps'], E['learning_rate'])
    copies = X['copies'] if T > 0 else 1
    init = [b.repeat_interleave(copies, 0) for b in base]
    labels = [s * 100 + c for s in X['seeds'] for c in range(copies)]   # "seed" column: 100 x base + copy
    train(g, labels, X['steps'], E['learning_rate'], path=path, measure_every=X['measure_every'],
          checkpoint_every=X['steps'], init=init, init_note=f"stay-home pretraining, {X['pretrain_steps']} steps",
          freeze=1, temperature=T, noise_seed=E['noise']['noise_seed'])
    return str(path)



def conditional_eta_job(job):
    """job = (out, name, start, T, eta): `conditional_job` with learning rate eta for the noisy phase (pretraining is
    unchanged), run for steps x 0.3 / eta updates and logged every measure_every x 0.3 / eta, so that the same
    diffusion time eta x t is covered. At fixed T the stationary law of the continuum dynamics does not depend on eta;
    the step size only enters through the discretisation (how coarsely one update samples the landscape)."""
    out, name, start, T, eta = job
    torch.set_num_threads(1)
    E = settings()
    X = E['conditional']
    g = game(name, E)
    path = Path(out) / 'runs' / 'conditional' / f'{name}_{start}_T{T:g}_eta{eta:g}'
    if (path / 'metrics.csv').exists():
        return str(path)
    home = pretrain_home(g, X['seeds'], X['pretrain_steps'], E['learning_rate'])
    if start == 'defect':
        run = train(with_table(g, defect_table(), g.name + '_defect'), X['seeds'], X['pretrain_steps'],
                    E['learning_rate'], measure_every=X['pretrain_steps'], checkpoint_every=X['pretrain_steps'])
        learner = torch.as_tensor(run['theta'][0][-1])
    else:
        learner = home[0]
    copies = X['copies']
    init = [learner.repeat_interleave(copies, 0), home[1].repeat_interleave(copies, 0)]
    labels = [s * 100 + c for s in X['seeds'] for c in range(copies)]
    k = E['learning_rate'] / eta
    steps, every = int(round(X['steps'] * k)), int(round(X['measure_every'] * k))
    train(g, labels, steps, eta, path=path, measure_every=every, checkpoint_every=steps // 6, init=init,
          init_note=f"learner pretrained '{start}', opponent stay-home, {X['pretrain_steps']} steps at the default eta",
          freeze=1, temperature=T, noise_seed=E['noise']['noise_seed'], weight_decay=X['precision'] * T)
    return str(path)


def critical_decay_job(job):
    """job = (out, name): how far out in weight space defection lies. One learner, pretrained to walk to its D cell and
    stay, faces the frozen stay-home player 2 with NO noise and weight decay a, for each a in
    experiments.grid_pd.critical_decay.decays (all decays batched as separate rows is not possible, so one run each).
    Gradient ascent then climbs J - (a / 2) |theta|^2: defection survives only if some defecting weights are cheap
    enough. Writes data/critical_decay_{name}.csv (final shares, J, |theta|, and whether D was held throughout)."""
    out, name = job
    torch.set_num_threads(1)
    E = settings()
    X, CND = E['critical_decay'], E['conditional']
    target = Path(out) / 'data' / f'critical_decay_{name}.csv'
    if target.exists():
        return str(target)
    g = game(name, E)
    eta = E['learning_rate']
    home = pretrain_home(g, CND['seeds'], CND['pretrain_steps'], eta)
    pre = train(with_table(g, defect_table(), g.name + '_defect'), CND['seeds'], CND['pretrain_steps'], eta,
                measure_every=CND['pretrain_steps'], checkpoint_every=CND['pretrain_steps'])
    learner = torch.as_tensor(pre['theta'][0][-1])
    rows = []
    for a in X['decays']:
        r = train(g, CND['seeds'], X['steps'], eta, init=[learner, home[1]], freeze=1, weight_decay=a,
                  measure_every=X['measure_every'], checkpoint_every=X['steps'])
        m = r['metrics'].sort_values('step')
        fin = m.iloc[-1]
        rows.append(dict(game=name, decay=a, D_held=bool((m.D1 > .5).all()), D_final=fin.D1, C_final=fin.C1,
                         N_final=fin.N1, J1_final=fin.J1, norm_start=float(np.linalg.norm(learner)),
                         norm_final=float(np.linalg.norm(r['theta'][0][-1])), entropy_final=fin.entropy1))
    pd.DataFrame(rows).to_csv(target, index=False)
    return str(target)

# ============================================================================ removing the outward drift of noisy weights

def norm_path(out, name, mode, split, E=None):
    """Run folder of a norm-control mode ('free' runs live with the noise sweep)."""
    E = E or settings()
    X = E['norm_control']
    T = X['modes'][mode].get('temperature', X['temperature'])
    if mode == 'free' and name in E['noise']['games']:
        return run_path(out, 'noise', name, T, split)
    return Path(out) / 'runs' / 'norm' / f'{name}_T{T:g}_{mode}_{split}'


def norm_job(job):
    """job = (out, name, mode, split): noisy learning from scratch with the norm control `mode` of
    experiments.grid_pd.norm_control ('fixed' or 'decay')."""
    out, name, mode, split = job
    torch.set_num_threads(1)
    E = settings()
    X = E['norm_control']
    kwargs = dict(X['modes'][mode])
    T = kwargs.pop('temperature', X['temperature'])
    seeds = E['seeds'] if split == 'discovery' else E['confirmation_seeds']
    g = game(name, E)
    path = norm_path(out, name, mode, split, E)
    if (path / 'metrics.csv').exists():
        return str(path)
    noise_seed = E['noise']['noise_seed'] + (0 if split == 'discovery' else 1000)   # fresh noise for confirmation
    train(g, seeds, X['steps'], E['learning_rate'], path=path, measure_every=X['measure_every'],
          checkpoint_every=X['checkpoint_every'], temperature=T, noise_seed=noise_seed, **kwargs)
    return str(path)


# ============================================================================ behaviour as a Markov chain: implied timescales

def transition_counts(metrics, lag, states=None, after=0):
    """Counts C[i, j] of state i at row k and state j at row k + lag, pooled over seeds (rows are the logged
    measurements, so lag is in units of measure_every updates)."""
    states = states or STATES
    idx = {s: i for i, s in enumerate(states)}
    C = np.zeros((len(states), len(states)))
    for _, d in metrics[metrics.step >= after].groupby('seed'):
        x = np.array([idx[s] for s in d.sort_values('step').state])
        np.add.at(C, (x[:-lag], x[lag:]), 1)
    return C


def implied_timescales(metrics, lags, states=None, after=0, k=3):
    """Markov-state-model estimate of the slow relaxation times of behaviour (in updates).

    For noisy learning of one player against a frozen opponent the dynamics is reversible and these are
    1 / (low-lying eigenvalues of the generator), i.e. of the Witten Laplacian of the player's regret. Here the
    transition matrix is estimated at each lag on the states visited in both directions; a timescale that does
    not change with the lag means the coarse behaviour labels are Markovian at that lag."""
    states = states or STATES
    dt = float(np.median(np.diff(np.sort(metrics.step.unique()))))
    rows = []
    for lag in lags:
        C = transition_counts(metrics, lag, states, after)
        keep = (C.sum(0) > 0) & (C.sum(1) > 0)
        P = C[np.ix_(keep, keep)]
        P = P / P.sum(1, keepdims=True)
        ev = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
        for j in range(1, min(k + 1, len(ev))):
            t = -lag * dt / np.log(ev[j]) if 0 < ev[j] < 1 else np.inf
            rows.append(dict(lag=lag * dt, index=j, eigenvalue=ev[j], timescale=t, n_states=int(keep.sum())))
    return pd.DataFrame(rows)


def hazard_by_age(eps, bins):
    """Exit rate (per update) of state episodes as a function of the time already spent in the state.
    Constant in age: memoryless (one metastable well, exponential residence). Falling with age: ageing."""
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        at_risk = eps[eps.duration >= lo]
        exits = at_risk[(at_risk.duration < hi) & ~at_risk.censored]
        exposure = np.minimum(at_risk.duration, hi).sum() - lo * len(at_risk)
        rows.append(dict(age_from=lo, age_to=hi, at_risk=len(at_risk), exits=len(exits),
                         hazard=len(exits) / exposure if exposure > 0 else np.nan))
    return pd.DataFrame(rows)


def defect_table():
    """Stage payoffs that reward each player for being on its own D cell, whatever the other does."""
    own = np.array([[0., 0., 0.], [1., 1., 1.], [0., 0., 0.]])
    return np.stack([own, own.T], axis=-1)


def conditional_job(job):
    """job = (out, name, start, T): one learner (player 1) against a frozen stay-home player 2, with Langevin noise
    and a Gaussian prior N(0, I / c) (weight decay c T), so that its stationary law is exp(J_1 / T) N(0, I / c).
    The learner starts stay-home ('home') or go-to-D ('defect') pretrained."""
    out, name, start, T = job
    torch.set_num_threads(1)
    E = settings()
    X = E['conditional']
    g = game(name, E)
    path = Path(out) / 'runs' / 'conditional' / f'{name}_{start}_T{T:g}'
    if (path / 'metrics.csv').exists():
        return str(path)
    home = pretrain_home(g, X['seeds'], X['pretrain_steps'], E['learning_rate'])
    if start == 'defect':
        run = train(with_table(g, defect_table(), g.name + '_defect'), X['seeds'], X['pretrain_steps'],
                    E['learning_rate'], measure_every=X['pretrain_steps'], checkpoint_every=X['pretrain_steps'])
        learner = torch.as_tensor(run['theta'][0][-1])
    else:
        learner = home[0]
    copies = X['copies']
    init = [learner.repeat_interleave(copies, 0), home[1].repeat_interleave(copies, 0)]
    labels = [s * 100 + c for s in X['seeds'] for c in range(copies)]   # "seed" column: 100 x base + copy
    train(g, labels, X['steps'], E['learning_rate'], path=path, measure_every=X['measure_every'],
          checkpoint_every=X['steps'] // 6, init=init,
          init_note=f"learner pretrained '{start}', opponent stay-home, {X['pretrain_steps']} steps",
          freeze=1, temperature=T, noise_seed=E['noise']['noise_seed'], weight_decay=X['precision'] * T)
    return str(path)


def markov_irreversibility(metrics, lag=1, states=None, after=0, pseudo=0.0):
    """Stationary distribution, net probability currents and entropy production of the behaviour chain at `lag`.

    For a reversible chain (one learner against a frozen opponent; or any potential game) the currents
    J_ij = pi_i P_ij - pi_j P_ji vanish and the transition matrix has a real spectrum. Rotation in the learning
    field (the non-gradient, 'harmonic' part of the game) breaks detailed balance: net currents around loops of
    behaviours (Red Queen cycles) and complex eigenvalue pairs. Entropy production per step:
    sigma = 1/2 sum_ij (pi_i P_ij - pi_j P_ji) log(pi_i P_ij / pi_j P_ji)."""
    states = states or STATES
    C = transition_counts(metrics, lag, states, after) + pseudo
    keep = (C.sum(0) > 0) & (C.sum(1) > 0)
    names = [s for s, k in zip(states, keep) if k]
    C = C[np.ix_(keep, keep)]
    P = C / C.sum(1, keepdims=True)
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi = pi / pi.sum()
    F = pi[:, None] * P
    Jnet = F - F.T
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = np.where((F > 0) & (F.T > 0), Jnet * np.log(F / F.T), 0.)
    ev = np.linalg.eigvals(P)
    ev = ev[np.argsort(-np.abs(ev))]
    return dict(states=names, pi=pi, P=P, current=pd.DataFrame(Jnet, index=names, columns=names),
                entropy_production=0.5 * terms.sum(), eigenvalues=ev,
                one_way=int(((F > 0) & (F.T == 0)).sum()))


# ============================================================================ the sphere at infinity: behaviour cones

def behaviour_cones(game, n_samples, scale=30.0, batch=250, seed=0, opponent=None):
    """Fractions of random weight directions whose (nearly greedy) policies show each behaviour.

    Isotropic noise without a prior drives |theta| -> infinity, where a ReLU network's softmax policy becomes
    greedy and depends only on the direction of theta: the sphere at infinity is partitioned into cones on each
    of which the behaviour, and so the regret, is constant (regret plateaus). The solid angle of a cone is the
    entropy a behaviour carries in that limit; on a sphere of fixed large radius the stationary Langevin law
    puts mass ~ solid angle x exp(J / T) on it. theta = scale x (standard normal) / sqrt(P) for each player,
    so |theta| ~ scale; `opponent` [P] fixes player 2 (else both are random)."""
    gen = torch.Generator().manual_seed(seed)
    rows = []
    with torch.no_grad():
        for start in range(0, n_samples, batch):
            k = min(batch, n_samples - start)
            th = [scale * torch.randn(k, game.n_params, generator=gen, dtype=torch.float64) / game.n_params ** .5
                  for _ in range(2)]
            if opponent is not None:
                th[1] = torch.as_tensor(opponent).reshape(1, -1).expand(k, -1)
            p, q = game.policy(th[0], 0), game.policy(th[1], 1)
            m = measure_batch(game, p, q)
            rows.append(pd.DataFrame({key: v for key, v in m.items()}))
    df = pd.concat(rows, ignore_index=True)
    df['seed'] = np.arange(len(df))
    return label_states(df)


def prior_path(out, name, T, split, E=None):
    """Run folder of the prior scan (T = norm_control's temperature reuses its `decay` run)."""
    E = E or settings()
    X, N = E['prior_scan'], E['norm_control']
    if np.isclose(T, N['temperature']) and np.isclose(N['modes']['decay']['weight_decay'], X['precision'] * T):
        return norm_path(out, name, 'decay', split, E)
    return Path(out) / 'runs' / 'prior' / f'{name}_T{T:g}_{split}'


def prior_job(job):
    """job = (out, name, T, split): noisy learning from scratch with a fixed Gaussian prior (weight decay c T)."""
    out, name, T, split = job
    torch.set_num_threads(1)
    E = settings()
    X = E['prior_scan']
    seeds = E['seeds'] if split == 'discovery' else E['confirmation_seeds']
    path = prior_path(out, name, T, split, E)
    if (path / 'metrics.csv').exists():
        return str(path)
    train(game(name, E), seeds, X['steps'], E['learning_rate'], path=path, measure_every=X['measure_every'],
          checkpoint_every=X['checkpoint_every'], temperature=T, noise_seed=E['noise']['noise_seed'],
          weight_decay=X['precision'] * T)
    return str(path)


# ============================================================================ one learner on a sphere: the Witten ground state

def stay_home_opponent(g, seed=0, E=None):
    """Player 2's stay-home network (pretrained as in `conditional`), as a [P] tensor."""
    E = E or settings()
    return pretrain_home(g, [seed], E['conditional']['pretrain_steps'], E['learning_rate'])[1][0]


def sphere_job(job):
    """job = (out, name, T): player 1 does Langevin on the sphere |theta_1| = r against a frozen stay-home
    player 2, from uniformly random directions. Its stationary law has density ~ exp(J_1 / T) on the sphere,
    the ground state of the Witten Laplacian of J_1 on that sphere."""
    out, name, T = job
    torch.set_num_threads(1)
    E = settings()
    X = E['sphere']
    g = game(name, E)
    path = Path(out) / 'runs' / 'sphere' / f'{name}_T{T:g}'
    if (path / 'metrics.csv').exists():
        return str(path)
    opp = stay_home_opponent(g, 0, E)
    gen = torch.Generator().manual_seed(X['init_seed'])
    K = X['chains']
    th1 = torch.randn(K, g.n_params, generator=gen, dtype=torch.float64)
    th1 = X['radius'] * th1 / th1.norm(dim=1, keepdim=True)
    train(g, list(range(K)), X['steps'], E['learning_rate'], path=path, measure_every=X['measure_every'],
          checkpoint_every=X['steps'], init=[th1, opp.reshape(1, -1).repeat(K, 1)],
          init_note=f"player 1 uniform on the sphere of radius {X['radius']}, player 2 stay-home",
          freeze=1, temperature=T, noise_seed=E['noise']['noise_seed'], norm='sphere')
    return str(path)


def sphere_cones_job(job):
    """job = (out, name): uniform samples of player 1's direction at radius r against the frozen stay-home
    player 2, with exact J_1 and behaviour; reweighting them by exp(J_1 / T) predicts the sphere runs."""
    out, name = job
    torch.set_num_threads(1)
    E = settings()
    X = E['sphere']
    g = game(name, E)
    target = Path(out) / 'data' / f'sphere_cones_{name}.csv'
    if target.exists():
        return str(target)
    df = behaviour_cones(g, X['cone_samples'], scale=X['radius'], batch=200, seed=X['cone_seed'],
                         opponent=stay_home_opponent(g, 0, E))
    df.to_csv(target, index=False)
    return str(target)


def cones_job(job):
    """job = (out, name, scale): behaviour_cones of two random players at |theta| ~ scale, saved to data/."""
    out, name, scale = job
    torch.set_num_threads(1)
    E = settings()
    X = E['cones']
    target = Path(out) / 'data' / f'cones_{name}_r{scale:g}.csv'
    if not target.exists():
        behaviour_cones(game(name, E), X['samples'], scale=scale, batch=200, seed=X['seed']).to_csv(target, index=False)
    return str(target)


def canonical_policy(game, player, behaviour):
    """Deterministic policy [1, H, S, 5] of one player: 'C' stays wherever it is; 'D' walks straight from home to
    its D cell (same column) and stays there, staying put anywhere else."""
    H, S = game.horizon, game.S
    pi = torch.zeros(1, H, S, 5, dtype=torch.float64)
    pi[..., 4] = 1.
    if behaviour == 'D':
        (dr, dc), = game.goals[player]['D']
        own = game.cells[game.cell_of[player]]                        # [S, 2]
        hr, hc = game.start[player]
        between = (own[:, 1] == hc) & (own[:, 0] > dr) & (own[:, 0] <= hr) if dr < hr else np.zeros(S, bool)
        idx = torch.as_tensor(np.where(between)[0])
        pi[0, :, idx, :] = 0.
        pi[0, :, idx, 0] = 1.                                          # up
    return pi


def canonical_payoffs(game):
    """Exact J, B and R of player 1 for the canonical C / D policies of both players."""
    rows = []
    with torch.no_grad():
        for a in 'CD':
            for b in 'CD':
                p, q = canonical_policy(game, 0, a), canonical_policy(game, 1, b)
                J, B = game.returns(p, q)[0], game.best_values(p, q)[0]
                rows.append(dict(profile=a + b, J1=float(J[0]), J2=float(J[1]), R1=float(B[0] - J[0]),
                                 R2=float(B[1] - J[1])))
    return pd.DataFrame(rows)


def llc_dd_job(job):
    """job = (out, name): DD equilibria (defect pretraining, then the PD itself at T = 0), then the local
    learning coefficient of each player's own regret over its own weights, and the own-Hessian extremes."""
    out, name = job
    torch.set_num_threads(1)
    E = settings()
    X = E['llc_dd']
    target = Path(out) / 'data' / f'llc_dd_{name}.csv'
    if target.exists():
        return str(target)
    g = game(name, E)
    eta = E['learning_rate']
    pre = train(with_table(g, defect_table(), g.name + '_defect'), X['seeds'], X['pretrain_steps'], eta,
                measure_every=X['pretrain_steps'], checkpoint_every=X['pretrain_steps'])
    init = [torch.as_tensor(pre['theta'][i][-1]) for i in range(2)]
    run = train(g, X['seeds'], X['settle_steps'], eta, init=init, init_note='defect pretraining',
                measure_every=X['settle_steps'], checkpoint_every=X['settle_steps'])
    fin = run['metrics'][run['metrics'].step == X['settle_steps']].set_index('seed')
    rows = []
    for j, seed in enumerate(X['seeds']):
        z = joint(torch.as_tensor(run['theta'][0][-1][j]), torch.as_tensor(run['theta'][1][-1][j]))
        est = pd.concat([langevin_llc(g, z, [f'R{i}'], [f'p{i}'], chains=X['chains'], n_beta=X['n_beta'],
                                      gamma=X['gamma'], eps=X['step_size'], burn_in=X['burn_in'], draws=X['draws'],
                                      seed=seed) for i in (1, 2)], ignore_index=True)   # own regret, own weights
        for _, e in est.iterrows():
            i = int(e.f[1]) - 1
            top, bottom, gn = own_hessian_extremes(g, z, i, k=2)
            rows.append(dict(layout=name, seed=seed, player=i + 1, llc=e.llc, se=e.se, regret=e.f_star,
                             grad_norm=e.grad_norm, D_share=fin.loc[seed, f'D{i + 1}'],
                             entropy=fin.loc[seed, f'entropy{i + 1}'], top_eig=float(np.max(top)),
                             bottom_eig=float(np.min(bottom)),
                             norm=float(np.linalg.norm(run['theta'][i][-1][j]))))
    pd.DataFrame(rows).to_csv(target, index=False)
    return str(target)


def one_step_survival(game, thetas, opponent, T, eta, n_kicks=4, seed=0, radius=None):
    """Probability that one noise step of the learning dynamics (no drift), sqrt(2 eta T) xi, projected back to
    the sphere |theta| = radius, leaves player 1's behaviour (C / D / N / mixed) unchanged, for each row of
    `thetas` [K, P] against a fixed opponent [P]. A geometric estimate of how thick a behaviour region is at
    the scale of one learning step: 1 - survival predicts the exit rate per update when the drift is weak."""
    gen = torch.Generator().manual_seed(seed)
    th = torch.as_tensor(thetas, dtype=torch.float64)
    K = th.shape[0]
    opp = torch.as_tensor(opponent, dtype=torch.float64).reshape(1, -1)
    with torch.no_grad():
        def label(x):
            m = measure_batch(game, game.policy(x, 0), game.policy(opp.expand(x.shape[0], -1), 1))
            return np.select([m['C1'] > .5, m['D1'] > .5, m['N1'] > .5], ['C', 'D', 'N'], 'mixed')
        base = label(th)
        same = np.zeros(K)
        for _ in range(n_kicks):
            x = th + (2 * eta * T) ** .5 * torch.randn(th.shape, generator=gen, dtype=torch.float64)
            if radius is not None:
                x = radius * x / x.norm(dim=1, keepdim=True)
            same += label(x) == base
    return base, same / n_kicks


def sphere_samples(game, E=None):
    """The uniform samples of player 1's direction used by sphere_cones_job (same seed and batching)."""
    E = E or settings()
    S = E['sphere']
    gen = torch.Generator().manual_seed(S['cone_seed'])
    out = []
    for start in range(0, S['cone_samples'], 200):
        k = min(200, S['cone_samples'] - start)
        x = [S['radius'] * torch.randn(k, game.n_params, generator=gen, dtype=torch.float64) / game.n_params ** .5
             for _ in range(2)]
        out.append(x[0])
    return torch.cat(out)


def survival_job(job):
    """job = (out, name): one-step survival of the C and D regions of the sphere samples, at each sphere
    temperature (pure geometry: one noise step, no drift)."""
    out, name = job
    torch.set_num_threads(1)
    E = settings()
    S = E['sphere']
    target = Path(out) / 'data' / f'sphere_survival_{name}.csv'
    if target.exists():
        return str(target)
    g = game(name, E)
    opp = stay_home_opponent(g, 0, E)
    th = sphere_samples(g, E)
    df = pd.read_csv(Path(out) / 'data' / f'sphere_cones_{name}.csv')
    lab = np.select([df.C1 > .5, df.D1 > .5, df.N1 > .5], ['C', 'D', 'N'], 'mixed')
    rows = []
    for b in ['C', 'D']:
        idx = np.where(lab == b)[0][:S['survival_samples']]
        for T in S['temperatures']:
            base, surv = one_step_survival(g, th[idx], opp, T, E['learning_rate'], n_kicks=S['survival_kicks'],
                                           radius=S['radius'])
            rows.append(dict(layout=name, behaviour=b, T=T, n=len(idx), relabel_agrees=float(np.mean(base == b)),
                             exit_probability=float(1 - surv.mean()),
                             se=float(surv.std() / len(idx) ** .5)))
    pd.DataFrame(rows).to_csv(target, index=False)
    return str(target)

# ============================================================================ step size against sharpness (edge of stability)

def regularised_sharpness(game, w, opponent, a, tol=1e-5, player=0):
    """Top eigenvalue of the Hessian of V = -J_1 + (a / 2) |w|^2 over the learner's weights w [P] (opponent [P] frozen):
    a - lambda_min(Hessian of J_1), by Lanczos on exact Hessian-vector products. Gradient descent with step eta can
    only settle at a minimum of V whose top eigenvalue is below 2 / eta."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    P = game.n_params
    mine = w.detach().clone().requires_grad_(True)
    if player == 0:
        J = game.returns(game.policy(mine[None], 0), game.policy(opponent[None], 1))[0, 0]
    else:                                        # w is player 2's weights, opponent is player 1's
        J = game.returns(game.policy(opponent[None], 0), game.policy(mine[None], 1))[0, 1]
    g, = torch.autograd.grad(J, mine, create_graph=True)

    def hv(v):
        v = torch.as_tensor(v, dtype=torch.float64).reshape(-1)
        out, = torch.autograd.grad(g, mine, grad_outputs=v, retain_graph=True)
        return a * v.numpy() - out.detach().numpy()
    op = LinearOperator((P, P), matvec=hv, dtype=np.float64)
    return float(eigsh(op, k=1, which='LA', return_eigenvectors=False, tol=tol)[0])


def stability_job(job):
    """job = (out, name, eta): does gradient descent lose defection because the defecting minimum of the regularised
    regret disappears (Morse), or because it is too sharp for the step size (edge of stability)?
    One learner, pretrained to walk to its D cell and stay, faces the frozen stay-home player 2 with no noise and
    weight decay a (all decays of experiments.grid_pd.stability, batched as rows). It descends V = -J_1 + (a/2)|w|^2
    with step eta for steps x 0.3 / eta updates (the same flow time eta x t at every eta), measuring every
    measure_every x 0.3 / eta. Each measurement records the shares, J_1, V, |w| and the sharpness lambda_max(Hessian V);
    every update records whether V rose (a step that overshoots). Gradient flow (eta -> 0) decreases V monotonically,
    so it can only lose D if D has no minimum; a larger step also loses minima sharper than 2 / eta.
    Writes runs/stability/{name}_eta{eta}/metrics.csv and final.npz (final weights per decay)."""
    out, name, eta = job[:3]
    seed = job[3] if len(job) > 3 else 0               # initialisation seed of the pretrained pair
    decay_list = job[4] if len(job) > 4 else None       # default: experiments.grid_pd.stability.decays
    folder = job[5] if len(job) > 5 else 'stability'
    torch.set_num_threads(1)
    E = settings()
    X, CND = E['stability'], E['conditional']
    tag = f'{name}_eta{eta:g}' + (f'_s{seed}' if seed else '') + ('' if decay_list is None else
                                                                   '_a' + '_'.join(f'{a:g}' for a in decay_list))
    path = Path(out) / 'runs' / folder / tag
    if (path / 'metrics.csv').exists():
        return str(path)
    g = game(name, E)
    home = pretrain_home(g, [seed], CND['pretrain_steps'], E['learning_rate'])
    pre = train(with_table(g, defect_table(), g.name + '_defect'), [seed], CND['pretrain_steps'],
                E['learning_rate'], measure_every=CND['pretrain_steps'], checkpoint_every=CND['pretrain_steps'])
    decay_list = X['decays'] if decay_list is None else decay_list
    decays = torch.tensor(decay_list, dtype=torch.float64)[:, None]
    K = len(decay_list)
    w = torch.as_tensor(pre['theta'][0][-1])[:1].repeat(K, 1)
    opp = home[1][:1]
    q = g.policy(opp, 1).detach().expand(K, -1, -1, -1)
    k_scale = E['learning_rate'] / eta
    steps, every = int(round(X['steps'] * k_scale)), int(round(X['measure_every'] * k_scale))
    rows, V_prev = [], None
    rises = torch.zeros(K, dtype=torch.long)
    for k in range(steps + 1):
        leaf = w.detach().requires_grad_(True)
        p = g.policy(leaf, 0)
        J = g.returns(p, q)[:, 0]
        grad, = torch.autograd.grad(J.sum(), leaf)
        V = (-J.detach() + 0.5 * decays[:, 0] * (w ** 2).sum(1))
        if V_prev is not None:
            rises += (V > V_prev + 1e-12).long()
        V_prev = V
        if k % every == 0 or k == steps:
            m = measure_batch(g, p.detach(), q)
            for j in range(K):
                rows.append(dict(step=k, seed=seed, decay=float(decays[j]), eta=eta, J1=float(m['J1'][j]), V=float(V[j]),
                                 C1=float(m['C1'][j]), D1=float(m['D1'][j]), N1=float(m['N1'][j]),
                                 entropy1=float(m['entropy1'][j]), norm=float(w[j].norm()),
                                 grad=float((grad[j] - decays[j, 0] * w[j]).norm()),
                                 sharpness=regularised_sharpness(g, w[j], opp[0], float(decays[j])),
                                 V_rises=int(rises[j])))
            rises.zero_()
        if k == steps:
            break
        w = w + eta * (grad - decays * w)
    path.mkdir(parents=True, exist_ok=True)
    with durable(path / 'final.npz') as f:
        np.savez_compressed(f, decays=decays[:, 0].numpy(), theta=w.numpy(), opponent=opp.numpy())
    with durable(path / 'metrics.csv') as f:
        f.write(pd.DataFrame(rows).to_csv(index=False).encode())
    return str(path)


def prior_eta_path(out, name, T, eta, split):
    return Path(out) / 'runs' / 'prior' / f'{name}_T{T:g}_eta{eta:g}_{split}'


def prior_eta_job(job):
    """job = (out, name, T, eta, split): `prior_job` (both players learn, noise T, weight decay c T) with learning rate
    eta, for steps x 0.3 / eta updates, measured and checkpointed at the same diffusion times. At fixed T and c the
    continuum stationary law (the Witten ground state) is the same at every eta; only the discretisation changes."""
    out, name, T, eta, split = job
    torch.set_num_threads(1)
    E = settings()
    X = E['prior_scan']
    seeds = E['seeds'] if split == 'discovery' else E['confirmation_seeds']
    path = prior_eta_path(out, name, T, eta, split)
    if (path / 'metrics.csv').exists():
        return str(path)
    k = E['learning_rate'] / eta
    train(game(name, E), seeds, int(round(X['steps'] * k)), eta, path=path, measure_every=int(round(X['measure_every'] * k)),
          checkpoint_every=int(round(X['checkpoint_every'] * k)), temperature=T, noise_seed=E['noise']['noise_seed'],
          weight_decay=X['precision'] * T)
    return str(path)


def norm_eta_job(job):
    """job = (out, name, mode, eta, split): `norm_job` with learning rate eta, for steps x 0.3 / eta updates, measured and
    checkpointed at the same diffusion times (eta x t). Tests whether a behaviour that sits at the edge of stability
    (sharpness near 2 / 0.3) becomes stable when 2 / eta is larger."""
    out, name, mode, eta, split = job
    torch.set_num_threads(1)
    E = settings()
    X = E['norm_control']
    kwargs = dict(X['modes'][mode])
    T = kwargs.pop('temperature', X['temperature'])
    seeds = E['seeds'] if split == 'discovery' else E['confirmation_seeds']
    path = Path(out) / 'runs' / 'norm' / f'{name}_T{T:g}_{mode}_eta{eta:g}_{split}'
    if (path / 'metrics.csv').exists():
        return str(path)
    noise_seed = E['noise']['noise_seed'] + (0 if split == 'discovery' else 1000)
    k = E['learning_rate'] / eta
    train(game(name, E), seeds, int(round(X['steps'] * k)), eta, path=path, measure_every=int(round(X['measure_every'] * k)),
          checkpoint_every=int(round(X['checkpoint_every'] * k)), temperature=T, noise_seed=noise_seed, **kwargs)
    return str(path)


def conditional_prior_job(job):
    """job = (out, name, start, T, eta, c): `conditional_eta_job` with prior precision c (weight decay c T) instead of
    experiments.grid_pd.conditional.precision. One learner against the frozen stay-home player 2, 8 noise streams."""
    out, name, start, T, eta, c, *rest = job
    scale = rest[0] if rest else 1          # optional 7th element: run steps x scale updates
    torch.set_num_threads(1)
    E = settings()
    X = E['conditional']
    g = game(name, E)
    path = Path(out) / 'runs' / 'conditional' / (f'{name}_{start}_T{T:g}_eta{eta:g}_c{c:g}' + (f'_x{scale:g}' if scale != 1 else ''))
    if (path / 'metrics.csv').exists():
        return str(path)
    home = pretrain_home(g, X['seeds'], X['pretrain_steps'], E['learning_rate'])
    if start == 'defect':
        run = train(with_table(g, defect_table(), g.name + '_defect'), X['seeds'], X['pretrain_steps'],
                    E['learning_rate'], measure_every=X['pretrain_steps'], checkpoint_every=X['pretrain_steps'])
        learner = torch.as_tensor(run['theta'][0][-1])
    else:
        learner = home[0]
    copies = X['copies']
    init = [learner.repeat_interleave(copies, 0), home[1].repeat_interleave(copies, 0)]
    labels = [s * 100 + k for s in X['seeds'] for k in range(copies)]
    k = E['learning_rate'] / eta
    steps, every = int(round(X['steps'] * k * scale)), int(round(X['measure_every'] * k))
    train(g, labels, steps, eta, path=path, measure_every=every, checkpoint_every=steps // 6, init=init,
          init_note=f"learner pretrained '{start}', opponent stay-home, prior precision {c:g}",
          freeze=1, temperature=T, noise_seed=E['noise']['noise_seed'], weight_decay=c * T)
    return str(path)


def asym_eta_path(out, name, etas, a, T=0.0, start='DD'):
    tag = f'{name}_eta{etas[0]:g}_{etas[1]:g}_a{a:g}' + (f'_T{T:g}' if T else '') + ('' if start == 'DD' else f'_{start}')
    return Path(out) / 'runs' / 'asym' / tag


def asym_eta_job(job):
    """job = (out, name, (eta1, eta2), a[, T]): two learners, both pretrained to go to their D cell and stay (the DD
    start), descend their own regularised regrets V_i = -J_i + (a / 2)|theta_i|^2 with their own step sizes, without
    noise (or with Langevin noise at temperature T). If each player's defecting basin has sharpness S ~ kappa a, the
    edge of stability says a player can keep defecting only if eta_i S < 2: with eta1 S < 2 < eta2 S, player 1
    should keep defecting while player 2 is thrown out of D, an exploiter and a sucker made by the step sizes alone."""
    out, name, etas, a, *rest = job
    T = rest[0] if rest else 0.0
    start = rest[1] if len(rest) > 1 else 'DD'  # 'DD': both pretrained defectors; 'DC': player 2 pretrained stay-home
    torch.set_num_threads(1)
    E = settings()
    X = E['asym_eta']
    g = game(name, E)
    path = asym_eta_path(out, name, etas, a, T, start)
    if (path / 'metrics.csv').exists():
        return str(path)
    seeds = X['seeds']
    pre = train(with_table(g, defect_table(), g.name + '_defect'), seeds, X['pretrain_steps'], E['learning_rate'],
                measure_every=X['pretrain_steps'], checkpoint_every=X['pretrain_steps'])
    init = [torch.as_tensor(pre['theta'][i][-1]) for i in range(2)]
    if start == 'DC':
        init[1] = pretrain_home(g, seeds, X['pretrain_steps'], E['learning_rate'])[1]
    k = E['learning_rate'] / min(etas)
    steps, every = int(round(X['steps'] * k)), int(round(X['measure_every'] * k))
    train(g, seeds, steps, list(etas), path=path, measure_every=every, checkpoint_every=steps // 6, init=init,
          init_note='both pretrained to defect' if start == 'DD' else 'player 1 pretrained to defect, player 2 to stay home',
          temperature=T, noise_seed=E['noise']['noise_seed'], weight_decay=a)
    return str(path)


def joint_update_spectrum(game, th1, th2, a, etas, k=4, tol=1e-6):
    """Largest-modulus eigenvalues of the linearised joint update of two learners, M = I - D J_F, where
    F(theta) = (-grad_1 J_1 + a theta_1, -grad_2 J_2 + a theta_2) is the simultaneous regret-descent field,
    J_F its Jacobian (own Hessians on the diagonal blocks, cross-player derivatives off it) and D = diag(eta_1 I,
    eta_2 I). Simultaneous gradient descent can settle near the profile only if every |eigenvalue| < 1. For one
    learner (cross blocks zero) this is |1 - eta_i lambda| < 1, i.e. eta_i lambda_max < 2; the cross blocks, and their
    antisymmetric (rotational) part, move the eigenvalues off that. Computed with ARPACK on vector-Jacobian products
    (the eigenvalues of M and of its transpose coincide). Returns a complex array sorted by decreasing modulus."""
    from scipy.sparse.linalg import LinearOperator, eigs
    P = game.n_params
    x1, x2 = (t.detach().clone().reshape(-1).requires_grad_(True) for t in (th1, th2))
    J = game.returns(game.policy(x1[None], 0), game.policy(x2[None], 1))[0]
    g1, = torch.autograd.grad(J[0], x1, create_graph=True)
    g2, = torch.autograd.grad(J[1], x2, create_graph=True)
    d = np.concatenate([np.full(P, etas[0]), np.full(P, etas[1])])

    def mt(u):                                   # M^T u = u - J_F^T (D u)
        w = torch.as_tensor(d * np.asarray(u).reshape(-1), dtype=torch.float64)
        s = -(g1 @ w[:P] + g2 @ w[P:])
        v1, v2 = torch.autograd.grad(s, (x1, x2), retain_graph=True)
        jt = torch.cat([v1, v2]).detach().numpy() + a * w.numpy()
        return np.asarray(u).reshape(-1) - jt
    op = LinearOperator((2 * P, 2 * P), matvec=mt, dtype=np.float64)
    ev = eigs(op, k=k, which='LM', return_eigenvectors=False, tol=tol)
    return ev[np.argsort(-np.abs(ev))]


def dd_sharpness_job(job):
    """job = (out, name, a, eta): the mutual-defection (DD) minimum at weight decay a. Both players start as pretrained
    defectors (seed 0) and descend their own regularised regrets with the small step eta, without noise, for
    experiments.grid_pd.dd_sharpness.steps updates; then each player's own sharpness lambda_max(-Hess_i J_i + a I) is
    measured at the end. Compared with the sharpness of exploitation (one defector against a stay-home partner,
    `stability_job`), it says for which steps mutual defection, but not exploitation, can be held."""
    out, name, a, eta = job
    torch.set_num_threads(1)
    E = settings()
    X = E['dd_sharpness']
    g = game(name, E)
    path = Path(out) / 'runs' / 'dd_sharpness' / f'{name}_a{a:g}_eta{eta:g}'
    if (path / 'result.json').exists():
        return json.loads((path / 'result.json').read_text())
    pre = train(with_table(g, defect_table(), g.name + '_defect'), [0], E['asym_eta']['pretrain_steps'], E['learning_rate'],
                measure_every=E['asym_eta']['pretrain_steps'], checkpoint_every=E['asym_eta']['pretrain_steps'])
    init = [torch.as_tensor(pre['theta'][i][-1]) for i in range(2)]
    run = train(g, [0], X['steps'], eta, measure_every=X['steps'] // 20, checkpoint_every=X['steps'], init=init,
                init_note='both pretrained to defect', weight_decay=a)
    th1, th2 = (torch.as_tensor(run['theta'][i][-1][0]) for i in range(2))
    m = run['metrics'].iloc[-1]
    res = dict(game=name, a=a, eta=eta, D1=float(m.D1), D2=float(m.D2), C1=float(m.C1), C2=float(m.C2),
               norm1=float(th1.norm()), norm2=float(th2.norm()),
               S1=regularised_sharpness(g, th1, th2, a), S2=regularised_sharpness(g, th2, th1, a, player=1),
               D1_path=run['metrics'].D1.round(4).tolist())
    path.mkdir(parents=True, exist_ok=True)
    with durable(path / 'result.json') as f:
        f.write(json.dumps(res, indent=2).encode())
    return res


def exit_autopsy_job(job):
    """job = (out, eta, steps, every): start from the 8 final states of the weak-prior conditional run
    (zone_pd_d1, stay-home start, T = 1e-3, c = 5, eta = 0.1) and continue the same Langevin chain with step eta for
    `steps` updates, measuring the shares every update and the learner's sharpness every `every` updates. Shows what
    the sharpness does just before the learner leaves D. Cached as runs/autopsy/autopsy_eta{eta}.csv."""
    out, eta, steps, every = job
    torch.set_num_threads(1)
    path = Path(out) / 'runs' / 'autopsy' / f'autopsy_eta{eta:g}.csv'
    if path.exists():
        return pd.read_csv(path)
    T, a = 1e-3, 0.005
    E = settings()
    src = load(Path(out) / 'runs' / 'conditional' / 'zone_pd_d1_home_T0.001_eta0.1_c5')
    g = game('zone_pd_d1', E)
    w = torch.as_tensor(src['theta'][0][-1]).clone()
    opp = torch.as_tensor(src['theta'][1][-1]).clone()
    gen = torch.Generator().manual_seed(12345)
    rows = []
    for k in range(steps + 1):
        leaf = w.detach().requires_grad_(True)
        p, q = g.policy(leaf, 0), g.policy(opp, 1)
        J = g.returns(p, q)[:, 0]
        grad, = torch.autograd.grad(J.sum(), leaf)
        m = measure_batch(g, p.detach(), q)
        for j in range(w.shape[0]):
            r = dict(step=k, chain=j, D1=float(m['D1'][j]), C1=float(m['C1'][j]), J1=float(m['J1'][j]),
                     norm=float(w[j].norm()), V=float(-J[j] + 0.5 * a * (w[j] ** 2).sum()))
            if k % every == 0:
                r['S'] = regularised_sharpness(g, w[j], opp[j], a, tol=1e-3)
            rows.append(r)
        if k == steps:
            break
        w = w + eta * (grad - a * w) + (2 * eta * T) ** .5 * torch.randn(w.shape, generator=gen, dtype=torch.float64)
    d = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path, index=False)
    return d


def boundary_distance_job(job):
    """job = (out, T): at every D checkpoint of the conditional runs listed below, the top eigenvalue S and eigenvector
    v of the Hessian of V, and the distances d+ and d- along +v and -v at which the D share falls to 0.5. With the
    Witten-corrected spread sigma^2 = T / (S (1 - eta S / 2)) along v, Phi(-d+ / sigma) + Phi(-d- / sigma) is the chance
    per update of being pushed across the D boundary along v (1 when eta S >= 2). Cached as
    runs/autopsy/boundary_distances.csv."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    from scipy.stats import norm as Normal
    out, T = job
    torch.set_num_threads(1)
    path = Path(out) / 'runs' / 'autopsy' / 'boundary_distances.csv'
    if path.exists():
        return pd.read_csv(path)
    E = settings()
    g = game('zone_pd_d1', E)
    P = g.n_params
    runs = [('zone_pd_d1_home_T0.001_eta0.3_c5', 5), ('zone_pd_d1_home_T0.001_eta0.1_c5', 5),
            ('zone_pd_d1_defect_T0.001_eta0.1_c5', 5), ('zone_pd_d1_home_T0.001_eta0.1_c25', 25),
            ('zone_pd_d1_defect_T0.001_eta0.1_c25', 25)]
    ts = np.concatenate([np.arange(0.002, 0.1, 0.002), np.arange(0.1, 1.0, 0.01)])
    rows = []
    for name, c in runs:
        a = c * T
        run = load(Path(out) / 'runs' / 'conditional' / name)
        for k, step in enumerate(run['steps']):
            if step == 0:
                continue
            for j, s in enumerate(run['config']['seeds']):
                th1, th2 = (torch.as_tensor(run['theta'][i][k, j]) for i in range(2))
                q = g.policy(th2[None], 1)
                if measure_batch(g, g.policy(th1[None], 0), q)['D1'][0] <= .5:
                    continue
                x = th1.clone().requires_grad_(True)
                J = g.returns(g.policy(x[None], 0), q)[0, 0]
                gr, = torch.autograd.grad(J, x, create_graph=True)

                def hv(v):
                    v = torch.as_tensor(np.asarray(v).reshape(-1), dtype=torch.float64)
                    o, = torch.autograd.grad(gr, x, grad_outputs=v, retain_graph=True)
                    return a * v.numpy() - o.detach().numpy()
                lam, vec = eigsh(LinearOperator((P, P), matvec=hv, dtype=np.float64), k=1, which='LA', tol=1e-4)
                S, v = float(lam[0]), torch.as_tensor(vec[:, 0])
                d = {}
                for sign in (1, -1):
                    W = th1[None] + sign * torch.as_tensor(ts)[:, None] * v[None]
                    D1 = measure_batch(g, g.policy(W, 0), q.expand(len(ts), *q.shape[1:]))['D1']
                    hit = np.nonzero(D1 <= .5)[0]
                    d[sign] = float(ts[hit[0]]) if len(hit) else np.inf
                row = dict(run=name, c=c, step=step, seed=s, S=S, d_plus=d[1], d_minus=d[-1])
                for eta in (0.1, 0.3):
                    k2 = S * (1 - eta * S / 2)
                    row[f'p_exit_eta{eta:g}'] = 1.0 if k2 <= 0 else float(
                        Normal.cdf(-d[1] / np.sqrt(T / k2)) + Normal.cdf(-d[-1] / np.sqrt(T / k2)))
                rows.append(row)
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def prior_steps_path(out, name, T, etas, split):
    """Run folder of the joint prior game with per-player steps (eta_1, eta_2)."""
    return Path(out) / 'runs' / 'prior' / f'{name}_T{T:g}_eta{etas[0]:g}_{etas[1]:g}_{split}'


def prior_steps_job(job):
    """job = (out, name, T, (eta_1, eta_2), split): `prior_eta_job` with a step of its own for each player, for
    steps x 0.3 / min(eta) updates (the smaller-step player gets notebook 16's diffusion time)."""
    out, name, T, etas, split = job
    torch.set_num_threads(1)
    E = settings()
    X = E['prior_scan']
    seeds = E['seeds'] if split == 'discovery' else E['confirmation_seeds']
    etas = tuple(float(e) for e in etas)
    path = prior_steps_path(out, name, T, etas, split)
    if (path / 'metrics.csv').exists():
        return str(path)
    k = E['learning_rate'] / min(etas)
    train(game(name, E), seeds, int(round(X['steps'] * k)), etas, path=path,
          measure_every=int(round(X['measure_every'] * k)), checkpoint_every=int(round(X['checkpoint_every'] * k)),
          temperature=T, noise_seed=E['noise']['noise_seed'], weight_decay=X['precision'] * T)
    return str(path)


def prior_c_path(out, name, T, c, etas, split):
    """Run folder of the joint prior game with prior precision c and per-player steps."""
    return Path(out) / 'runs' / 'prior' / f'{name}_T{T:g}_c{c:g}_eta{etas[0]:g}_{etas[1]:g}_{split}'


def prior_c_job(job):
    """job = (out, name, T, c, (eta_1, eta_2), split): both players learn from scratch with noise T, prior N(0, I / c)
    (weight decay a = c T) and their own steps, for prior_scan.steps x 0.3 / min(eta) updates."""
    out, name, T, c, etas, split = job
    torch.set_num_threads(1)
    E = settings()
    X = E['prior_scan']
    seeds = E['seeds'] if split == 'discovery' else E['confirmation_seeds']
    etas = tuple(float(e) for e in etas)
    path = prior_c_path(out, name, T, c, etas, split)
    if (path / 'metrics.csv').exists():
        return str(path)
    k = E['learning_rate'] / min(etas)
    train(game(name, E), seeds, int(round(X['steps'] * k)), etas, path=path,
          measure_every=int(round(X['measure_every'] * k)), checkpoint_every=int(round(X['checkpoint_every'] * k)),
          temperature=T, noise_seed=E['noise']['noise_seed'], weight_decay=c * T)
    return str(path)
