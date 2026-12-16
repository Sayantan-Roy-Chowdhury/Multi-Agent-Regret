"""Local learning coefficient (LLC) estimates for functions of the two players' regrets (notebook 11).

The functions studied are linear in the regrets, f = a1 * R1 + a2 * R2, with each R_i measured in units of
the game's payoff range (max payoff - min payoff), so f is on the same scale in every game.

Estimator (Lau et al. 2023, "Quantifying degeneracy in singular models via the learning coefficient"):

    lambda_hat(w*) = n_beta * ( E[f(w)] - f(w*) ),   w ~ exp( -n_beta f(w) - gamma/2 |w - w*|^2 ),

sampled with unadjusted Langevin dynamics on the exact f. There is no dataset and no minibatch noise here,
so n*beta is a single inverse temperature, `n_beta`.

A configuration fixes f and which parameters may move: both players ('joint') or one player only ('p1' or
'p2'); the frozen block stays at w*. All configurations at one checkpoint share their noise streams (common
random numbers): a 'p1' chain receives exactly the player-1 half of the noise of the matching 'joint' chain.
If f(theta1, theta2) = g(theta1) + h(theta2) splits over the players, the joint chain is then literally the
two one-player chains run side by side, so lambda_joint = lambda_p1 + lambda_p2 holds for every chain, at any
n_beta, gamma, step size and chain length, and whether or not w* is a minimum of f.
"""
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from core import baseline_run, features, layer_shapes, make_game_b

SHAPES = layer_shapes(5)                               # [(16, 5), (16, 16), (5, 16)]
N_PARAMS = sum(n_out * n_in + n_out for n_out, n_in in SHAPES)   # 453 per player
COEF = {'sum': (1., 1.), 'diff': (1., -1.), 'R1': (1., 0.), 'R2': (0., 1.)}   # f = a1 R1 + a2 R2
BLOCKS = {'joint': (1., 1.), 'p1': (1., 0.), 'p2': (0., 1.)}                 # which players move
MAIN_CONFIGS = [(f, b) for f in ['sum', 'diff'] for b in ['joint', 'p1', 'p2']] + [('R1', 'p1'), ('R2', 'p2')]


def payoff_range(game):
    return float(game.reward[-1].max() - game.reward[-1].min())


class ExactRegret:
    """Batched, differentiable exact J, B and R = B - J of Game B for K parameter pairs at once.

    Same dynamic programme as core.evaluate / core.best_response, rewritten for speed: only the final cells
    are rewarded, and each player's next cell depends only on its own move, so the backward induction runs
    over pairs of cells (9 x 9) with per-player next-cell distributions."""

    def __init__(self, game):
        self.game = game
        self.x = features(game).reshape(-1, 5)                       # [H*S, 5]
        n, st = game.grid_size ** 2, game.states
        cell1, cell2 = st[:, 0] * game.grid_size + st[:, 1], st[:, 2] * game.grid_size + st[:, 3]
        nxt = game.transition
        nxt1, nxt2 = nxt[:, :, 0] // n, nxt[:, 0, :] % n
        if not ((nxt // n == nxt1[:, :, None]).all() and (nxt % n == nxt2[:, None, :]).all()):
            raise ValueError('moves do not factorise over players')
        if not np.allclose(game.reward[:-1], 0):
            raise ValueError('only the final step may be rewarded')
        self.M1 = torch.as_tensor(np.eye(n)[nxt1], dtype=torch.float64)   # [S, 5, 9] P1 move -> next cell
        self.M2 = torch.as_tensor(np.eye(n)[nxt2], dtype=torch.float64)
        U = np.zeros((n, n, 2))
        U[cell1, cell2] = game.reward[-1, np.arange(len(st)), 4, 4]        # payoff of the final cells
        self.U, self.n, self.s0 = torch.as_tensor(U, dtype=torch.float64), n, int(game.mu.argmax())
        if game.mu[self.s0] != 1:
            raise ValueError('expects a deterministic start')

    def policy(self, theta):
        """theta [K, 453] -> action probabilities [K, H, S, 5]."""
        h, off = self.x.expand(theta.shape[0], -1, -1), 0
        for k, (n_out, n_in) in enumerate(SHAPES):
            W = theta[:, off:off + n_out * n_in].view(-1, n_out, n_in)
            off += n_out * n_in
            b = theta[:, off:off + n_out]
            off += n_out
            h = torch.baddbmm(b[:, None, :], h, W.transpose(1, 2))
            if k < len(SHAPES) - 1:
                h = torch.relu(h)
        return h.view(theta.shape[0], self.game.horizon, -1, 5).softmax(-1)

    def __call__(self, theta1, theta2):
        """Returns J [K, 2], B [K, 2], R [K, 2] (raw payoff units)."""
        p, q = self.policy(theta1), self.policy(theta2)
        K, n = p.shape[0], self.n
        V = self.U.expand(K, n, n, 2)
        W1, W2 = self.U[..., 0].expand(K, n, n), self.U[..., 1].expand(K, n, n)
        for t in reversed(range(self.game.horizon)):
            P1 = torch.einsum('ksa,sac->ksc', p[:, t], self.M1)           # next-cell distributions [K, S, 9]
            P2 = torch.einsum('ksb,sbc->ksc', q[:, t], self.M2)
            V = torch.einsum('ksc,kcdj,ksd->ksj', P1, V, P2).view(K, n, n, 2)
            W1 = torch.einsum('sac,kcd,ksd->ksa', self.M1, W1, P2).max(-1).values.view(K, n, n)
            W2 = torch.einsum('ksc,kcd,sbd->ksb', P1, W2, self.M2).max(-1).values.view(K, n, n)
        J = V.reshape(K, -1, 2)[:, self.s0]
        B = torch.stack([W1.reshape(K, -1)[:, self.s0], W2.reshape(K, -1)[:, self.s0]], -1)
        return J, B, B - J


def langevin(objective, theta_star, masks, noise_index, n_chains, n_beta, gamma, eps, steps, seed=0):
    """Localized unadjusted Langevin dynamics, K configurations in parallel.

        theta <- theta - (eps/2) (n_beta grad f + gamma (theta - theta*)) + N(0, eps),  on unmasked coordinates.

    objective(theta [K, D]) -> (f [K], aux [K, m]); n_beta, gamma, eps: floats or [K, 1] tensors;
    masks [K, D]: 1 where a configuration may move; noise_index [K]: which of the n_chains noise streams
    each configuration uses. Returns the f trace [steps, K], aux trace [steps, K, m] and |grad f(w*)| [K]."""
    K, D = masks.shape
    gen = torch.Generator().manual_seed(seed)
    theta = theta_star.expand(K, D).clone()
    trace, aux_trace = [], []
    for t in range(steps):
        leaf = theta.detach().requires_grad_(True)
        f, aux = objective(leaf)
        grad, = torch.autograd.grad(f.sum(), leaf)
        if t == 0:
            grad_norm0 = (grad * masks).norm(dim=1)
        trace.append(f.detach())
        aux_trace.append(aux.detach())
        z = torch.randn(n_chains, D, generator=gen, dtype=torch.float64)[noise_index]
        theta = theta - masks * (eps / 2 * (n_beta * grad + gamma * (theta - theta_star)) - eps ** .5 * z)
        if not torch.isfinite(theta).all():
            raise FloatingPointError(f'Langevin chain diverged at step {t}')
    return torch.stack(trace).numpy(), torch.stack(aux_trace).numpy(), grad_norm0.numpy()


def estimate(game, theta_star, configs, chains, burn_in, draws, seed=0, regret=None, shared_noise=True):
    """LLC estimates at w* = theta_star (flat [906]) for configurations (f, block, n_beta, gamma, eps).

    Returns a dict of lists (JSON-ready): llc [n_cfg][chains], f_star [n_cfg], grad_norm [n_cfg] (|grad f(w*)|
    on the moving block), mean_R [n_cfg][chains][2] (sampled regrets, scaled), R_star [2] (scaled), and, for
    each f that appears with all three blocks, the largest per-step violation of
    f_joint(t) - f_p1(t) - f_p2(t) + f(w*) = 0 over the chains ('step_gap').
    shared_noise=False gives every configuration its own noise stream (no common random numbers)."""
    regret = regret or ExactRegret(game)
    scale = payoff_range(game)
    rep = lambda rows: torch.tensor(rows, dtype=torch.float64).repeat_interleave(chains, 0)
    A = rep([COEF[c[0]] for c in configs])
    blk = rep([BLOCKS[c[1]] for c in configs])
    n_beta, gamma, eps = (rep([[c[k]] for c in configs]) for k in (2, 3, 4))
    masks = torch.cat([blk[:, :1].expand(-1, N_PARAMS), blk[:, 1:].expand(-1, N_PARAMS)], 1)
    K = len(configs) * chains
    noise_index = torch.arange(chains).repeat(len(configs)) if shared_noise else torch.arange(K)

    def objective(theta):
        R = regret(theta[:, :N_PARAMS], theta[:, N_PARAMS:])[2] / scale
        return (A * R).sum(-1), R

    with torch.no_grad():
        R_star = regret(theta_star[None, :N_PARAMS], theta_star[None, N_PARAMS:])[2][0] / scale
    f_star = (A * R_star).sum(-1).numpy()
    trace, aux, grad0 = langevin(objective, theta_star, masks, noise_index, chains if shared_noise else K,
                                 n_beta, gamma, eps, burn_in + draws, seed)
    llc = n_beta[:, 0].numpy() * (trace[burn_in:].mean(0) - f_star)
    shape = (len(configs), chains)
    out = dict(llc=llc.reshape(shape).tolist(), f_star=f_star.reshape(shape)[:, 0].tolist(),
               grad_norm=grad0.reshape(shape)[:, 0].tolist(),
               mean_R=aux[burn_in:].mean(0).reshape(*shape, 2).tolist(), R_star=R_star.tolist(), step_gap={})
    names = [tuple(c[:2]) for c in configs]
    tr = trace.reshape(len(trace), *shape)
    for f in COEF:
        if all((f, b) in names for b in BLOCKS):
            j, a, b = (names.index((f, x)) for x in ('joint', 'p1', 'p2'))
            out['step_gap'][f] = float(np.abs(tr[:, j] - tr[:, a] - tr[:, b] + f_star.reshape(shape)[j, 0]).max())
    return out


# ------------------------------------------------------------------ cached checkpoint estimates and sweeps

def job_path(out_dir, kind, mode, seed, step):
    return Path(out_dir) / 'llc' / kind / f'{mode}_seed{seed}_step{step}.json'


def run_job(job):
    """job = (out_dir, kind, mode, seed, step, configs, chains, burn_in, draws, noise_seed[, shared_noise]).
    Cached as JSON."""
    out_dir, kind, mode, seed, step, configs, chains, burn_in, draws, noise_seed, *rest = job
    shared_noise = rest[0] if rest else True
    path = job_path(out_dir, kind, mode, seed, step)
    spec = dict(mode=mode, seed=seed, step=step, configs=[list(c) for c in configs], chains=chains,
                burn_in=burn_in, draws=draws, noise_seed=noise_seed)
    if not shared_noise:
        spec['shared_noise'] = False
    if path.exists():
        cached = json.loads(path.read_text())
        if cached['spec'] != spec:
            raise ValueError(f'{path} was computed with {cached["spec"]}; delete it to recompute')
        return cached
    torch.set_num_threads(1)
    game = make_game_b(mode)
    theta_star = torch.cat(baseline_run(mode, seed).theta(step))
    result = dict(spec=spec, **estimate(game, theta_star, configs, chains, burn_in, draws, noise_seed,
                                        shared_noise=shared_noise))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix('.tmp').write_text(json.dumps(result))
    path.with_suffix('.tmp').rename(path)                 # atomic: a file on disk is always complete
    return result


def run_jobs(jobs, processes):
    """Run the jobs that are not cached yet in a process pool; returns the results in job order."""
    todo = [j for j in jobs if not job_path(*j[:5]).exists()]
    if todo:
        with mp.get_context('fork').Pool(processes) as pool:
            for _ in pool.imap_unordered(run_job, todo):
                pass
    return [run_job(j) for j in jobs]


def sweep_jobs(out_dir, E, training):
    """All jobs of notebook 11, from the llc_game_type block of parameters.yaml (E) and the training block."""
    est, rob, cal = E['estimator'], E['robustness'], E['calibration']
    common = (est['chains'], est['burn_in'], est['draws'], est['noise_seed'])
    main = [(f, b, est['n_beta'], est['gamma'], est['step_size']) for f, b in MAIN_CONFIGS]
    robust = [(f, b, rob['n_beta'], rob['gamma'], rob['step_size']) for f, b in MAIN_CONFIGS]
    calib = [('sum', 'joint', nb, g, c / max(nb, g))
             for nb in cal['n_beta'] for g in cal['gamma'] for c in cal['step_factor']]
    every_checkpoint = range(0, training['steps'] + 1, training['checkpoint_every'])
    coarse = range(0, training['steps'] + 1, E['confirmation_every'])
    return dict(
        calibration=[(out_dir, 'calibration', m, 0, t, calib, est['chains'], cal['burn_in'], cal['draws'],
                      est['noise_seed']) for m, t in cal['points']],
        discovery=[(out_dir, 'main', m, s, t, main, *common)
                   for m in E['modes'] for s in E['discovery_seeds'] for t in every_checkpoint],
        robustness=[(out_dir, 'robust', m, s, t, robust, *common)
                    for m in E['modes'] for s in E['discovery_seeds'] for t in rob['steps']],
        confirmation=[(out_dir, 'main', m, s, t, main, *common)
                      for m in E['modes'] for s in E['confirmation_seeds'] for t in coarse],
        independent=[(out_dir, 'independent', m, 0, t, main[:6], E['independent_noise']['chains'],
                      est['burn_in'], est['draws'], est['noise_seed'], False)
                     for m in E['modes'] for t in E['independent_noise']['steps']])
