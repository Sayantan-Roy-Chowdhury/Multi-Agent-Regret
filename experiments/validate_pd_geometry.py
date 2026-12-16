"""Independent numerical checks for experiments 12 and 13; no training.

From the project root::

    .venv/bin/python experiments/validate_pd_geometry.py

The CLI restricts itself to one permitted CPU, uses one numerical thread, and
writes numerical evidence to each experiment's data/independent_audit.json.
The repeated-game Bellman and occupation-series checks do not use the library's
best-response enumeration or linear-system occupancy evaluator as their oracle.
"""
import argparse
import json
import os
from pathlib import Path

for env_name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[env_name] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl-pd-geometry-audit')


def audit_one_shot():
    import numpy as np
    import torch
    import pd_geometry as game

    validation = game.validate()
    gen = torch.Generator().manual_seed(991)
    records = []
    predicted_additive = {
        'prisoners_dilemma': ['diff'],
        'donation_pd': ['sum', 'diff'],
        'coordination': ['diff'],
        'matching_pennies': ['sum'],
        'asymmetric_pd': [],
    }
    for name in game.GAMES:
        w = game.init(0)
        geom = game.geometry_one(w, name)
        x = w.clone().requires_grad_(True)
        jac = torch.autograd.functional.jacobian(
            lambda z: game.field(z, name, True), x, vectorize=True).detach()
        v = torch.randn(w.shape, generator=gen)
        v /= v.norm()
        eps = 1e-5
        fd = (game.field((w+eps*v).requires_grad_(True), name).detach()
              - game.field((w-eps*v).requires_grad_(True), name).detach()) / (2*eps)
        jacobian_error = float((jac@v-fd).abs().max())
        _, interactions = game.langevin(w, name, burn=100, draws=100, chains=2)
        for interaction in interactions:
            if interaction['f'] in predicted_additive[name]:
                assert interaction['step_gap'] < 1e-12, (name, interaction)
        assert jacobian_error < 1e-8, (name, jacobian_error)
        assert geom['cross_identity_error'] < 1e-12, (name, geom)
        records.append(dict(
            game=name, field_jacobian_fd_error=jacobian_error,
            cross_identity_error=geom['cross_identity_error'],
            antisymmetric_field_norm=geom['anti_norm'],
            expected_additive=predicted_additive[name], interactions=interactions))
    return dict(
        purpose='Independent finite differences and exact common-noise factorization checks; no training.',
        status='passed', validation=validation, geometry_seed=0,
        directional_generator_seed=991, finite_difference_step=1e-5,
        common_noise_check=dict(burn=100, draws=100, chains=2, noise_seed=20261215,
                               nb=100., gamma=100., eps=.001),
        games=records)


def audit_repeated():
    import numpy as np
    import torch
    import repeated_pd as game

    rng = np.random.default_rng(731)
    p = rng.uniform(.02, .98, (40, 5))
    q = rng.uniform(.02, .98, (40, 5))
    discounts = np.tile([0., .2, .6, .95, .99], 8)
    pt, qt, dt = map(torch.tensor, (p, q, discounts))
    returns = game.returns(pt, qt, dt).numpy()
    occupancy = game.occupancy(pt, qt, dt).numpy()
    best_response = game.best_response(pt, qt, dt).numpy()
    occupancy_error = float(np.max(abs(occupancy.sum(-1)-1)))
    payoff_error = float(np.max(abs(occupancy@game.PAY.numpy()-returns)))

    # Independently sum discounted outcome distributions for 5000 stages.
    start = game.outcome(pt[:, 0], qt[:, 0]).numpy()
    transition = game.outcome(pt[:, 1:], qt[:, 1:]).numpy()
    mass, series, power = start.copy(), np.zeros_like(start), np.ones(40)
    for _ in range(5000):
        series += (1-discounts)[:, None]*power[:, None]*mass
        mass = np.einsum('bi,bij->bj', mass, transition)
        power *= discounts
    series_error = float(abs(series-occupancy).max())

    # Bellman maximization over the two actions, independent of enumerating
    # complete deterministic policies. The 4 states are previous outcomes.
    bellman_responses, iterations = [], []
    for player, opponent in [(0, q), (1, p)]:
        n = len(opponent)
        transition = np.zeros((n, 5, 2, 4))
        if player == 0:
            transition[:, :, 0, 0] = opponent
            transition[:, :, 0, 1] = 1-opponent
            transition[:, :, 1, 2] = opponent
            transition[:, :, 1, 3] = 1-opponent
        else:
            transition[:, :, 0, 0] = opponent
            transition[:, :, 0, 2] = 1-opponent
            transition[:, :, 1, 1] = opponent
            transition[:, :, 1, 3] = 1-opponent
        value = np.zeros((n, 4))
        rewards = game.PAY.numpy()[:, player]
        for k in range(6000):
            updated = np.einsum(
                'bsak,bk->bsa', transition[:, 1:],
                (1-discounts)[:, None]*rewards+discounts[:, None]*value).max(-1)
            if np.max(abs(updated-value)) < 1e-14:
                break
            value = updated
        else:
            raise AssertionError('Independent Bellman iteration did not converge.')
        initial = np.einsum(
            'bak,bk->ba', transition[:, 0],
            (1-discounts)[:, None]*rewards+discounts[:, None]*updated).max(-1)
        bellman_responses.append(initial)
        iterations.append(k)
    best_response_error = float(abs(np.stack(bellman_responses, -1)-best_response).max())

    # Differentiation checks use returns directly and a symmetric difference.
    weights = game.init(4).requires_grad_(True)
    discount = .95
    field = game.field(weights, discount).detach()
    own_gradient_error = 0.
    for index in [(0, 0), (0, 42), (1, 7), (1, 42)]:
        perturbation = torch.zeros_like(weights)
        perturbation[index] = 1e-5
        def objective(v):
            return game.returns(game.policy(v[0]), game.policy(v[1]), discount)
        numerical = (objective(weights+perturbation)[index[0]]
                     - objective(weights-perturbation)[index[0]]) / 2e-5
        own_gradient_error = max(own_gradient_error,
                                 float(abs(numerical-field[index]).detach()))
    flat = weights.detach().reshape(-1).requires_grad_(True)
    def field_function(z):
        return game.field(z.reshape(2, game.D), discount, True).reshape(-1)
    jac = torch.autograd.functional.jacobian(field_function, flat, vectorize=True).detach()
    direction = torch.tensor(rng.normal(size=flat.numel()))
    direction /= direction.norm()
    eps = 1e-5
    fd = (field_function((flat.detach()+eps*direction).requires_grad_(True)).detach()
          - field_function((flat.detach()-eps*direction).requires_grad_(True)).detach()) / (2*eps)
    jacobian_error = float((jac@direction-fd).abs().max())

    assert max(occupancy_error, payoff_error, series_error, best_response_error) < 1e-10
    assert max(own_gradient_error, jacobian_error) < 1e-8
    assert float((best_response-returns).min()) >= -1e-12
    return dict(
        status='passed', profile_seed=731, gradient_seed=4, batch_profiles=40,
        discounts=[0., .2, .6, .95, .99], finite_difference_step=eps,
        occupation_series_terms=5000, bellman_tolerance=1e-14,
        occupancy_total_error=occupancy_error,
        returns_from_occupancy_error=payoff_error,
        occupation_geometric_series_error=series_error,
        best_response_vs_bellman_error=best_response_error,
        bellman_iterations=iterations, own_gradient_fd_error=own_gradient_error,
        field_jacobian_fd_error=jacobian_error, min_regret=float((best_response-returns).min()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', type=int, default=None,
                        help='One CPU from the current permitted affinity mask; defaults to its minimum.')
    parser.add_argument('--out-root', type=Path,
                        default=Path(__file__).resolve().parent/'results')
    args = parser.parse_args()
    allowed = sorted(os.sched_getaffinity(0))
    cpu = allowed[0] if args.cpu is None else args.cpu
    if cpu not in allowed:
        parser.error(f'CPU {cpu} is not available; permitted CPUs: {allowed}')
    os.sched_setaffinity(0, {cpu})

    # Import after affinity and BLAS environment are set. pd_geometry also sets
    # torch's intra-op and inter-op pools to one thread on its first import.
    import torch
    torch.set_num_threads(1)
    reports = {'12_pd_regret_geometry': audit_one_shot(),
               '13_repeated_pd_geometry': audit_repeated()}
    for experiment, report in reports.items():
        report['runtime'] = dict(affinity=sorted(os.sched_getaffinity(0)),
                                 torch_threads=torch.get_num_threads(),
                                 torch_interop_threads=torch.get_num_interop_threads())
        destination = args.out_root/experiment/'data'/'independent_audit.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2))
        print(f'{experiment}: PASSED; numerical evidence saved to {destination}')
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
