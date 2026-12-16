"""Temptation sweep: unchanged dominant outcome, sign-changing regret interaction.

Run from VS Code with ``run_sweep(OUT)`` or from the project root with::

    taskset -c 1 .venv/bin/python experiments/pd_temptation.py --recompute

The initial saved summary was computed with this algorithm on 2026-12-15. Its
per-seed trajectories were not retained; a recomputation additionally saves them.
"""
from pathlib import Path
import argparse
import json
import pandas as pd

try:
    from . import pd_geometry as game
except ImportError:
    import pd_geometry as game

SPEC = {
    'temptations': [3.2, 4.0, 5.0],
    'R': 3.0, 'S': 0.0, 'P': 1.0,
    'seeds': list(range(8)), 'steps': 4000, 'eta': 0.2,
    'method': 'simultaneous', 'record_every': 100,
    'normalization': 'common payoff range per game',
    'architecture': 'pd_geometry: independent 1-8-1 tanh/sigmoid MLPs',
}


def run_sweep(out_dir=None, recompute=False):
    """Return the three-row summary and save exact training data when recomputed.

    ``out_dir`` is the experiment result directory (its ``data/`` subdirectory is
    used). Cached summaries require an identical specification. The monotonicity
    count concerns recorded checkpoints, not every discrete optimizer update.
    """
    out = Path(out_dir) if out_dir is not None else game.OUT
    data = out / 'data'
    data.mkdir(parents=True, exist_ok=True)
    summary_path = data / 'temptation_sweep.csv'
    spec_path = data / 'temptation_spec.json'
    if summary_path.exists() and not recompute:
        if not spec_path.exists() or json.loads(spec_path.read_text())['spec'] != SPEC:
            raise ValueError('Cached temptation sweep has missing/different settings; use recompute=True.')
        return pd.read_csv(summary_path)

    rows, training_rows, seed_rows = [], [], []
    for temptation in SPEC['temptations']:
        name = f'temptation_{temptation}'
        previous = game.GAMES.get(name)
        game.GAMES[name] = ([[3, 0], [temptation, 1]],
                           [[3, temptation], [0, 1]])
        try:
            training, states = game.train_one(
                name, seeds=SPEC['seeds'], steps=SPEC['steps'], eta=SPEC['eta'])
            geom = game.geometry_one(states[0][0], name)
        finally:
            if previous is None:
                game.GAMES.pop(name)
            else:
                game.GAMES[name] = previous
        final = training[training.step == SPEC['steps']]
        nonmonotonic = 0
        for seed, trajectory in training.groupby('seed'):
            increased = bool((trajectory.p.diff().dropna() > 1e-14).any()
                             or (trajectory.q.diff().dropna() > 1e-14).any())
            nonmonotonic += int(increased)
            last = trajectory.iloc[-1]
            seed_rows.append(dict(T=temptation, seed=int(seed), p=float(last.p),
                                  q=float(last.q), nashconv=float(last.nashconv),
                                  increased_at_recorded_checkpoints=increased))
        rows.append(dict(
            T=temptation, c=4-temptation,
            probability_space_NashConv_cross=-2*(4-temptation)/temptation,
            median_final_p=final.p.median(), median_final_q=final.q.median(),
            median_final_nashconv=final.nashconv.median(),
            nonmonotonic_seeds=nonmonotonic, anti_norm=geom['anti_norm'],
            cross_sum=geom['cross_sum'], cross_diff=geom['cross_diff']))
        training_rows.append(training.assign(T=temptation))
        print(f'T={temptation:g}: median final NashConv={final.nashconv.median():.8f}; '
              f'{nonmonotonic}/8 seeds increase cooperation at a recorded checkpoint.', flush=True)

    result = pd.DataFrame(rows)
    result.to_csv(summary_path, index=False)
    pd.concat(training_rows, ignore_index=True).to_csv(data / 'temptation_training.csv', index=False)
    pd.DataFrame(seed_rows).to_csv(data / 'temptation_seeds.csv', index=False)
    spec_path.write_text(json.dumps(dict(spec=SPEC, raw_trajectories_saved=True), indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--recompute', action='store_true')
    parser.add_argument('--out-dir', type=Path, default=game.OUT)
    args = parser.parse_args()
    print(run_sweep(args.out_dir, recompute=args.recompute).to_string(index=False))
