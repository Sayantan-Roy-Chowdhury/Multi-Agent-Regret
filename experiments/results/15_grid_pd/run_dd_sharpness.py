"""Sharpness of the mutual-defection minimum against weight decay (two noiseless learners, small step)."""
import sys, json; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, dd_sharpness_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd'); X = E['dd_sharpness']
jobs = [(OUT, X['game'], a, X['eta']) for a in X['decays']]
if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(dd_sharpness_job, jobs, 2)
    for a in X['decays']:
        r = json.loads((OUT / 'runs' / 'dd_sharpness' / f"{X['game']}_a{a:g}_eta{X['eta']:g}" / 'result.json').read_text())
        print({k: v for k, v in r.items() if k != 'D1_path'}, flush=True)
    print('SWEEP DONE', flush=True)
