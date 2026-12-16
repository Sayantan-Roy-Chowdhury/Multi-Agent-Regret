"""Sharpness of the defecting minimum for the input-bit networks of notebook 17 (eta = 0.3, seed 0)."""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, stability_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd')
jobs = [(OUT, name, 0.3) for name in E['stability']['bit_games']
        if not (OUT / 'runs' / 'stability' / f'{name}_eta0.3' / 'metrics.csv').exists()]
if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(stability_job, jobs, 3)
    print('SWEEP DONE', flush=True)
