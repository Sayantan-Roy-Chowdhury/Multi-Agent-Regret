"""Launches the joint prior game with larger and unequal steps (experiments.grid_pd.prior_steps), 2 processes."""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, prior_steps_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd')
X = E['prior_steps']
jobs = [(OUT, X['game'], X['temperature'], tuple(etas), 'discovery') for etas in X['runs']]

if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(prior_steps_job, jobs, 2)
    print('SWEEP DONE', flush=True)
