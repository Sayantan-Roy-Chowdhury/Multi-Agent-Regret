"""Launches the two-learner runs where only one-sided defection has a minimum (experiments.grid_pd.morse_chicken)."""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, prior_c_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd')
X = E['morse_chicken']
jobs = [(OUT, X['game'], T, c, (eta, eta), 'discovery') for T, c, eta in X['runs']]

if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(prior_c_job, jobs, 2)
    print('SWEEP DONE', flush=True)
