"""Weak prior (c = 5, T = 1e-3) at intermediate steps: does the sharp fraction of the defecting cloud predict the D share?"""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, conditional_prior_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd'); X = E['exit_scan']
jobs = [(OUT, X['game'], start, X['temperature'], eta, X['c']) for eta in X['etas'] for start in ['home', 'defect']]
if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(conditional_prior_job, jobs, 2)
    print('SWEEP DONE', flush=True)
