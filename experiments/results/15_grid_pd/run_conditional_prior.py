"""Out-of-sample test of the stability criterion: one learner vs a frozen cooperator at T = 1e-3, prior precisions c."""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, conditional_prior_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd'); X = E['conditional_prior']
jobs = [(OUT, X['game'], start, X['temperature'], eta, c) for c, eta in X['runs'] for start in ['home', 'defect']]
jobs.sort(key=lambda j: j[4])                  # longest (smallest eta) first
if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(conditional_prior_job, jobs, 3)
    print('SWEEP DONE', flush=True)
