"""Two learners with unequal step sizes from the DD start (noiseless): does the edge of stability pick the exploiter?"""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, asym_eta_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd'); X = E['asym_eta']
jobs = [(OUT, X['game'], tuple(e), a) for a in X['decays'] for e in X['etas']]
if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(asym_eta_job, jobs, 2)
    print('SWEEP DONE', flush=True)
