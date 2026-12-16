"""The two-sharpness stability map for two learners (a = 0.01): exploitation (S = 7.2) vs mutual defection (S = 4.1)."""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, asym_eta_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd'); X = E['asym_eta2']; G = E['asym_eta']['game']
jobs = [(OUT, G, tuple(e), X['decay'], 0.0, start) for e, start in X['runs']]
jobs.sort(key=lambda j: min(j[2]))              # longest (smallest step) first
if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(asym_eta_job, jobs, 3)
    print('SWEEP DONE', flush=True)
