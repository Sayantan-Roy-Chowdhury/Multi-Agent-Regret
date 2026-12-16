"""c = 5 at a smaller step: is the weak-prior loss of interior defection entropic (step-independent)?"""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, conditional_prior_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd'); X = E['conditional_prior']
jobs = [(OUT, X['game'], start, X['temperature'], eta, c) for c, eta in E['conditional_prior_extra']['runs'] for start in ['home', 'defect']]
if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(conditional_prior_job, jobs, 2)
    print('SWEEP DONE', flush=True)
