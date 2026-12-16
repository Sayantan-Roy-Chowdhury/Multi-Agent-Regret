"""Weak prior (c = 5) at lower temperatures: is the loss of interior defection an equilibrium (Gibbs) effect?"""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, conditional_prior_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd'); X = E['conditional_temperature']
jobs = [(OUT, X['game'], 'home', T, X['eta'], X['c'], X['steps_scale']) for T in X['temperatures']]
if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(conditional_prior_job, jobs, 2)
    print('SWEEP DONE', flush=True)
