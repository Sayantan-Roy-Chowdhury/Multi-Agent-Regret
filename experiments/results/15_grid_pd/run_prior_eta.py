"""Launches the stability locator and the two joint small-step prior runs in parallel (3 processes)."""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, stability_job, prior_eta_job, run_pool
E = settings(); OUT = results_dir('15_grid_pd')
L = E['stability_locator']
jobs = [('stab', (OUT, L['game'], L['eta'], 0, L['decays']))] + [('prior', (OUT, n, T, eta, 'discovery')) for n, T, eta in E['prior_eta']['runs']]

def run(job):
    kind, args = job
    return (stability_job if kind == 'stab' else prior_eta_job)(args)

if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(run, jobs, 3)
    print('SWEEP DONE', flush=True)
