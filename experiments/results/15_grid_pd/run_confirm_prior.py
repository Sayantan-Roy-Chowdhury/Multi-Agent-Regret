"""Fresh-seed confirmation of the wall-vs-interior result, prior (decay) mode only (4 layouts)."""
import sys; sys.path.insert(0, '.')
from core import results_dir
from gridpd import settings, norm_job, norm_path, run_pool
E = settings(); OUT = results_dir('15_grid_pd')
jobs = [(OUT, name, 'decay', 'confirmation') for name in E['confirm']['games']
        if not (norm_path(OUT, name, 'decay', 'confirmation', E) / 'metrics.csv').exists()]
if __name__ == '__main__':
    print(f'{len(jobs)} jobs to run', flush=True)
    run_pool(norm_job, jobs, 4)
    print('SWEEP DONE', flush=True)
