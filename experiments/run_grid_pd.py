"""Background sweeps for notebooks 15+ (finished runs are cached and skipped). Run from experiments/:
    taskset -c 12-15 python3 run_grid_pd.py noise|construct|geometry|escape|escape_prior|norm|layout discovery|confirmation"""
import os, sys
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[k] = '1'
from core import results_dir
from gridpd import settings, noise_job, construct_job, geometry_job, escape_job, prior_escape_job, norm_job, run_pool, run_path

kind, split = sys.argv[1], sys.argv[2]
E = settings()
OUT = results_dir('15_grid_pd')
if kind == 'noise':
    jobs = [(OUT, g, T, split) for T in E['noise']['temperatures'][::-1] for g in E['noise']['games']]
    todo = [j for j in jobs if not (run_path(j[0], 'noise', j[1], j[2], j[3]) / 'metrics.csv').exists()]
    fn = noise_job
elif kind == 'construct':
    C = E['construct']
    jobs = [(OUT, d, pay, T, split) for T in C['temperatures'][::-1] for d in C['distances'] for pay in C['payoffs']]
    todo = [j for j in jobs if not (run_path(OUT, 'construct', f'construct_{j[2]}_d{j[1]}', j[3], split)
                                    / 'metrics.csv').exists()]
    fn = construct_job
elif kind == 'norm':
    X = E['norm_control']
    todo = [(OUT, name, mode, split) for mode in X['modes'] for name in X['games'] if mode != 'free'   # in noise/
            and not (OUT / 'runs' / 'norm' / f"{name}_T{X['temperature']:g}_{mode}_{split}" / 'metrics.csv').exists()]
    fn = norm_job
elif kind == 'layout':
    X, L = E['norm_control'], E['layout']
    todo = [(OUT, name, mode, split) for mode in L['modes'] for name in L['games']
            if not (OUT / 'runs' / 'norm' / f"{name}_T{X['temperature']:g}_{mode}_{split}" / 'metrics.csv').exists()]
    fn = norm_job
elif kind == 'escape_prior':
    Pr = E['escape']['prior']
    todo = [(OUT, d, st, T) for T in Pr['temperatures'] for d in Pr['distances'] for st in Pr['starts']
            if not (OUT / 'runs' / 'escape_prior' / f'escape_d{d}_{st}_T{T:g}' / 'metrics.csv').exists()]
    fn = prior_escape_job
elif kind == 'escape':
    X = E['escape']
    todo = [(OUT, d, T) for T in X['temperatures'] for d in X['distances']
            if not (OUT / 'runs' / 'escape' / f'escape_d{d}_T{T:g}' / 'metrics.csv').exists()]
    fn = escape_job
else:                                     # cheap landscape diagnostics at every checkpoint of finished runs
    todo = [(OUT, k, p.name.rsplit('_T', 1)[0], float(p.name.rsplit('_T', 1)[1].rsplit('_', 1)[0]), split)
            for k in ('noise', 'construct') for p in sorted((OUT / 'runs' / k).glob(f'*_{split}'))
            if (p / 'metrics.csv').exists() and not (p / 'geometry.csv').exists()]
    fn = geometry_job
print(f'{len(todo)} jobs to run', flush=True)
run_pool(fn, todo, E['processes'])
print('SWEEP DONE', flush=True)
