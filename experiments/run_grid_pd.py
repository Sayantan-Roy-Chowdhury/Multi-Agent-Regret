"""Background sweeps for notebooks 15+ (finished runs are cached and skipped). Run from experiments/:
    taskset -c 12-15 python3 run_grid_pd.py noise|construct|geometry|escape|conditional|conditional_bracket|critical_decay|stability|stability_seeds|threshold|conditional_eta|norm|layout|map_control|confirm|cycle_confirm|representation|rep_cones|prior_scan|sphere|cones|survival|llc_dd discovery|confirmation"""
import os, sys
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[k] = '1'
from core import results_dir
from gridpd import settings, noise_job, construct_job, geometry_job, escape_job, conditional_job, norm_job, norm_path, conditional_eta_job, critical_decay_job, stability_job, prior_job, prior_path, sphere_job, sphere_cones_job, cones_job, llc_dd_job, survival_job, run_pool, run_path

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
elif kind in ('norm', 'layout', 'map_control', 'confirm', 'cycle_confirm', 'representation'):
    X = E['norm_control'] if kind == 'norm' else E[kind]
    split = 'confirmation' if kind in ('confirm', 'cycle_confirm') else split
    todo = [(OUT, name, mode, split) for mode in X['modes'] for name in X['games']
            if not (norm_path(OUT, name, mode, split, E) / 'metrics.csv').exists()]
    fn = norm_job
elif kind == 'prior_scan':
    X = E['prior_scan']
    todo = [(OUT, name, T, split) for T in X['temperatures'] for name in X['games']
            if not (prior_path(OUT, name, T, split, E) / 'metrics.csv').exists()]
    fn = prior_job
elif kind == 'sphere':
    X = E['sphere']
    todo = [(OUT, name) for name in X['games'] if not (OUT / 'data' / f'sphere_cones_{name}.csv').exists()]
    run_pool(sphere_cones_job, todo, min(len(todo), E['processes'])) if todo else None
    todo = [(OUT, name, T) for T in X['temperatures'] for name in X['games']
            if not (OUT / 'runs' / 'sphere' / f'{name}_T{T:g}' / 'metrics.csv').exists()]
    fn = sphere_job
elif kind == 'survival':
    todo = [(OUT, name) for name in E['sphere']['games'] if not (OUT / 'data' / f'sphere_survival_{name}.csv').exists()]
    fn = survival_job
elif kind == 'llc_dd':
    todo = [(OUT, name) for name in E['llc_dd']['games'] if not (OUT / 'data' / f'llc_dd_{name}.csv').exists()]
    fn = llc_dd_job
elif kind == 'rep_cones':
    X = E['representation']
    todo = [(OUT, name, r) for r in X['cone_scales'] for name in X['games']
            if not (OUT / 'data' / f'cones_{name}_r{r:g}.csv').exists()]
    fn = cones_job
elif kind == 'cones':
    X = E['cones']
    todo = [(OUT, name, r) for r in X['scales'] for name in X['games']
            if not (OUT / 'data' / f'cones_{name}_r{r:g}.csv').exists()]
    fn = cones_job
elif kind == 'conditional':
    X = E['conditional']
    todo = [(OUT, name, st, T) for T in X['temperatures'] for name in X['games'] for st in X['starts']
            if not (OUT / 'runs' / 'conditional' / f'{name}_{st}_T{T:g}' / 'metrics.csv').exists()]
    fn = conditional_job
elif kind == 'stability':
    X = E['stability']
    todo = [(OUT, name, eta) for name in X['games']
            for eta in (X['wall_etas'] if 'wall' in name or name == 'zone_pd' else X['etas'])
            if not (OUT / 'runs' / 'stability' / f'{name}_eta{eta:g}' / 'metrics.csv').exists()]
    todo.sort(key=lambda j: j[2])                # longest (smallest eta) first
    fn = stability_job
elif kind == 'stability_seeds':
    X = E['stability_seeds']
    todo = [(OUT, name, eta, seed, X['decays']) for name in X['games'] for seed in X['seeds'] for eta in X['etas']]
    todo = [j for j in todo if not (OUT / 'runs' / 'stability' / (f'{j[1]}_eta{j[2]:g}_s{j[3]}_a' + '_'.join(f'{a:g}' for a in j[4]))
                                    / 'metrics.csv').exists()]
    todo.sort(key=lambda j: j[2])
    fn = stability_job
elif kind == 'threshold':
    X = E['threshold']
    todo = [(OUT, X['game'], eta, X['seed'], [float(a)], 'threshold') for a, etas in X['cases'].items() for eta in etas]
    todo = [j for j in todo if not (OUT / 'runs' / 'threshold' / f'{j[1]}_eta{j[2]:g}_a{j[4][0]:g}' / 'metrics.csv').exists()]
    todo.sort(key=lambda j: j[2])
    fn = stability_job
elif kind == 'critical_decay':
    todo = [(OUT, name) for name in E['critical_decay']['games']
            if not (OUT / 'data' / f'critical_decay_{name}.csv').exists()]
    fn = critical_decay_job
elif kind == 'conditional_bracket':
    X = E['conditional_bracket']
    todo = [(OUT, name, st, T) for T in X['temperatures'] for name in X['games'] for st in E['conditional']['starts']
            if not (OUT / 'runs' / 'conditional' / f'{name}_{st}_T{T:g}' / 'metrics.csv').exists()]
    fn = conditional_job
elif kind == 'conditional_eta':
    X = E['conditional_eta']
    todo = [(OUT, name, st, T, eta) for eta in X['etas'] for T in X['temperatures'] for name in X['games']
            for st in E['conditional']['starts']
            if not (OUT / 'runs' / 'conditional' / f'{name}_{st}_T{T:g}_eta{eta:g}' / 'metrics.csv').exists()]
    fn = conditional_eta_job
elif kind == 'escape':
    X = E['escape']
    todo = [(OUT, d, T) for T in X['temperatures'][::-1] for d in X['distances']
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
