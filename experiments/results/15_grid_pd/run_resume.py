"""Relaunches every run lost when the machine went down at 18:21 on 2026-12-16, as one pool of 4 workers (the
efficiency cores, one process each), longest first. Finished runs are cache hits and return at once.

Lost: morse_chicken (2), prior_eta T = 1e-3 at eta = 0.05, cycle_eta, prior_steps (2), asym_eta2 (4; the
(0.1, 0.1) DC run had been written as zero-length files), dd_sharpness at a = 0.04, and the rest of asym_eta."""
import sys, time, traceback; sys.path.insert(0, '.')
from core import results_dir
from gridpd import (settings, run_pool, prior_c_job, prior_eta_job, norm_eta_job, prior_steps_job, asym_eta_job,
                    dd_sharpness_job)
E = settings(); OUT = results_dir('15_grid_pd')
MC, PE, PS, CY, A1, A2, DD = (E[k] for k in ['morse_chicken', 'prior_eta', 'prior_steps', 'cycle_eta', 'asym_eta',
                                             'asym_eta2', 'dd_sharpness'])
FN = dict(chicken=prior_c_job, prior_eta=prior_eta_job, cycle=norm_eta_job, prior_steps=prior_steps_job,
          asym=asym_eta_job, dd=dd_sharpness_job)
r = E['learning_rate']
jobs = [('chicken', (OUT, MC['game'], T, c, (eta, eta), 'discovery'), E['prior_scan']['steps'] * r / eta)
        for T, c, eta in MC['runs']]
jobs += [('prior_eta', (OUT, n, T, eta, 'discovery'), E['prior_scan']['steps'] * r / eta) for n, T, eta in PE['runs']]
jobs += [('cycle', (OUT, CY['game'], CY['mode'], CY['eta'], 'discovery'), E['norm_control']['steps'] * r / CY['eta'])]
jobs += [('prior_steps', (OUT, PS['game'], PS['temperature'], tuple(e), 'discovery'), E['prior_scan']['steps'] * r / min(e))
         for e in PS['runs']]
jobs += [('asym', (OUT, A1['game'], tuple(e), A2['decay'], 0.0, start), A1['steps'] * r / min(e)) for e, start in A2['runs']]
jobs += [('asym', (OUT, A1['game'], tuple(e), a), A1['steps'] * r / min(e)) for a in A1['decays'] for e in A1['etas']]
jobs += [('dd', (OUT, DD['game'], a, DD['eta']), DD['steps'] / 4) for a in DD['decays']]   # one seed: cheaper updates
jobs.sort(key=lambda j: -j[2])                    # longest first


def run(job):
    kind, args, cost = job
    t = time.time()
    try:
        FN[kind](args)
        print(f'{time.strftime("%H:%M:%S")} done {kind} {args[1:]} in {(time.time() - t) / 60:.1f} min', flush=True)
    except Exception:
        print(f'{time.strftime("%H:%M:%S")} FAILED {kind} {args[1:]}\n{traceback.format_exc()}', flush=True)


if __name__ == '__main__':
    print(f'{len(jobs)} jobs (finished ones return from cache)', flush=True)
    run_pool(run, jobs, 4)
    print('SWEEP DONE', flush=True)
