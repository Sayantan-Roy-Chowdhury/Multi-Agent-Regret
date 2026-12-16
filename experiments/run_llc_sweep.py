"""Resume the notebook-11 LLC sweep; finished checkpoints are cached and skipped. Run from experiments/: python3 run_llc_sweep.py"""
from core import PARAMS, results_dir
from llc import sweep_jobs, run_jobs
E = PARAMS['experiments']['llc_game_type']
OUT = results_dir('11_llc_game_type')
J = sweep_jobs(OUT, E, PARAMS['training'])
print({k: len(v) for k, v in J.items()}, flush=True)
run_jobs(J['calibration'] + J['discovery'] + J['robustness'] + J['independent'] + J['confirmation'], E['processes'])
print('SWEEP DONE', flush=True)
