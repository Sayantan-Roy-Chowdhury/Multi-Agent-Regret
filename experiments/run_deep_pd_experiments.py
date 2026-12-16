"""Reproduce all experiment-14 training sequentially on one CPU core.

Uses saved specifications, never cached numerical outputs. Run from project root:
  .venv/bin/python experiments/run_deep_pd_experiments.py
The build_deep_pd_notebook.py script renders the resulting outputs afterwards.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import json
from pathlib import Path


def run_all():
    from kernel_mechanism import run as kernel_run, analyze, OUT as KOUT
    from fixed_metric_pd import run as fixed_run
    from pd_geometry_switch import run as switch_run
    from neutral_manifold import run as neutral_run
    from repair_theory import run as repair_run
    root=KOUT.parent
    # Read every specification before recomputation rewrites any receipts.
    kernel_dirs=[KOUT,KOUT/'heldout',KOUT/'half_step',KOUT/'temporal',KOUT/'negative_heldout',root/'discount_phase']
    jobs=[(p,json.loads((p/'config.json').read_text())) for p in kernel_dirs]
    for p,c in jobs:
        print('Reproducing',p,flush=True)
        kernel_run(steps=c['steps'],eta=c['eta'],seeds=c['seeds'],discounts=c['discounts'],rhos=c['rhos'],out_dir=p,record_every=c.get('record_every'))
        analyze(p)
    for sub in ['fixed_metric','fixed_metric/heldout']:
        p=root/sub;c=json.loads((p/'config.json').read_text());meta=c['metadata']
        fixed_run(steps=c['steps'],eta=c['eta'],seeds=sorted({m['seed'] for m in meta}),discounts=sorted({m['discount'] for m in meta}),out_dir=p)
    for sub in ['switch','switch/heldout']:
        p=root/sub;c=json.loads((p/'config.json').read_text())
        switch_run(seeds=c['seeds'],switches=c['switches'],out_dir=p)
    neutral_run(root/'neutral');repair_run(root/'repair_theory')
    print('All exact training and analytical controls recomputed. Run build_deep_pd_notebook.py next.')


if __name__=='__main__':
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[0]});run_all()
