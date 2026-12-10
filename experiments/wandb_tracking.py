"""Weights & Biases integration for the multi-agent regret experiments.

Usage — wrap any train() call:

    from experiments.wandb_tracking import wandb_train

    # Drop-in replacement for core.train(); logs everything to W&B automatically.
    run = wandb_train(path, mode='coordination', seed=0)

    # Or with extra W&B tags / notes:
    run = wandb_train(path, mode='zero_sum', seed=3,
                      wandb_tags=['ablation', 'freeze-p2'],
                      wandb_notes='Testing freeze from step 250')

First-time setup:
    wandb login          # paste your API key once; it's saved in ~/.netrc

The W&B project name defaults to "multi-agent-regret" and can be changed with
the WANDB_PROJECT environment variable.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import wandb

from experiments import core


WANDB_PROJECT = os.environ.get('WANDB_PROJECT', 'multi-agent-regret')


def wandb_train(path, *, wandb_tags=None, wandb_notes=None, wandb_name=None, **train_kwargs):
    """Run core.train() and log the full config + metric curves to W&B.

    All keyword arguments except the wandb_* ones are forwarded to core.train().
    If the run is already cached on disk, its metrics are uploaded retroactively
    (useful for logging older runs you've already computed).

    Returns the same core.Run object that core.train() returns.
    """
    # ----- resolve defaults so they match what core.train() would use -----
    T = core.PARAMS['training']
    mode         = train_kwargs.get('mode', 'coordination')
    seed         = train_kwargs.get('seed', 0)
    architecture = train_kwargs.get('architecture', 'mlp')
    steps        = train_kwargs.get('steps') or T['steps']
    eta          = train_kwargs.get('eta')   or T['learning_rate']

    config = {
        # training
        'mode': mode,
        'seed': seed,
        'architecture': architecture,
        'steps': steps,
        'learning_rate': eta,
        'freeze': train_kwargs.get('freeze'),
        # network
        'hidden_widths': core.PARAMS['network']['hidden_widths'],
        'activation': core.PARAMS['network']['activation'],
        # numerics
        **core.PARAMS['numerics'],
        # game
        **{f'game_{k}': v for k, v in core.PARAMS['games']['B'].items()
           if k not in ('payoffs',)},
    }

    run_name = wandb_name or f'{mode}_s{seed}_{architecture}'

    wb_run = wandb.init(
        project=WANDB_PROJECT,
        name=run_name,
        config=config,
        tags=wandb_tags or [],
        notes=wandb_notes,
        reinit=True,
    )

    try:
        # ---- run (or load from cache) ----
        result = core.train(path, **train_kwargs)

        # ---- log every measured step ----
        for _, row in result.metrics.iterrows():
            step = int(row['step'])
            wandb.log({col: row[col] for col in result.metrics.columns if col != 'step'},
                      step=step)

        # ---- log final summary scalars ----
        final = result.metrics.iloc[-1]
        wandb.summary['final_max_regret'] = float(final['max_regret'])
        wandb.summary['final_nashconv']   = float(final['nashconv'])
        wandb.summary['final_same_goal']  = float(final['same_goal'])
        wandb.summary['final_J1']         = float(final['J1'])
        wandb.summary['final_J2']         = float(final['J2'])

        # ---- upload the config.json and metrics.csv as artifacts ----
        artifact = wandb.Artifact(
            name=f'run-{mode}-s{seed}-{architecture}',
            type='training-run',
            description=f'{mode} seed={seed} {architecture} {steps} steps',
        )
        run_path = Path(path)
        if (run_path / 'config.json').exists():
            artifact.add_file(str(run_path / 'config.json'))
        if (run_path / 'metrics.csv').exists():
            artifact.add_file(str(run_path / 'metrics.csv'))
        wb_run.log_artifact(artifact)

    finally:
        wb_run.finish()

    return result


def log_existing_runs(base_dir, modes=('coordination', 'zero_sum', 'general_sum')):
    """Retroactively upload every cached run under base_dir to W&B.

    Useful for bulk-importing results you've already computed:
        from experiments.wandb_tracking import log_existing_runs
        log_existing_runs('experiments/results')
    """
    base = Path(base_dir)
    for runs_dir in sorted(base.rglob('runs')):
        for run_dir in sorted(runs_dir.iterdir()):
            if not (run_dir / 'metrics.csv').exists():
                continue
            run = core.load_run(run_dir)
            cfg = run.config
            print(f'Uploading {run_dir.name} ...')
            wandb_train(
                run_dir,
                mode=cfg['mode'],
                seed=cfg['seed'],
                architecture=cfg['architecture'],
                steps=cfg['steps'],
                eta=cfg['eta'],
                freeze=cfg.get('freeze'),
                init_note=cfg.get('init', 'seeded'),
                measure_every=cfg.get('measure_every'),
                checkpoint_every=cfg.get('checkpoint_every'),
                start_step=cfg.get('start_step', 0),
                wandb_tags=['retroactive'],
            )
    print('Done.')
