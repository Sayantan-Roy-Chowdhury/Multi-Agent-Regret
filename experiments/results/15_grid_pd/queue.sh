#!/bin/bash
# Runs the remaining notebook-15/16/17 sweeps on the 4 efficiency cores (CPUs 12-15).
cd "$(dirname "$0")/../.."
run() { taskset -c 12-15 python3 run_grid_pd.py $1 discovery > results/15_grid_pd/sweep_$1.log 2>&1; }
while pgrep -f "run_grid_pd.py (cones|escape|layout|prior_scan|sphere|conditional)" > /dev/null; do sleep 60; done
run rep_cones                                   # quick: behaviour cones of the input-bit networks
run representation & run map_control & wait     # the two decisive tests, 2 jobs each
run conditional_eta & run cycle_confirm &       # 3 long jobs ...
run llc_dd                                      # ... alongside the short LLC sweep
run confirm                                     # ... and then the fresh-seed layout runs
wait
