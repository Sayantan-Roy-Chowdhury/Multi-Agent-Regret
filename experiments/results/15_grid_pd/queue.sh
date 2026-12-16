#!/bin/bash
# Runs the remaining notebook-15/16 sweeps one after another on the 4 efficiency cores (CPUs 12-15).
cd "$(dirname "$0")/../.."
while pgrep -f "run_grid_pd.py (layout|prior_scan|sphere)" > /dev/null; do sleep 60; done
for kind in escape cones map_control conditional; do
  taskset -c 12-15 python3 run_grid_pd.py $kind discovery > results/15_grid_pd/sweep_${kind}.log 2>&1
done
