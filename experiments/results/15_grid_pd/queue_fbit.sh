#!/bin/bash
# After the temperature bracket: cones and the prior run of the null-control (far-cell) input bit.
cd "$(dirname "$0")/../.."
while pgrep -f "run_grid_pd.py conditional_bracket" > /dev/null; do sleep 60; done
taskset -c 12-15 python3 run_grid_pd.py rep_cones discovery > results/15_grid_pd/sweep_rep_cones_fbit.log 2>&1
taskset -c 12-15 python3 run_grid_pd.py representation discovery > results/15_grid_pd/sweep_representation_fbit.log 2>&1
