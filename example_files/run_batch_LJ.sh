#!/bin/sh

# Inputs
N=(8000)
PHI=(0.01 0.1) 
TIME_STEPS=(1e6 1e7 5e7)
DT=(1e-4 1e-5)
EPSILON=(4 6)
SIGMA=(1 2 3)

# Run simulations at different params
for N_particle in "${N[@]}"; do
    for phi in "${PHI[@]}"; do
        for time in "${TIME_STEPS[@]}"; do
            for dt in "${DT[@]}"; do
                for eps in "${EPSILON[@]}"; do
                    for sig in "${SIGMA[@]}"; do
                        sbatch --job-name=N${N_particle}_phi${phi}_time${time}_dt${dt}_eps${eps}_sigma${sig} run_LJ.sh $N_particle $phi $time $dt $eps $sig
                    done
                done
            done
        done
    done
done
