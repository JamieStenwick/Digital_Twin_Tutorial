#!/bin/bash

#Email Notification
#SBATCH --mail-type=END,FAIL,REQUEUE
#SBATCH --mail-user=your_netID@uw.edu

#SBATCH -J Lennard_Jones
#SBATCH -A your_account
#SBATCH -p your_partition
#SBATCH -G 1
#SBATCH --mem=64G
#SBATCH -t 10:00:00
#SBATCH -o yourOutDirectory/yourOutFilename.%j.out

# Load necessary Hyak modules, Example for hoomd 2.x
module load cuda/11.8.0
module load ssmc/miniconda/3.9
module load cmake/3.20.0
module load gcc/10.2.0

# Load hoomd by activating the python virtual environment in which HOOMD was built.
source /gscratch/your/HOOMD/environment/path
python -m pip install gsd

# Add the amgx libraries to the file path.
export necessary/library/paths

# Run simulation
N=$1
PHI=$2
TIME_STEPS=$3
DT=$4
EPSILON=$5
SIGMA=$6

python Lennard_Jones_simulation.py $N $PHI $TIME_STEPS $DT $EPSILON $SIGMA
