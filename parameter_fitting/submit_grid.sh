
#!/bin/bash

#SBATCH --job-name=cell_grid
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=01:00:00

#SBATCH --array=0-242%50

#SBATCH --output=logs/combo_%a.out
#SBATCH --error=logs/combo_%a.err

set -e

# Start in the directory where you submitted the job
cd "$SLURM_SUBMIT_DIR"

python run_one_combo.py
