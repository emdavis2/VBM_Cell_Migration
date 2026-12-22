
#!/bin/bash

#SBATCH --job-name=cell_grid
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=01:00:00

#SBATCH --array=0-242%50

#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err

# Activate Python environment here
conda activate vbm_model

python run_one_combo.py
