#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=outputs/slurm-%j.out
...
source .venv/bin/activate
python -m src.train --config "$CONFIG"