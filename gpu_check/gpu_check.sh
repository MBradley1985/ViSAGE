#!/bin/bash
#SBATCH --job-name=visage-gpu-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:15:00
#SBATCH --output=gpu-check_%j.log
#SBATCH --gres=gpu:1

# Made by ViSAGE (visage-hpc.sh): GPU photometry check: 153,716 micro-Uchuu galaxies on CPU and GPU, the same?
set -euo pipefail
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
unset DISPLAY
echo "== $(date) on $(hostname): gpu-check"
# Run from this folder: sbatch gpu_check.sh
cd "${SLURM_SUBMIT_DIR:-.}"
usage() {
  local u
  u=$(ps -u "$USER" -o rss=,pcpu= | awk '{m+=$1; c+=$2} END {printf "%.1f GB memory, %.0f%% CPU", m/1048576, c}')
  if [ -n "${JOBFS:-}" ]; then u="$u, scratch $(du -sh "$JOBFS" 2>/dev/null | cut -f1)"; fi
  echo "== $(date +%H:%M:%S) usage: $u"
}
( while sleep 3600; do usage; done ) &
_usage=$!
trap 'kill "$_usage" 2>/dev/null; usage' EXIT
type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1
set +u
module purge >/dev/null 2>&1 || true
module load gcc/14.2.0 python/3.13.1 cuda/12.6.0
set -u
source /fred/oz004/mbradley/visage-env/bin/activate
export VISAGE_CACHE="$(python -c 'import visage, os; print(os.path.dirname(os.path.dirname(visage.__file__)))')/photometry_tables"
export VISAGE_GPU=1
echo "tables: $VISAGE_CACHE"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import cupy; print('CuPy', cupy.__version__, 'devices:', cupy.cuda.runtime.getDeviceCount())"
python -m visage.sed.photometry --input gpu_check_input.h5 --bands kids_u,kids_g,kids_r,kids_i,sdss_u,sdss_g,sdss_r,sdss_i,sdss_z,galex_fuv,galex_nuv --frame both --dust-model charlot_fall --dust-emission --alist Uchuu100_scalefactor.txt --check-gpu 153716
echo "== $(date): done"
