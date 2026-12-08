#!/bin/bash
# Build + validate the CPI image zarr store on ONE node (all cores).
# Plan: docs/plans/2026-12-06-cpi-image-zarr-store.md
#
# Edit the CONFIG block, then:   sbatch slurm/build_cpi_zarr.sbatch
# The job is resumable: if it hits the walltime, just `sbatch` it again.
# Add partition/account lines for your cluster, e.g.  #SBATCH --partition=...  #SBATCH --account=...
#
#SBATCH --job-name=cpi_zarr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=a100
#SBATCH --account=doe
#SBATCH --qos=normal                # max walltime 1 day; no GPU requested
#SBATCH --cpus-per-task=128         # = 64 physical cores (dgx-a100: 2x64 cores, 2 threads/core, Slurm allocates whole cores)
#SBATCH --mem=48G                   # workers are small (~10 MB each); headroom for the key tables
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/cpi_zarr_%j.out   # relative to submit dir: submit from the repo root

set -euo pipefail

# ----------------------------- CONFIG -----------------------------
REPO=${REPO:-$HOME/ICE-T}                                     # checkout of this repo on the cluster
KEYS=${KEYS:-$REPO/data/out/cpi_keys.parquet}                          # from scripts/export_cpi_keys.py
IMG_ROOT=${IMG_ROOT:-/home/vanessa/hulk/cocpit/cpi_data/campaigns}
OUT=${OUT:-$REPO/data/cpi_zarr/cpi_gray256_v1.4.0.zarr}   # build target (gitignored data/; full store is 41.4 GB)
EXTRA_ARGS=${EXTRA_ARGS:-}                                    # e.g. "--trial 20000" for the trial run
# conda/venv with: python>=3.10, numpy, pandas, pyarrow, Pillow, zarr<3, numcodecs, tabulate not needed
set +u                              # conda's activate scripts reference unset variables
source /home/jko/miniforge/etc/profile.d/conda.sh
conda activate cpi-zarr             # /home/jko/miniforge/envs/cpi-zarr (zarr 2.18.7)
set -u
# ------------------------------------------------------------------

export OMP_NUM_THREADS=1            # one thread per worker; codecs must not oversubscribe cores
export PYTHONUNBUFFERED=1
cd "$REPO"

python -c "import PIL, zarr, numcodecs, numpy; print('Pillow', PIL.__version__, '| zarr', zarr.__version__, '| numcodecs', numcodecs.__version__, '| numpy', numpy.__version__)"
mkdir -p "$(dirname "$OUT")"        # parent must exist for df (pipefail) and on a fresh path
nproc; df -h "$(dirname "$OUT")" | tail -1

python scripts/build_cpi_zarr.py \
    --keys "$KEYS" --root "$IMG_ROOT" --out "$OUT" \
    --workers "${SLURM_CPUS_PER_TASK:-$(nproc)}" $EXTRA_ARGS

python scripts/validate_cpi_zarr.py \
    --store "$OUT" --keys "$KEYS" --root "$IMG_ROOT" --no-tiers
