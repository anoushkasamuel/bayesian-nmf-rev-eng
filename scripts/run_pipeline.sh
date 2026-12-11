#!/bin/bash
# Main NMF for one subject, start to finish:  bash scripts/run_pipeline.sh 1
#   1. build the response matrix (all 6,204 images, ventral visual voxels)   ~10-30 min
#   2. 50 Bayesian NMF runs at K=20 + consensus                               ~1 hour
#   3. voxel weights, and CSV copies of the results for git
# Safe to rerun: finished steps and runs are skipped.
# One subject at a time is safest: the course server allows 8 GB of memory per user.
set -e
cd "$(dirname "$0")/.."   # work from the repository's top folder
S=${1:?usage: bash scripts/run_pipeline.sh SUBJECT   (1, 3, 5, 6 or 7)}
SS=$(printf %02d $S); K=20
D=./ventral_visual_data_all; R=./results_all; L=./logs_all
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
mkdir -p $D $R/runs $R/consensus_nmf $R/brain_maps_k$K $L

if [ ! -f $D/subj$S.npy ]; then
  echo "[$(date +%H:%M)] 1/3 building the response matrix for subject $S (about 10-30 min)"
  python src/nmf/prepare_data.py --subj $S --images all --max_reps 4 --save_dir $D > $L/subj${S}_prepare.log
fi
if [ ! -f $R/consensus_nmf/subj${SS}_ncomp_${K}_nruns50.npy ]; then
  echo "[$(date +%H:%M)] 2/3 running 50 NMF runs (about 1 hour)"
  python src/nmf/run_nmf.py --subj $S --n_comps $K --data_dir $D --save_dir $R/runs --float32 >> $L/subj${S}_k${K}_nmf.log
  python src/nmf/get_consensus.py --subj $S --n_comps $K --load_dir $R/runs --save_dir $R/consensus_nmf > $L/subj${S}_k${K}_consensus.log
  rm -f $R/runs/subj${S}_ncomp_${K}_run*.npy
fi
if [ ! -f $R/brain_maps_k$K/subj${SS}_voxel_weights.npy ]; then
  echo "[$(date +%H:%M)] 3/3 voxel weights"
  mkdir -p $R/runs/bm_subj$S
  python src/nmf/brain_maps.py --subj $S --n_comps $K --data_dir $D/ --consensus $R/consensus_nmf/subj${SS}_ncomp_${K}_nruns50.npy --save_dir $R/runs/bm_subj$S/ > $L/subj${S}_k${K}_brainmaps.log
  cp $R/runs/bm_subj$S/subj${SS}_voxel_weights.npy $R/brain_maps_k$K/ && rm -rf $R/runs/bm_subj$S
fi
python src/nmf/export_results.py --subj $S --k $K --data_dir $D --results_dir $R
echo "[$(date +%H:%M)] done: results in $R/csv/"
