#!/bin/bash
# Subject 1, laiongeneral mask (ventral + lateral + dorsal + early visual cortex, 11,527 reliable voxels), all 6,204 images.
# 1. data (built if missing), 2. quick BIC at K = 15, 20, 25, 30, 3. 50 runs + consensus at K (default 20; K=30 bash scripts/run_general_subj1.sh for 30), 4. weights + CSV.
# Resumable and one job at a time (8 GB memory limit per user).
cd "$(dirname "$0")/.." || exit 1   # work from the repository's top folder
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
S=1; K=${K:-20}; D=./data_general; R=./results_general; L=./logs_general
mkdir -p $D $R/runs $R/bic $R/consensus_nmf $R/brain_maps_k$K $L
echo "[$(date +%H:%M)] start"

if [ ! -f $D/subj$S.npy ]; then
  python src/nmf/prepare_data.py --subj $S --roi laiongeneral --images all --max_reps 4 --save_dir $D > $L/subj${S}_prepare.log 2>&1 || { echo "FAILED prepare"; exit 1; }
fi
python -c "import numpy as np; print('data', np.load('$D/subj$S.npy', mmap_mode='r').shape)"

echo "[$(date +%H:%M)] bic"
for k in 15 20 25 30; do
  python src/nmf/bic_nmf.py --subj $S --n_comps $k --run 0 --data_dir $D --runs_dir $R/runs --save_dir $R/bic >> $L/bic.log 2>&1 || echo "FAILED bic k$k"
done
python src/nmf/bic_nmf.py --summarize --save_dir $R/bic > $L/bic_summary.txt 2>&1; cat $L/bic_summary.txt

echo "[$(date +%H:%M)] nmf"
if [ ! -f $R/consensus_nmf/subj01_ncomp_${K}_nruns50.npy ]; then
  python src/nmf/run_nmf.py --subj $S --n_comps $K --data_dir $D --save_dir $R/runs --float32 >> $L/nmf.log 2>&1 || { echo "FAILED nmf"; exit 1; }
  python src/nmf/get_consensus.py --subj $S --n_comps $K --load_dir $R/runs --save_dir $R/consensus_nmf > $L/consensus.log 2>&1 || { echo "FAILED consensus"; exit 1; }
  rm -f $R/runs/subj${S}_ncomp_${K}_run*.npy
fi
tail -2 $L/consensus.log

echo "[$(date +%H:%M)] weights"
if [ ! -f $R/brain_maps_k$K/subj01_voxel_weights.npy ]; then
  mkdir -p $R/runs/bm
  python src/nmf/brain_maps.py --subj $S --n_comps $K --data_dir $D/ --consensus $R/consensus_nmf/subj01_ncomp_${K}_nruns50.npy --save_dir $R/runs/bm/ > $L/brain_maps.log 2>&1 || { echo "FAILED weights"; exit 1; }
  cp $R/runs/bm/subj01_voxel_weights.npy $R/brain_maps_k$K/ && rm -rf $R/runs/bm
fi
python src/nmf/export_results.py --subj $S --k $K --data_dir $D --results_dir $R
echo "[$(date +%H:%M)] done"; du -sh $R
