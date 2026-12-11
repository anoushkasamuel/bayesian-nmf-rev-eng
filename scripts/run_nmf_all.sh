#!/bin/bash
# NMF on all 6,204 images per subject (shared + unique) at K=20, which BIC chose for every subject.
# Resumable: rerun it after an interruption and finished runs are skipped.
# Per-run files go to results_all/runs/ and are deleted once that subject's consensus is saved.
# Runs 2 subjects at a time (NMF_JOBS=2): this server allows 8 GB of memory per user, and 4 at once ran out.
cd "$(dirname "$0")/.." || exit 1   # work from the repository's top folder
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
K=20; D=./ventral_visual_data_all; R=./results_all; L=logs_all
mkdir -p $R/runs $R/consensus_nmf $R/brain_maps_k$K $L
run_subject() {
  s=$1; ss=$(printf %02d $s)
  if [ ! -f $R/consensus_nmf/subj${ss}_ncomp_${K}_nruns50.npy ]; then
    python src/nmf/run_nmf.py --subj $s --n_comps $K --data_dir $D --save_dir $R/runs --float32 >> $L/subj${s}_k${K}_nmf.log 2>&1 || { echo "FAILED nmf subj$s"; return 1; }
    python src/nmf/get_consensus.py --subj $s --n_comps $K --load_dir $R/runs --save_dir $R/consensus_nmf > $L/subj${s}_k${K}_consensus.log 2>&1 || { echo "FAILED consensus subj$s"; return 1; }
    rm -f $R/runs/subj${s}_ncomp_${K}_run*.npy
  fi
  if [ ! -f $R/brain_maps_k$K/subj${ss}_voxel_weights.npy ]; then
    tmp=$R/runs/bm_subj$s; mkdir -p $tmp
    python src/nmf/brain_maps.py --subj $s --n_comps $K --data_dir $D/ --consensus $R/consensus_nmf/subj${ss}_ncomp_${K}_nruns50.npy --save_dir $tmp/ > $L/subj${s}_k${K}_brainmaps.log 2>&1 || { echo "FAILED weights subj$s"; return 1; }
    cp $tmp/subj${ss}_voxel_weights.npy $R/brain_maps_k$K/ && rm -rf $tmp
  fi
  echo "[$(date +%H:%M)] subj$s done"
}
export -f run_subject; export K D R L
echo "[$(date +%H:%M)] start"
printf "%s\n" 1 3 5 6 7 | xargs -P ${NMF_JOBS:-2} -I{} bash -c 'run_subject {}'
echo "[$(date +%H:%M)] all done"; ls $R/consensus_nmf $R/brain_maps_k$K; du -sh $R
