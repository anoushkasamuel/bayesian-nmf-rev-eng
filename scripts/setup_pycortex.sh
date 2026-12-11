#!/bin/bash
# One-time setup for pycortex maps:   bash scripts/setup_pycortex.sh 1 3 5 6 7   (the subjects you want to map)
#   1. a Python environment with pycortex in ~/.venvs/pycortex  (~125 MB)
#   2. each subject's FreeSurfer surfaces from the public LAION-fMRI bucket into ./freesurfer/  (~80 MB per subject)
# Safe to rerun: anything already there is skipped.
set -e
cd "$(dirname "$0")/.."   # work from the repository's top folder
[ $# -gt 0 ] || { echo "usage: bash scripts/setup_pycortex.sh SUBJECT [SUBJECT ...]   e.g. bash scripts/setup_pycortex.sh 1"; exit 1; }
V=$HOME/.venvs/pycortex
if ! $V/bin/python -c "import cortex" 2>/dev/null; then
  echo "Installing pycortex into $V ..."
  rm -rf $V
  python -m venv --system-site-packages $V
  $V/bin/python -m pip install --quiet pycortex
fi
$V/bin/python -c "import cortex; print('pycortex', cortex.__version__, 'ready')" 2>/dev/null

URL=https://laion-fmri.s3.us-west-2.amazonaws.com/derivatives/freesurfer
FILES="mri/T1.mgz mri/aseg.mgz mri/brainmask.mgz"
for h in lh rh; do for f in white pial inflated curv sulc thickness cortex.patch.flat; do FILES="$FILES surf/$h.$f"; done; done
for s in "$@"; do
  sub=sub-$(printf %02d $s)
  for f in $FILES; do
    out=freesurfer/$sub/$f
    [ -s $out ] && continue
    mkdir -p $(dirname $out)
    curl -sf --retry 3 -o $out.part $URL/$sub/$f && mv $out.part $out || { echo "FAILED to download $sub/$f"; exit 1; }
  done
  echo "$sub surfaces ready ($(du -sh freesurfer/$sub | cut -f1))"
done
echo "Done. Make maps with:  $V/bin/python src/maps/pycortex_maps.py --help"
