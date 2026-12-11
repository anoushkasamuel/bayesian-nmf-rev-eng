#!/bin/bash
# Subject 1 laiongeneral: finish K=20, then K=30 (BIC's choice). Resumable: rerun after any interruption.
cd "$(dirname "$0")/.." || exit 1   # work from the repository's top folder
K=20 bash scripts/run_general_subj1.sh && K=30 bash scripts/run_general_subj1.sh
