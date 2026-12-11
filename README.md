# Food, utensils and tools in ventral visual cortex (LAION-fMRI)

We replicate Khosla et al. (2022): Bayesian NMF splits each subject's ventral visual cortex into components (faces, places, food and so on).
Then we ask whether the food component also responds to utensils and handheld tools.

- **Main NMF:** 5 subjects (1, 3, 5, 6, 7), all 6,204 images each subject saw (1,492 shared + 4,712 unique), 20 components.
- **Recursive NMF:** take one component (food, utensil or tool), keep the voxels where it dominates, and run NMF again on just those voxels to look for parts inside it.

Everything runs on the course JupyterHub, which already has the dataset at `/home/jovyan/shared/`.

---

## Quick start: recursive NMF

1. **Get the code.** Open a terminal on JupyterHub (*File → New → Terminal*) and run:
   ```
   git clone https://github.com/anoushkasamuel/bayesian-nmf-rev-eng.git
   ```
2. **Open** `bayesian-nmf-rev-eng/notebooks/recursive_nmf.ipynb`.
3. **Edit cell 2:**
   ```python
   SUBJECT = 1             # 1, 3, 5, 6 or 7
   COMPONENT = 'food'      # 'food', 'utensil' or 'handheld_tool'
   MAIN_RUN = 'ventral'    # 'ventral' (all subjects) or 'whole_brain' (subject 1 only)
   ```
   Or skip the notebook and run it from a terminal, in the top folder: `python src/analysis/run_recursive.py 1 handheld_tool whole_brain`.
4. **Run:** *Run → Run All Cells*.
   - The first time for each subject, it builds that subject's data: about **10–30 minutes**, depending on how busy the server is.
   - After that, a run takes **a few minutes**.
5. **Results** are saved in `results_recursive/`:
   - `subjNN_<component>_summary.csv`: what each sub-component responds to.
   - `subjNN_<component>_s1_top_images.png` and so on: each sub-component's top images.
   - `subjNN_<component>_profiles.csv` and `_voxel_weights.csv`: the sub-components themselves.
   - Whole-brain runs add `_wholebrain` to these names.

The last cell of the notebook explains how to read the results.

**Things to try:** each `COMPONENT`, every subject, and `TOP_VOXELS` between 0.1 and 0.5 (smaller keeps only the core of the region).

---

## Brain maps (pycortex flatmaps)

Maps are drawn on each subject's own brain surfaces (not a template), as flattened cortex with a 2D colour legend: blue = first component strong, orange = second, white = both.

1. **One-time setup per subject** (installs pycortex in `~/.venvs/pycortex` and downloads that subject's surfaces, about 80 MB):
   ```
   bash scripts/setup_pycortex.sh 1
   ```
2. **Recursive sub-components against each other:**
   ```
   ~/.venvs/pycortex/bin/python src/maps/pycortex_maps.py --recursive results_recursive/subj01_food_voxel_weights.csv --pairs s1:s2
   ```
   Leave out `--pairs` to map every pair. Maps go to `results_recursive/pycortex_maps/`.
3. **Main components** (food, utensil, handheld_tool, face):
   ```
   ~/.venvs/pycortex/bin/python src/maps/pycortex_maps.py --subj 1 --main_pairs food:utensil handheld_tool:utensil
   ```
   Add `--results results_general/csv --out results_general/pycortex_maps` for the whole-brain run.

---

## Whole-brain run (subject 1)

The main NMF uses only ventral visual cortex. The whole-brain run uses the `laiongeneral` mask (ventral + lateral + dorsal + early visual cortex, 11,527 voxels) for subject 1. That's where a hands-using-objects (tool) component appears in left lateral cortex. Results are in `results_general/csv/`. To rerun or resume it (K = 20, then K = 30):
```
bash scripts/run_general_k20_then_k30.sh
```

---

## Optional: rerun the main NMF yourself

You don't need to: its results are already in `results_all/csv/`. To rerun it for one subject:
```
cd bayesian-nmf-rev-eng
bash scripts/run_pipeline.sh 1
```
- It takes about **1–1.5 hours** per subject (10–30 minutes of data building, then 50 NMF runs).
- Run **one subject at a time**: the server allows 8 GB of memory per user.
- If it stops, run the same command again. It skips the finished steps.

---

## What's in the repository

Run every command from the repository's top folder (`cd bayesian-nmf-rev-eng`).

```
notebooks/        recursive_nmf.ipynb (recursive NMF), utensil_labeling.ipynb (hand labelling)
scripts/          the commands you run: run_pipeline.sh, run_general_*.sh, run_nmf_all.sh, setup_pycortex.sh
src/nmf/          the NMF pipeline: prepare_data, run_nmf, get_consensus, bic_nmf, brain_maps, export_results
src/analysis/     inspect_components, utensil_analysis, run_recursive, make_recursive_notebook
src/labels/       how the labels were made: build_labels, clip_labels, utensil_model, handheld_tool_model, label_components
src/maps/         pycortex_maps, surface_maps (flatmaps with 2D legends)
src/other/        preprocess_laion.py
labels/           all_image_labels.csv; hand_labels/ holds Iris's original label files
results_all/      main (ventral) NMF results for 5 subjects, as CSV
results_general/  whole-brain NMF results for subject 1, as CSV
results_recursive/  recursive NMF results and maps
```

| File or folder | What it is |
|---|---|
| `notebooks/recursive_nmf.ipynb` | Recursive NMF notebook (built by `src/analysis/make_recursive_notebook.py`; edit that file, not the notebook, to change it) |
| `scripts/run_pipeline.sh` | Runs the main NMF for one subject |
| `scripts/run_general_subj1.sh`, `scripts/run_general_k20_then_k30.sh` | Whole-brain NMF for subject 1 |
| `scripts/setup_pycortex.sh` | One-time pycortex install and surface download |
| `src/nmf/prepare_data.py` | Builds a subject's response matrix (images × voxels) from the dataset |
| `src/nmf/run_nmf.py`, `src/nmf/get_consensus.py` | Bayesian NMF runs, and the consensus across runs |
| `src/nmf/bic_nmf.py` | BIC, used to choose the number of components |
| `src/nmf/brain_maps.py`, `src/nmf/export_results.py` | Voxel weights of each component; results as CSV |
| `src/analysis/run_recursive.py` | Runs the recursive notebook from a terminal |
| `src/analysis/inspect_components.py` | Top-image sheet and tool scores for every component |
| `src/analysis/utensil_analysis.py` | Tests of the food component's response to food with and without utensils |
| `src/maps/pycortex_maps.py` | pycortex flatmaps with 2D legends |
| `src/labels/` | CLIP scores, classifiers and label building |
| `labels/all_image_labels.csv` | Food, utensil and handheld-tool labels for all 25,052 images (see below) |
| `results_all/csv/`, `results_general/csv/` | NMF results: `subjNN_consensus_kK.csv` (images × components) and `subjNN_voxel_weights_kK.csv` (voxels × components) |
| `requirements.txt` | Python packages; the notebook installs them in its first cell |

Not in git, because they are too big: each subject's data (`ventral_visual_data_all/`, `data_general/`, built automatically), the FreeSurfer surfaces (downloaded by `scripts/setup_pycortex.sh`) and the dataset itself.

### Labels (`labels/all_image_labels.csv`)

One row per image. Always match rows by `image_name`, never by row order.

| Column | Meaning |
|---|---|
| `food`, `utensil`, `handheld_tool` | 1 = yes, 0 = no |
| `food_source`, `utensil_source`, `handheld_tool_source` | Where the label came from: `hand` (a person checked it), `clip` (CLIP image model) or `model` (classifier trained on our hand labels) |
| `p_food`, `p_utensil`, `p_handheld_tool` | Probabilities, where available |

- **Food:** CLIP, checked against 600 hand-labelled images (90% precision, 97% recall), plus hand labels where we have them.
- **Utensils** (forks, spoons, knives, chopsticks): hand labels for every image a person looked at. Images the utensil model scored too low to check count as no.
- **Handheld tools** (anything held and used as a tool, utensils included): a classifier trained on 600 hand-labelled images, plus those hand labels.
