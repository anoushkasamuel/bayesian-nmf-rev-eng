### Builds notebooks/recursive_nmf.ipynb. Edit this file, not the notebook, then run from the repository's top folder:
###   python src/analysis/make_recursive_notebook.py
import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []
cells.append(md("""# Recursive NMF: split one component into sub-components

The main NMF splits each subject's ventral visual cortex into 20 components (food, faces, places and so on).
This notebook takes **one** of them, keeps only the voxels where that component dominates, and runs NMF again on just those voxels.
The question: does the food region contain separate parts, for example one that also responds to utensils or tools?

**How to run**
1. Set `SUBJECT` and `COMPONENT` in cell 2.
2. *Run → Run All Cells*.

The first time for a subject it builds that subject's data (about 10–30 minutes). After that a run takes a few minutes.
Results are saved in `results_recursive/`."""))
cells.append(code("""# 1. Install what this notebook needs (does nothing if already installed)
%pip install --quiet -r ../requirements.txt"""))
cells.append(code("""# 2. Settings: the only cell you need to edit
SUBJECT = 1             # 1, 3, 5, 6 or 7
COMPONENT = 'food'      # 'food', 'utensil' or 'handheld_tool': which main-NMF component to split
TOP_VOXELS = 0.25       # share of voxels to keep: those where this component makes up the largest part of the response
K_SUB = 'bic'           # number of sub-components: 'bic' picks it automatically, or set a number such as 3
BIC_RANGE = range(2, 13) # numbers of sub-components BIC tries
N_RUNS = 20             # NMF runs combined into the final sub-components
K_MAIN = 20             # components in the main NMF (20; or 30 for 'whole_brain' once that run is done)
MAIN_RUN = 'ventral'    # which main NMF to split: 'ventral' (ventral visual cortex, all 5 subjects) or
                        # 'whole_brain' (ventral + lateral + dorsal visual cortex; subject 1 only)"""))
cells.append(code("""# 3. Load the data, the main NMF results and the labels
import os, sys, io, subprocess
import numpy as np, pandas as pd, matplotlib.pyplot as plt, h5py
from PIL import Image
from scipy.optimize import nnls
### Work from the repository's top folder, wherever the notebook was opened from
ROOT = os.path.abspath('.')
while not os.path.exists(os.path.join(ROOT, 'labels', 'all_image_labels.csv')) and os.path.dirname(ROOT) != ROOT:
    ROOT = os.path.dirname(ROOT)
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src', 'nmf'))
import bic_nmf
from get_consensus import consensus

assert MAIN_RUN in ('ventral', 'whole_brain'), "MAIN_RUN must be 'ventral' or 'whole_brain'"
DATA_DIR, RESULTS, ROI = {'ventral': ('./ventral_visual_data_all', './results_all/csv', 'laionventral'),
                          'whole_brain': ('./data_general', './results_general/csv', 'laiongeneral')}[MAIN_RUN]
OUT = './results_recursive'
STIMULI = '/home/jovyan/shared/stimuli/task-images_stimuli.h5'
METADATA = '/home/jovyan/shared/stimuli/task-images_metadata.csv'
os.makedirs(OUT, exist_ok=True)
ss = '%02d' % SUBJECT
assert COMPONENT in ('food', 'utensil', 'handheld_tool'), "COMPONENT must be 'food', 'utensil' or 'handheld_tool'"
tag = 'subj%s_%s%s' % (ss, COMPONENT, '_wholebrain' if MAIN_RUN == 'whole_brain' else '')   # start of every output file name

if not os.path.exists('%s/subj%d.npy' % (DATA_DIR, SUBJECT)):
    print('Building the response matrix for subject %d (about 10-30 minutes, only the first time)...' % SUBJECT, flush=True)
    subprocess.run([sys.executable, 'src/nmf/prepare_data.py', '--subj', str(SUBJECT), '--roi', ROI, '--images', 'all', '--max_reps', '4',
                    '--save_dir', DATA_DIR], check=True, stdout=subprocess.DEVNULL)
data = np.load('%s/subj%d.npy' % (DATA_DIR, SUBJECT))
names = pd.read_csv('%s/subj%d_images.csv' % (DATA_DIR, SUBJECT)).image_name
vox = np.load('%s/subj%d_voxels.npy' % (DATA_DIR, SUBJECT))

f = '%s/subj%s_consensus_k%d.csv' % (RESULTS, ss, K_MAIN)
assert os.path.exists(f), 'No %s main NMF results for subject %d at K=%d (%s)' % (MAIN_RUN, SUBJECT, K_MAIN, f)
cons = pd.read_csv(f)
wts = pd.read_csv('%s/subj%s_voxel_weights_k%d.csv' % (RESULTS, ss, K_MAIN))
assert (cons.image_name.values == names.values).all(), 'the data and the main NMF results list different images'
assert (wts[['i', 'j', 'k']].values == vox).all(), 'the data and the main NMF results use different voxels'
comp_cols = [c for c in cons.columns if c[0] == 'c' and c[1:].isdigit()]
P, W = cons[comp_cols].values, wts[comp_cols].values
labels = pd.read_csv('./labels/all_image_labels.csv').set_index('image_name').loc[names]
print('Subject %d: %d images x %d voxels; main NMF has %d components' % (SUBJECT, *data.shape, len(comp_cols)))
print('Images labelled food %d, utensil %d, handheld tool %d' % tuple(labels[['food', 'utensil', 'handheld_tool']].sum()))

meta = pd.read_csv(METADATA)
row = pd.Series(np.arange(len(meta)), index=meta.image_name)
h5 = h5py.File(STIMULI, 'r')['images']
z = lambda a: (a - a.mean(0)) / a.std(0)

def show_images(img_names, title, path=None, ncol=8):
    nrow = int(np.ceil(len(img_names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.6, nrow * 1.75))
    for ax in np.ravel(axes):
        ax.axis('off')
    for ax, n in zip(np.ravel(axes), img_names):
        ax.imshow(Image.open(io.BytesIO(h5[row[n]].tobytes())).convert('RGB'))
    fig.suptitle(title)
    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=100)
    plt.show()"""))
cells.append(code("""# 4. Find the main-NMF component that best matches the chosen label
y = labels[COMPONENT].values.astype(float)
r = pd.Series(z(P).T @ z(y) / len(y), index=comp_cols).sort_values(ascending=False)
comp = r.index[0]; c = comp_cols.index(comp)
top = np.argsort(-P[:, c])[:50]
print('Best match for %s: component %s (r = %.2f)' % (COMPONENT, comp, r.iloc[0]))
print('%.0f%% of its top 50 images are labelled %s, vs %.1f%% of all images' % (100 * y[top].mean(), COMPONENT, 100 * y.mean()))
print('Next best: ' + ', '.join('%s r = %.2f' % (k, v) for k, v in r.iloc[1:4].items()))
show_images(names.values[top[:24]], 'Subject %d, component %s: its 24 top images' % (SUBJECT, comp),
            '%s/%s_parent_top_images.png' % (OUT, tag))"""))
cells.append(code("""# 5. Keep the voxels where this component makes up the largest share of the response
share = W[:, c] / np.maximum(W.sum(1), 1e-12)
keep = share >= np.quantile(share, 1 - TOP_VOXELS)
sub_data = data[:, keep]
V = (sub_data - sub_data.min(0)).T   # same shift to non-negative values as the main NMF; voxels x images
print('Kept %d of %d voxels (top %.0f%%); in them, %s makes up %.0f%% of the response on average (%.0f%% across all voxels)'
      % (keep.sum(), len(keep), 100 * TOP_VOXELS, comp, 100 * share[keep].mean(), 100 * share.mean()))"""))
cells.append(code("""# 6. Choose the number of sub-components
if K_SUB == 'bic':
    bic = {}
    for k in BIC_RANGE:
        Wk, Hk = bic_nmf.fit(V, k)
        bic[k] = bic_nmf.score(V, Wk, Hk, k)['bic']
        print('  K = %d: BIC %.0f' % (k, bic[k]), flush=True)
    K = min(bic, key=bic.get)
    if K == max(BIC_RANGE):
        print('Note: BIC picked the largest number it tried (%d), so the best number may be higher. '
              'Widen BIC_RANGE, or set K_SUB to a number yourself.' % K)
    plt.figure(figsize=(4, 2.5)); plt.plot(list(bic), list(bic.values()), 'o-'); plt.axvline(K, color='gray', ls='--')
    plt.xlabel('number of sub-components'); plt.ylabel('BIC (lower is better)'); plt.tight_layout(); plt.show()
else:
    K = int(K_SUB)
print('Using %d sub-components' % K)"""))
cells.append(code("""# 7. Run NMF on the kept voxels N_RUNS times and combine the runs (same method as the main NMF)
run_dir = '%s/runs_tmp' % OUT
os.makedirs(run_dir, exist_ok=True)
for r_ in range(N_RUNS):
    Wr, Hr = bic_nmf.fit(V, K)
    np.save('%s/subj%d_ncomp_%d_run%d.npy' % (run_dir, SUBJECT, K, r_), {'data_transformed': Hr.T, 'W': Wr})
    print('run %d of %d' % (r_ + 1, N_RUNS), end='\\r', flush=True)
profiles, _, _ = consensus(SUBJECT, K, run_dir, run_dir, N_RUNS)   # images x sub-components
for f in os.listdir(run_dir):
    os.remove(os.path.join(run_dir, f))
os.rmdir(run_dir)
K = profiles.shape[1]
sub_cols = ['s%d' % (k + 1) for k in range(K)]
### Voxel weights of each sub-component, by non-negative least squares as in brain_maps.py
sub_w = np.array([nnls(profiles, v)[0] for v in V])
pd.DataFrame(profiles, columns=sub_cols).assign(image_name=names.values)[['image_name'] + sub_cols].to_csv('%s/%s_profiles.csv' % (OUT, tag), index=False, float_format='%.6g')
pd.DataFrame(sub_w, columns=sub_cols).assign(i=vox[keep, 0], j=vox[keep, 1], k=vox[keep, 2])[['i', 'j', 'k'] + sub_cols].to_csv('%s/%s_voxel_weights.csv' % (OUT, tag), index=False, float_format='%.6g')
print('\\nSaved %d sub-components to %s/%s_*.csv' % (K, OUT, tag))"""))
cells.append(code("""# 8. What does each sub-component respond to?
S = z(profiles)
rows = []
for k, s in enumerate(sub_cols):
    top50 = np.argsort(-profiles[:, k])[:50]
    row_ = {'sub_component': s, 'r_with_parent_%s' % comp: np.corrcoef(profiles[:, k], P[:, c])[0, 1],
            'share_of_kept_voxels': (sub_w.argmax(1) == k).mean()}
    for lab in ('food', 'utensil', 'handheld_tool'):
        yl = labels[lab].values.astype(float)
        row_['r_' + lab] = S[:, k] @ z(yl) / len(yl)
        row_['top50_%s_pct' % lab] = 100 * yl[top50].mean()
    rows.append(row_)
summary = pd.DataFrame(rows).set_index('sub_component')
summary.to_csv('%s/%s_summary.csv' % (OUT, tag))
print('Base rates in this subject: food %.1f%%, utensil %.1f%%, handheld tool %.1f%%' % tuple(100 * labels[['food', 'utensil', 'handheld_tool']].mean()))
display(summary.round(2))
for k, s in enumerate(sub_cols):
    top = np.argsort(-profiles[:, k])[:16]
    show_images(names.values[top], 'Sub-component %s: its 16 top images' % s, '%s/%s_%s_top_images.png' % (OUT, tag, s))"""))
cells.append(md("""## How to read the results

- **Table** (saved as `results_recursive/subjNN_<component>_summary.csv`, with `_wholebrain` added for the whole-brain run), one row per sub-component:
  - `r_food`, `r_utensil`, `r_handheld_tool`: how well the sub-component's response tracks each label (0 = not at all).
  - `top50_..._pct`: what percentage of its 50 strongest images have that label; compare with the base rates printed above the table.
  - `r_with_parent_...`: how similar it is to the component it was split from.
  - `share_of_kept_voxels`: the share of the kept voxels where this sub-component is the largest.
- **Image grids:** the top images of each sub-component, saved as PNGs in `results_recursive/`.
- **What to look for:** a sub-component whose top images are clearly utensils or tools, with `r_utensil` or `r_handheld_tool` higher than the parent component's, would mean the food region contains a separate utensil or tool part.
- **Try:** each `COMPONENT`, other subjects, and `TOP_VOXELS` of 0.1 to 0.5 (fewer voxels keeps only the core of the region)."""))
nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/recursive_nmf.ipynb')
print('wrote notebooks/recursive_nmf.ipynb')
