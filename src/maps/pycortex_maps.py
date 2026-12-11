import argparse
import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import cortex
from cortex import formats, freesurfer
import surface_maps
from surface_maps import project_to_surface, import_subject

### pycortex flatmaps of component pairs with a 2D (bivariate) colormap.
### First component of a pair runs along the colormap's x axis (blue), second along y (orange); both strong = white.
### Analysed cortex below threshold gets a faint white wash; plain grey cortex was not analysed.
### Run with the pycortex venv (set it up once with: bash scripts/setup_pycortex.sh 1); run from the repository's top folder:
###   main NMF, food/utensil/tool/face pairs:   ~/.venvs/pycortex/bin/python src/maps/pycortex_maps.py --subj 1
###   recursive NMF, any two sub-components:     ~/.venvs/pycortex/bin/python src/maps/pycortex_maps.py --recursive results_recursive/subj01_food_voxel_weights.csv --pairs s1:s2 s1:s3
surface_maps.cortex, surface_maps.formats, surface_maps.freesurfer = cortex, formats, freesurfer  # import_subject uses these
CMAP = 'PU_BuOr_covar'
PAIRS = [('food', 'utensil'), ('food', 'handheld_tool'), ('face', 'handheld_tool')]
NAMES = {'food': 'Food', 'utensil': 'Utensil', 'handheld_tool': 'Handheld tool', 'face': 'Face'}
z = lambda a: (a - a.mean(0)) / a.std(0)
u8 = lambda x: np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)   # uint8, so pycortex does not rescale each colour channel


def best(P, y, use=None):
    use = ~np.isnan(y) if use is None else use & ~np.isnan(y)
    return int((z(P[use]).T @ z(y[use])).argmax())


def pick_components(P, names):
    lab = pd.read_csv('./labels/all_image_labels.csv').set_index('image_name').loc[names]
    face = pd.read_csv('./labels/shared_image_labels (1).csv').set_index('image_name')['human-face'].reindex(names).values.astype(float)
    return {'food': best(P, lab.food.values.astype(float), lab.utensil.values == 0),        # food, judged on images without utensils
            'utensil': best(P, lab.utensil.values.astype(float), lab.food.values == 0),     # utensil, judged on images without food
            'handheld_tool': best(P, lab.handheld_tool.values.astype(float)),
            'face': best(P, face)}


def colormap():
    return np.asarray(Image.open(os.path.join(cortex.options.config.get('webgl', 'colormaps'), CMAP + '.png')).convert('RGB')) / 255.


def bivariate_rgba(a, b, threshold, has, cm):
    ### a, b in [0, 1] (share of each component's 99th percentile), looked up in the 2D colormap
    n = cm.shape[0] - 1
    rgb = cm[n - np.rint(np.clip(b, 0, 1) * n).astype(int), np.rint(np.clip(a, 0, 1) * n).astype(int)]
    strength = np.maximum(a, b)
    alpha = np.clip((strength - threshold) / (1 - threshold), 0, 1) * (strength >= threshold)
    faint = has & (alpha < 0.25)
    rgb[faint] = 1.0
    alpha[faint] = np.maximum(alpha[faint], 0.25)
    return rgb, alpha


def render(sub, rgb, alpha):
    ### One pycortex flatmap as an image array
    vx = cortex.VertexRGB(u8(rgb[:, 0]), u8(rgb[:, 1]), u8(rgb[:, 2]), sub, alpha=u8(alpha))
    f = cortex.quickflat.make_figure(vx, with_curvature=True, with_rois=False, with_labels=False, with_colorbar=False,
                                     with_sulci=False, with_borders=False, nanmean=True, height=1600)
    f.canvas.draw()
    img = np.asarray(f.canvas.buffer_rgba())[..., :3].copy()
    plt.close(f)
    return img


def zoom_box(img, base):
    ### Bounding box of pixels that differ from the bare flatmap, with a margin for context
    ys, xs = np.nonzero(np.abs(img.astype(int) - base.astype(int)).sum(2) > 30)
    h, w = img.shape[:2]
    my, mx = int(0.06 * h), int(0.05 * w)
    return max(ys.min() - my, 0), min(ys.max() + my, h), max(xs.min() - mx, 0), min(xs.max() + mx, w)


def legend(ax, cm, x_name, y_name, threshold):
    ### The 2D colormap, faded towards the low corner exactly as the map is
    g = np.linspace(0, 1, cm.shape[0])
    A, B = np.meshgrid(g, g[::-1])
    alpha = np.clip((np.maximum(A, B) - threshold) / (1 - threshold), 0, 1)[..., None]
    ax.imshow(cm * alpha + 0.75 * (1 - alpha), extent=[0, 100, 0, 100])
    ax.set_xlabel(x_name + ' →', fontsize=9); ax.set_ylabel(y_name + ' →', fontsize=9)
    ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100]); ax.tick_params(labelsize=7)
    ax.set_title('% of 99th-percentile weight', fontsize=8)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='pycortex flatmaps of component pairs with a 2D colormap')
    parser.add_argument('--subj', type=int, nargs='+', default=[1, 3, 5, 6, 7])
    parser.add_argument('--results', default='./results_all/csv', type=str, help='Folder with subjNN_consensus_kK.csv and subjNN_voxel_weights_kK.csv')
    parser.add_argument('--k', default=20, type=int)
    parser.add_argument('--threshold', default=0.3, type=float)
    parser.add_argument('--out', default=None, type=str, help='Default: results_all/pycortex_maps, or results_recursive/pycortex_maps with --recursive')
    parser.add_argument('--main_pairs', nargs='+', default=None, help="Main-NMF pairs to map, e.g. handheld_tool:utensil food:utensil (names: food, utensil, handheld_tool, face). Default: the three standard pairs")
    parser.add_argument('--tag', default='', type=str, help='Added to the output file name, e.g. _tool_vs_utensil')
    parser.add_argument('--recursive', default=None, type=str, help='A recursive_nmf.ipynb voxel-weights CSV (results_recursive/subjNN_<component>_voxel_weights.csv)')
    parser.add_argument('--pairs', nargs='+', default=None, help='With --recursive: column pairs to map, e.g. s1:s2 s1:s3 (default: every pair)')
    args = parser.parse_args()
    if args.recursive:
        ### Recursive mode: map pairs of sub-components from one CSV; the subject comes from the file name
        import itertools, re
        wts = pd.read_csv(args.recursive)
        s = int(re.search(r'subj(\d+)', os.path.basename(args.recursive)).group(1)); sub = 'sub-%02d' % s
        tag = os.path.basename(args.recursive).replace('_voxel_weights.csv', '')
        subs = [c for c in wts.columns if re.fullmatch(r's\d+', c)]
        pairs = [tuple(p.split(':')) for p in args.pairs] if args.pairs else list(itertools.combinations(subs, 2))
        out_dir = args.out or os.path.join(os.path.dirname(args.recursive) or '.', 'pycortex_maps')
        os.makedirs(out_dir, exist_ok=True)
        import_subject(sub, './freesurfer/')
        ref = nib.load('/home/jovyan/shared/laion-fmri/derivatives/rois/%s/laion/%s_space-T1w_res-1pt8_label-laionventral_mask.nii.gz' % (sub, sub))
        need = sorted({c for p in pairs for c in p})
        surf = project_to_surface(wts[need].values, wts[['i', 'j', 'k']].values, ref, './freesurfer/', sub)
        vals = np.vstack([surf['lh'], surf['rh']]); has = np.isfinite(vals).all(1)
        vals = np.nan_to_num(vals) / np.nanpercentile(vals[has], 99, axis=0)
        v = dict(zip(need, vals.T)); cm = colormap()
        base = render(sub, np.zeros((len(has), 3)), np.zeros(len(has)))
        for xa, ya in pairs:
            rgb, alpha = bivariate_rgba(v[xa], v[ya], args.threshold, has, cm)
            img = render(sub, rgb, alpha); y0, y1, x0, x1 = zoom_box(img, base)
            fig = plt.figure(figsize=(17, 4.6), dpi=150, facecolor='white')
            ax = fig.add_axes([0.0, 0.02, 0.36, 0.86]); ax.imshow(img); ax.axis('off')
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='k', lw=1))
            ax.set_title('Whole cortex, flattened (left hemisphere left); box = enlarged', fontsize=9)
            zx = fig.add_axes([0.37, 0.02, 0.47, 0.86]); zx.imshow(img[y0:y1, x0:x1]); zx.axis('off')
            zx.set_title('%s: sub-component %s (blue) \u00d7 %s (orange)' % (tag, xa, ya), fontsize=12)
            legend(fig.add_axes([0.875, 0.25, 0.1, 0.5]), cm, xa, ya, args.threshold)
            out = '%s/%s_%s_x_%s.png' % (out_dir, tag, xa, ya)
            fig.savefig(out, facecolor='white'); plt.close(fig); print('saved', out, flush=True)
        raise SystemExit
    args.out = args.out or './results_all/pycortex_maps'
    if args.main_pairs:
        PAIRS = [tuple(p.split(':')) for p in args.main_pairs]
        assert all(a in NAMES and b in NAMES for a, b in PAIRS), 'pair names must be among %s' % list(NAMES)
    os.makedirs(args.out, exist_ok=True)
    cm = colormap()
    rows = []
    for s in args.subj:
        sub, ss = 'sub-%02d' % s, '%02d' % s
        import_subject(sub, './freesurfer/')
        cons = pd.read_csv('%s/subj%s_consensus_k%d.csv' % (args.results, ss, args.k))
        wts = pd.read_csv('%s/subj%s_voxel_weights_k%d.csv' % (args.results, ss, args.k))
        cols = [c for c in cons.columns if c[0] == 'c' and c[1:].isdigit()]
        comps = pick_components(cons[cols].values, cons.image_name)
        ref = nib.load('/home/jovyan/shared/laion-fmri/derivatives/rois/%s/laion/%s_space-T1w_res-1pt8_label-laionventral_mask.nii.gz' % (sub, sub))
        surf = project_to_surface(wts[[cols[comps[k]] for k in NAMES]].values, wts[['i', 'j', 'k']].values, ref, './freesurfer/', sub)
        vals = np.vstack([surf['lh'], surf['rh']])          # pycortex order: left hemisphere, then right
        has = np.isfinite(vals).all(1)
        vals = np.nan_to_num(vals) / np.nanpercentile(vals[has], 99, axis=0)
        v = dict(zip(NAMES, vals.T))
        rows.append({'subj': s, **{k: cols[i] for k, i in comps.items()}})

        none = np.zeros((len(has), 3))
        base = render(sub, none, np.zeros(len(has)))
        fig = plt.figure(figsize=(17, 4.4 * len(PAIRS)), dpi=150, facecolor='white')
        for p, (xa, ya) in enumerate(PAIRS):
            rgb, alpha = bivariate_rgba(v[xa], v[ya], args.threshold, has, cm)
            img = render(sub, rgb, alpha)
            y0, y1, x0, x1 = zoom_box(img, base)
            top = 1 - (p + 1) / len(PAIRS)
            ax = fig.add_axes([0.0, top + 0.02 / len(PAIRS), 0.36, 0.86 / len(PAIRS)])
            ax.imshow(img); ax.axis('off')
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='k', lw=1))
            ax.set_title('Whole cortex, flattened (left hemisphere left); box = enlarged', fontsize=9)
            zx = fig.add_axes([0.37, top + 0.02 / len(PAIRS), 0.47, 0.86 / len(PAIRS)])
            zx.imshow(img[y0:y1, x0:x1]); zx.axis('off')
            same = ' (same component)' if comps[xa] == comps[ya] else ''
            zx.set_title('%s: %s %s (blue) × %s %s (orange)%s' % (sub, NAMES[xa], cols[comps[xa]], NAMES[ya], cols[comps[ya]], same), fontsize=12)
            legend(fig.add_axes([0.875, top + 0.28 / len(PAIRS), 0.1, 0.5 / len(PAIRS)]), cm, NAMES[xa], NAMES[ya], args.threshold)
        fig.text(0.01, 0.003, 'pycortex flatmaps, K=%d. Coloured where a component reaches %d%% of its 99th-percentile weight; white = both strong. '
                 'Faint white wash = analysed but below threshold; plain grey = not analysed.' % (args.k, 100 * args.threshold), fontsize=9)
        out = '%s/subj%s_pycortex_bivariate_k%d%s.png' % (args.out, ss, args.k, args.tag)
        fig.savefig(out, facecolor='white')
        plt.close(fig)
        print('saved', out, flush=True)
    pd.DataFrame(rows).to_csv('%s/components_k%d.csv' % (args.out, args.k), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
