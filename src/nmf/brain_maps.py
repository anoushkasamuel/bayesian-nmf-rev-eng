import numpy as np
import nibabel as nib
import os
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import nnls

### Category ROIs drawn as outlines on every map
ROIS = {'FFA1': 'face', 'FFA2': 'face', 'PPA': 'place', 'FBA': 'body', 'VWFA1': 'character', 'VWFA2': 'character', 'vobjects': 'object'}
ROI_COLORS = {'FFA1': '#e8443a', 'FFA2': '#e8443a', 'PPA': '#2f9e44', 'FBA': '#f08c00', 'VWFA1': '#1c7ed6', 'VWFA2': '#1c7ed6', 'vobjects': '#ae3ec9'}



if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Voxel weight maps for consensus NMF components')
    parser.add_argument('--subj', default=1, type=int, help='Subject number')
    parser.add_argument('--n_comps', default=20, type=int, help='Number of consensus components')
    parser.add_argument('--data_dir', default='./ventral_visual_data_shared/', type=str, help='Directory with the response matrix and voxel coordinates')
    parser.add_argument('--consensus', default='./results_shared/consensus_nmf/subj01_ncomp_20_nruns50.npy', type=str, help='Consensus response profiles (images x components)')
    parser.add_argument('--bids_dir', default='/home/jovyan/shared/laion-fmri', type=str, help='LAION-fMRI dataset root')
    parser.add_argument('--save_dir', default='./results_shared/brain_maps/', type=str, help='Directory for NIfTI maps and figures')
    args = parser.parse_args()
    sub = 'sub-%02d' % args.subj
    os.makedirs(args.save_dir, exist_ok=True)

    ### Same non-negative data matrix the NMF was run on (voxels x images)
    data = np.load('%s/subj%d.npy' % (args.data_dir, args.subj))
    V = (data - data.min(0)).T
    vox = np.load('%s/subj%d_voxels.npy' % (args.data_dir, args.subj))
    H = np.load(args.consensus)  # images x components

    ### Voxel weights: non-negative fit of each voxel's responses to the fixed consensus profiles
    W = np.array([nnls(H, v)[0] for v in V])  # voxels x components
    evar = 1 - ((V - W @ H.T) ** 2).sum() / ((V - V.mean()) ** 2).sum()
    print('Explained variance with consensus profiles: %.4f' % evar)
    np.save(os.path.join(args.save_dir, 'subj%02d_voxel_weights.npy' % args.subj), W)

    ### Write one NIfTI per component on the 1.8mm T1w grid
    ref = nib.load('%s/derivatives/rois/%s/laion/%s_space-T1w_res-1pt8_label-laionventral_mask.nii.gz' % (args.bids_dir, sub, sub))
    vols = np.zeros(ref.shape + (args.n_comps,), dtype=np.float32)
    vols[vox[:, 0], vox[:, 1], vox[:, 2]] = W
    for k in range(args.n_comps):
        nib.save(nib.Nifti1Image(vols[..., k], ref.affine), os.path.join(args.save_dir, 'subj%02d_comp%02d_weights.nii.gz' % (args.subj, k + 1)))

    ### Background: mean GLM R^2; outlines: category ROIs
    bg = np.nan_to_num(np.asarray(nib.load('%s/derivatives/glmsingle-tedana/%s/%s_task-images_space-T1w_stat-rsquare_desc-R2mean_statmap.nii.gz' % (args.bids_dir, sub, sub)).dataobj))
    rois = {r: np.asarray(nib.load('%s/derivatives/rois/%s/%s/%s_space-T1w_res-1pt8_label-%s_mask.nii.gz' % (args.bids_dir, sub, d, sub, r)).dataobj) > 0 for r, d in ROIS.items()}

    ### View from below: max over the ventral slab in z. Array axes are L-A-S, so after transposing, anterior is up and the subject's left is on the right
    z0, z1 = vox[:, 2].min(), vox[:, 2].max() + 1
    x0, x1 = vox[:, 0].min() - 6, vox[:, 0].max() + 7
    y0, y1 = vox[:, 1].min() - 6, vox[:, 1].max() + 7
    crop = lambda a: a[x0:x1, y0:y1].T
    bg_proj = crop(bg[:, :, z0:z1].mean(2))
    in_roi = crop((vols[:, :, z0:z1].sum(3) > 0).any(2))

    for k in range(args.n_comps):
        w = crop(vols[:, :, z0:z1, k].max(2))
        w = np.ma.masked_where(~in_roi, w / max(w.max(), 1e-12))
        fig, ax = plt.subplots(figsize=(4.2, 4.2 * bg_proj.shape[0] / bg_proj.shape[1]), dpi=150)
        ax.imshow(bg_proj, cmap='gray', origin='lower', interpolation='nearest')
        ax.imshow(w, cmap='inferno', vmin=0, vmax=1, origin='lower', interpolation='nearest')
        for r, m in rois.items():
            ax.contour(crop(m[:, :, z0:z1].any(2)).astype(float), levels=[0.5], colors=ROI_COLORS[r], linewidths=1.1, origin='lower')
        ax.set_axis_off()
        fig.subplots_adjust(0, 0, 1, 1)
        fig.savefig(os.path.join(args.save_dir, 'subj%02d_comp%02d_ventral.png' % (args.subj, k + 1)), facecolor='black')
        plt.close(fig)
    print('Saved %d maps to %s' % (args.n_comps, args.save_dir))
