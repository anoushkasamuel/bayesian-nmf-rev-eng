import numpy as np
import pandas as pd
import nibabel as nib
import h5py
import os
import glob
import argparse



if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Build image x voxel response matrices from LAION-fMRI GLMsingle betas')
    parser.add_argument('--subj', default=1, type=int, help='Subject number')
    parser.add_argument('--roi', default='laionventral', type=str, help='ROI label in derivatives/rois/sub-XX/laion')
    parser.add_argument('--whole_brain', action='store_true', help='Use every in-brain voxel instead of the ROI (still filtered by noise ceiling)')
    parser.add_argument('--images', default='all', choices=['shared', 'unique', 'all'], help='Which images to include')
    parser.add_argument('--datasets', default=None, nargs='+', help='Only keep images from these stimulus sources (e.g. LAION THINGSplus); default keeps all')
    parser.add_argument('--image_list', default=None, type=str, help='CSV of images to keep (image_name column); if it has a subject column, only this subject\'s rows are used')
    parser.add_argument('--min_reps', default=3, type=int, help='Drop images seen fewer than this many times')
    parser.add_argument('--max_reps', default=None, type=int, help='Average only the first N repeats of each image so all images have similar noise levels')
    parser.add_argument('--nc_map', default='12rep', choices=['12rep', '4rep', 'Allrep'], help='Which noise ceiling map to use for voxel selection')
    parser.add_argument('--nc_threshold', default=0.3, type=float, help='Keep voxels with noise ceiling (in correlation units, sqrt of NC fraction) at or above this, as in Khosla et al. 2022')
    parser.add_argument('--bids_dir', default='/home/jovyan/shared/laion-fmri', type=str, help='LAION-fMRI dataset root')
    parser.add_argument('--metadata', default='/home/jovyan/shared/stimuli/task-images_metadata.csv', type=str, help='Stimulus metadata csv')
    parser.add_argument('--save_dir', default='./ventral_visual_data/', type=str, help='Directory for saving the response matrix')

    args = parser.parse_args()
    sub = 'sub-%02d' % args.subj
    glm_dir = '%s/derivatives/glmsingle-tedana/%s' % (args.bids_dir, sub)

    ### Images to keep
    meta = pd.read_csv(args.metadata)
    if args.images != 'all':
        meta = meta[meta.unique_or_shared == args.images]
    if args.datasets is not None:
        meta = meta[meta.dataset.isin(args.datasets)]
    keep = set(meta.image_name)
    if args.image_list is not None:
        wanted = pd.read_csv(args.image_list)
        if 'subject' in wanted:
            wanted = wanted[wanted.subject == sub]
        keep &= set(wanted.image_name)
        print('Image list: %d images requested, %d found in the metadata selection' % (len(wanted), len(keep)))

    ### ROI mask on the 1.8mm T1w grid
    roi = nib.load('%s/derivatives/rois/%s/laion/%s_space-T1w_res-1pt8_label-%s_mask.nii.gz' % (args.bids_dir, sub, sub, args.roi))
    roi_mask = np.asarray(roi.dataobj) > 0
    sessions = sorted(glob.glob('%s/ses-*/func/*_task-images_desc-SingletrialBetas_trials.tsv' % glm_dir))
    if args.whole_brain:
        ### Every voxel with a beta estimate in all sessions (the brain mask can differ slightly between sessions)
        roi_mask = np.ones(roi_mask.shape, bool)
        for trials_file in sessions:
            prefix = trials_file.replace('_desc-SingletrialBetas_trials.tsv', '')
            roi_mask &= np.asarray(nib.load('%s_space-T1w_stat-effect_desc-SingletrialBetas_statmap.nii.gz' % prefix).dataobj[..., 0]) != 0
        print('Whole brain: %d voxels with betas in every session' % roi_mask.sum())

    ### Keep reliable voxels only (noise ceiling is in percent variance explained)
    nc = np.asarray(nib.load('%s/%s_task-images_space-T1w_desc-Noiseceiling%s_statmap.nii.gz' % (glm_dir, sub, args.nc_map)).dataobj)
    nc_r = np.sqrt(np.clip(np.nan_to_num(nc), 0, None) / 100.)
    print('ROI voxels: %d, passing noise ceiling r >= %.2f: %d' % (roi_mask.sum(), args.nc_threshold, (roi_mask & (nc_r >= args.nc_threshold)).sum()))
    roi_mask &= nc_r >= args.nc_threshold

    sums, counts, n_seen = {}, {}, {}
    for trials_file in sessions:
        prefix = trials_file.replace('_desc-SingletrialBetas_trials.tsv', '')
        trials = pd.read_csv(trials_file, sep='\t')

        ### Rows of the h5 betas are the in-brain voxels in C order; recover them from the first beta volume
        vol0 = np.asarray(nib.load('%s_space-T1w_stat-effect_desc-SingletrialBetas_statmap.nii.gz' % prefix).dataobj[..., 0])
        brain = (vol0 != 0).ravel()
        rows = (np.cumsum(brain) - 1)[np.flatnonzero(roi_mask.ravel())]
        assert brain[np.flatnonzero(roi_mask.ravel())].all(), 'ROI voxels outside brain mask'

        with h5py.File('%s_space-T1w_desc-GLMsingle_model.h5' % prefix, 'r') as f:
            betas = f['betasmd'][rows.min():rows.max() + 1, 0, 0, :][rows - rows.min()].T  # trials x voxels

        ### beta_index restarts at 0 in every run; beta volumes are ordered by acquisition across runs
        run_offset = trials.groupby('run').size().cumsum().shift(fill_value=0)
        beta_col = trials.run.map(run_offset).values + trials.beta_index.values
        assert len(trials) == betas.shape[0] and (beta_col == np.arange(len(trials))).all(), 'trials table does not match beta volumes'

        ### z-score each voxel across all trials in the session
        betas = (betas - np.nanmean(betas, 0)) / np.nanstd(betas, 0)

        sel = trials.label.isin(keep).values
        for label, b in zip(trials.label.values[sel], betas[beta_col[sel]]):
            n_seen[label] = n_seen.get(label, 0) + 1
            if args.max_reps is not None and n_seen[label] > args.max_reps:
                continue
            sums[label] = sums.get(label, 0) + np.nan_to_num(b)
            counts[label] = counts.get(label, 0) + np.isfinite(b)
        print('%s: %d trials kept' % (os.path.basename(prefix), sel.sum()))

    ### Average repeats of each image, drop voxels with no valid estimate for some image
    labels = sorted(l for l in sums if n_seen[l] >= args.min_reps)
    print('Images: %d kept, %d dropped for having fewer than %d repeats' % (len(labels), len(sums) - len(labels), args.min_reps))
    data = np.stack([sums[l] / counts[l] for l in labels]).astype(np.float32)
    good = np.isfinite(data).all(0)
    data = data[:, good]
    print('Response matrix: %d images x %d voxels (%d voxels dropped)' % (data.shape[0], data.shape[1], (~good).sum()))

    if not os.path.isdir(args.save_dir):
        os.makedirs(args.save_dir)
    np.save('%s/subj%d.npy' % (args.save_dir, args.subj), data)
    pd.DataFrame({'image_name': labels, 'n_reps': [int(counts[l].max()) for l in labels]}).to_csv('%s/subj%d_images.csv' % (args.save_dir, args.subj), index=False)
    np.save('%s/subj%d_voxels.npy' % (args.save_dir, args.subj), np.argwhere(roi_mask)[good])
