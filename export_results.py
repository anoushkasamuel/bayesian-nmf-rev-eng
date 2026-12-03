import argparse
import os
import numpy as np
import pandas as pd

### Save NMF results as CSV so they can go in git (.npy files are ignored there).
### consensus: one row per image (in the subject's image order), one column per component.
### voxel weights: one row per voxel (with its i, j, k position in the 1.8 mm T1w grid), one column per component.

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export consensus components and voxel weights to CSV')
    parser.add_argument('--subj', type=int, nargs='+', default=[1, 3, 5, 6, 7])
    parser.add_argument('--k', default=20, type=int)
    parser.add_argument('--data_dir', default='./ventral_visual_data_all', type=str)
    parser.add_argument('--results_dir', default='./results_all', type=str)
    args = parser.parse_args()
    for s in args.subj:
        names = pd.read_csv('%s/subj%d_images.csv' % (args.data_dir, s)).image_name
        P = np.load('%s/consensus_nmf/subj%02d_ncomp_%d_nruns50.npy' % (args.results_dir, s, args.k))
        W = np.load('%s/brain_maps_k%d/subj%02d_voxel_weights.npy' % (args.results_dir, args.k, s))
        vox = np.load('%s/subj%d_voxels.npy' % (args.data_dir, s))
        assert len(P) == len(names) and len(W) == len(vox)
        cols = ['c%02d' % (c + 1) for c in range(args.k)]
        out = '%s/csv' % args.results_dir
        os.makedirs(out, exist_ok=True)
        pd.DataFrame(P, columns=cols).assign(image_name=names.values)[['image_name'] + cols].to_csv(
            '%s/subj%02d_consensus_k%d.csv' % (out, s, args.k), index=False, float_format='%.6g')
        pd.DataFrame(W, columns=cols).assign(i=vox[:, 0], j=vox[:, 1], k=vox[:, 2])[['i', 'j', 'k'] + cols].to_csv(
            '%s/subj%02d_voxel_weights_k%d.csv' % (out, s, args.k), index=False, float_format='%.6g')
        print('subj%d: %d images, %d voxels' % (s, len(P), len(W)))
