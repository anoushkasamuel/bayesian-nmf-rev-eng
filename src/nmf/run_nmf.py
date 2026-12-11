import matplotlib.pyplot as plt
import numpy as np
import os
import argparse

### nimfa still calls np.mat, which was removed in NumPy 2.0
np.mat = np.asmatrix
import nimfa



if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Bayesian NMF algorithm')
    parser.add_argument('--subj', default=None, type=int, help='Subject number')
    parser.add_argument('--n_comps', default=20, type=int, help='Number of components inferred using BIC')
    parser.add_argument('--data_dir', default='./ventral_visual_data_shared/', type=str, help='Directory where the preprocessed NSD data is stored')
    parser.add_argument('--save_dir', default='./results_shared/', type=str, help='Directory for saving the NMF outputs')
    parser.add_argument('--start_run', default=0, type=int, help='First run index, to resume an interrupted job')
    parser.add_argument('--n_runs', default=50, type=int, help='Total number of runs')
    parser.add_argument('--float32', action='store_true', help='Save W and H as float32 (half the disk space)')
    
    args = parser.parse_args()
    subj = args.subj
    n_components = args.n_comps
    data_dir = args.data_dir 
    save_dir = args.save_dir 
    
    ### Extract responses from all ventral visual stream voxels (10,000 x num_voxels matrix) 
    data = np.load('%s/subj%d.npy'% (data_dir, subj), mmap_mode = 'r')
    

    ### Perform baseline shift to make all entries non-negative
    V = (data - data.min(0)).T
    
    ### Run 50 iterations of the Bayesian NMF algorithm
    
    for r_ in range(args.start_run, args.n_runs):
        out = '%s/subj%d_ncomp_%d_run%d.npy' % (save_dir, subj, n_components, r_)
        if os.path.exists(out):
            continue  # finished in an earlier, interrupted job
        bdnmf = nimfa.Bd(V, seed="random_c", rank=n_components, max_iter=12, alpha=np.zeros((V.shape[0], n_components)),
          beta=np.zeros((n_components, V.shape[1])), theta=.0, k=.0, sigma=1., skip=100, stride=1,
          n_w=np.zeros((n_components, 1)), n_h=np.zeros((n_components, 1)), n_run = 1, n_sigma=False) 
        bdnmf_fit = bdnmf()

        print('Rss: %5.4f' % bdnmf_fit.fit.rss())
        print('Evar: %5.4f' % bdnmf_fit.fit.evar())
        print('K-L divergence: %5.4f' % bdnmf_fit.distance(metric='kl'))
        print('Sparseness, W: %5.4f, H: %5.4f' % bdnmf_fit.fit.sparseness())

        W = bdnmf_fit.basis()
        H = bdnmf_fit.coef()

        
        data_transformed = np.asarray(H.T).copy()
        if not os.path.isdir(save_dir):
            os.mkdir(save_dir)

        dtype = np.float32 if args.float32 else np.float64
        ### Write then rename, so an interrupted run never leaves a half-written file that would be skipped
        np.save(out + '.tmp.npy', {'data_transformed': data_transformed.astype(dtype), 'W': np.asarray(W).astype(dtype)})
        os.replace(out + '.tmp.npy', out)  # fit stats are in the log; the fit object holds a full copy of V





