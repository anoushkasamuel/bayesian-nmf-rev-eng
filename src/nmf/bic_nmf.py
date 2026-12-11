import argparse
import glob
import json
import os
import numpy as np
import pandas as pd


def load_V(data_dir, subj):
    ### Same baseline shift as run_nmf.py: voxels x images
    data = np.load('%s/subj%d.npy' % (data_dir, subj))
    return (data - data.min(0)).T


def score(V, W, H, k):
    ### Gaussian BIC: n ln(RSS / n) + p ln(n). p counts every entry of W and H.
    rss = float(((V - W @ H) ** 2).sum())
    n = V.size
    p = k * (V.shape[0] + V.shape[1])
    return {'rss': rss, 'n': n, 'p': p, 'bic': n * np.log(rss / n) + p * np.log(n), 'evar': 1 - rss / float((V ** 2).sum())}


def fit(V, k):
    ### Same sampler settings as run_nmf.py
    np.mat = np.asmatrix  # nimfa still calls np.mat, which was removed in NumPy 2.0
    import nimfa
    model = nimfa.Bd(V, seed='random_c', rank=k, max_iter=12, alpha=np.zeros((V.shape[0], k)),
                     beta=np.zeros((k, V.shape[1])), theta=.0, k=.0, sigma=1., skip=100, stride=1,
                     n_w=np.zeros((k, 1)), n_h=np.zeros((k, 1)), n_run=1, n_sigma=False)
    result = model()
    return np.asarray(result.basis()), np.asarray(result.coef())


def run_job(args):
    os.makedirs(args.save_dir, exist_ok=True)
    out = '%s/subj%d_k%d_run%d.json' % (args.save_dir, args.subj, args.n_comps, args.run)
    if os.path.exists(out):
        return
    V = load_V(args.data_dir, args.subj)
    saved = '%s/subj%d_ncomp_%d_run%d.npy' % (args.runs_dir, args.subj, args.n_comps, args.run)
    if os.path.exists(saved):
        ### The original K=20 runs are already fitted, so only score them
        d = np.load(saved, allow_pickle=True).item()
        W, H = np.asarray(d['W']), np.asarray(d['data_transformed']).T
        source = 'saved'
    else:
        W, H = fit(V, args.n_comps)
        source = 'new'
    row = {'subj': args.subj, 'k': args.n_comps, 'run': args.run, 'source': source, **score(V, W, H, args.n_comps)}
    ### Write then rename, so an interrupted job never leaves a partial result
    with open(out + '.tmp', 'w') as f:
        json.dump(row, f)
    os.replace(out + '.tmp', out)
    print(row, flush=True)


def summarize(args):
    rows = []
    for path in glob.glob('%s/subj*_k*_run*.json' % args.save_dir):
        with open(path) as f:
            rows.append(json.load(f))
    df = pd.DataFrame(rows).sort_values(['subj', 'k', 'run'])
    df.to_csv('%s/bic_runs.csv' % args.save_dir, index=False)
    table = df.groupby(['subj', 'k']).agg(runs=('bic', 'size'), bic=('bic', 'mean'), bic_sd=('bic', 'std'), evar=('evar', 'mean')).reset_index()
    table['delta_from_best'] = table.bic - table.groupby('subj').bic.transform('min')
    table.to_csv('%s/bic_summary.csv' % args.save_dir, index=False)
    print(table.round(4).to_string(index=False))
    print('\nLowest mean BIC per subject:', table.loc[table.groupby('subj').bic.idxmin()].set_index('subj').k.to_dict())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='BIC across numbers of NMF components')
    parser.add_argument('--subj', type=int, help='Subject number')
    parser.add_argument('--n_comps', type=int, help='Number of components')
    parser.add_argument('--run', default=0, type=int, help='Run index')
    parser.add_argument('--data_dir', default='./ventral_visual_data_shared/', type=str)
    parser.add_argument('--runs_dir', default='./results_shared/', type=str, help='Existing run_nmf.py outputs to reuse')
    parser.add_argument('--save_dir', default='./results_shared/bic/', type=str)
    parser.add_argument('--summarize', action='store_true', help='Collect finished jobs into bic_summary.csv')
    args = parser.parse_args()
    summarize(args) if args.summarize else run_job(args)
