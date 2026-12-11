import numpy as np
import pandas as pd
import argparse
from sklearn.metrics import roc_auc_score

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Score consensus NMF components against binary image labels')
    parser.add_argument('--consensus', default='./results_shared/consensus_nmf/subj01_ncomp_20_nruns50.npy', type=str, help='Consensus response profiles (images x components)')
    parser.add_argument('--images_csv', default='./ventral_visual_data_shared/subj1_images.csv', type=str, help='Image names in consensus row order')
    parser.add_argument('--labels', default='./labels/shared_image_labels (1).csv', type=str)
    parser.add_argument('--clip', default='./labels/clip_scores.csv', type=str, help='Used for the image source (dataset) column')
    parser.add_argument('--top_k', default=50, type=int, help='Images per component for top-k precision')
    parser.add_argument('--n_perm', default=10000, type=int)
    parser.add_argument('--out', default='./labels/component_label_scores.csv', type=str)
    args = parser.parse_args()

    profiles = np.load(args.consensus)
    names = pd.read_csv(args.images_csv).image_name
    assert profiles.shape[0] == len(names), 'consensus rows do not match the image list'

    ### The labels file is in a different row order from the consensus, so always align by image name
    labels = pd.read_csv(args.labels).set_index('image_name').loc[names].drop(columns='shared_index')
    source = pd.read_csv(args.clip).set_index('image_name').dataset.loc[names].values
    Y = labels.values.astype(float)
    Z = (profiles - profiles.mean(0)) / profiles.std(0)

    def corr_with_components(y):
        return Z.T @ ((y - y.mean(0)) / y.std(0)) / len(y)

    r = corr_with_components(Y)

    ### Null for the best component-label r, corrected over all pairs by shuffling images
    rng = np.random.default_rng(0)
    null_max = np.array([np.abs(corr_with_components(Y[rng.permutation(len(Y))])).max() for _ in range(args.n_perm)])

    rows = []
    for c in range(Z.shape[1]):
        top = np.argsort(-profiles[:, c])[:args.top_k]
        for l, name in enumerate(labels.columns):
            y = Y[:, l]
            ### Mean AUC within image source, so differences between sources can't drive the score
            within = [roc_auc_score(y[source == s], profiles[source == s, c]) for s in np.unique(source) if 0 < y[source == s].sum() < (source == s).sum()]
            rows.append({'component': c + 1, 'label': name, 'n_pos': int(y.sum()), 'r': r[c, l],
                         'p_corrected': (1 + (null_max >= abs(r[c, l])).sum()) / (1 + args.n_perm),
                         'auc': roc_auc_score(y, profiles[:, c]), 'auc_within_source': np.mean(within),
                         'top_k_precision': y[top].mean(), 'base_rate': y.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)

    pd.set_option('display.width', 200)
    print('Correlation of each component with each label:')
    print(pd.DataFrame(r, index=['c%02d' % (c + 1) for c in range(r.shape[0])], columns=labels.columns).round(2).to_string())
    print('\nBest component per label:')
    print(out.loc[out.groupby('label').r.idxmax()].sort_values('r', ascending=False).round(3).to_string(index=False))
    print('\nBest label per component:')
    print(out.loc[out.groupby('component').r.idxmax()].round(3).to_string(index=False))
    print('\n|r| needed for corrected p < .05: %.3f' % np.quantile(null_max, .95))
