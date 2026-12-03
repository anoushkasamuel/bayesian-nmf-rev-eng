import os
import pandas as pd
import numpy as np
import argparse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances

def consensus(subj = 1,  n_components = 20, load_dir = './results_shared/', save_dir = './results_shared/consensus_nmf', nruns = 50):

    resp = []
    
    for r_ in range(nruns):
        ### Fail loudly: silently dropping runs would change the consensus
        data = np.load('%s/subj%d_ncomp_%d_run%d.npy' % (load_dir, subj, n_components, r_), allow_pickle = True).item()     
        resp.append(data['data_transformed'].T)  # components x images
        del data
            
    resp = np.asarray(resp)
    resp = resp.reshape(-1, resp.shape[-1])

    combined_spectra = pd.DataFrame(resp, columns=range(resp.shape[-1]), index=['run%d' % i for i in range(n_components * nruns)])        
    merged_spectra = combined_spectra


    density_threshold = 0.5
    k = n_components
    local_neighborhood_size = 0.30

    
    n_neighbors = int(local_neighborhood_size * merged_spectra.shape[0]/k)

    # Rescale topics such to length of 1.
    l2_spectra = (merged_spectra.T/np.sqrt((merged_spectra**2).sum(axis=1))).T


                #   first find the full distance matrix
    topics_dist = euclidean_distances(l2_spectra.values)
    #   partition based on the first n neighbors
    partitioning_order  = np.argpartition(topics_dist, n_neighbors+1)[:, :n_neighbors+1]
    #   find the mean over those n_neighbors (excluding self, which has a distance of 0)
    distance_to_nearest_neighbors = topics_dist[np.arange(topics_dist.shape[0])[:, None], partitioning_order]
    local_density = pd.DataFrame(distance_to_nearest_neighbors.sum(1)/(n_neighbors),
                                 columns=['local_density'],
                                 index=l2_spectra.index)

    density_filter = local_density.iloc[:, 0] < density_threshold
    l2_spectra = l2_spectra.loc[density_filter, :]

    kmeans_model = KMeans(n_clusters=k, n_init=10, random_state=1)
    kmeans_model.fit(l2_spectra)
    kmeans_cluster_labels = pd.Series(kmeans_model.labels_+1, index=l2_spectra.index)

    # Find median usage for each gene across cluster
    median_spectra = l2_spectra.groupby(kmeans_cluster_labels).median()

    # Normalize median spectra to probability distributions.
    median_spectra = (median_spectra.T/median_spectra.sum(1)).T

    # Compute the silhouette score
    #stability = silhouette_score(l2_spectra.values, kmeans_cluster_labels, metric='euclidean')
    
    #### Final response profile matrix 
    
    data_transformed = median_spectra.values.T
    np.save(os.path.join(save_dir, 'subj%02d_ncomp_%d_nruns%d.npy' % (subj, n_components, nruns)), data_transformed)
    return data_transformed, kmeans_cluster_labels, local_density



if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Consensus of Bayesian NMF runs')
    parser.add_argument('--subj', default=1, type=int, help='Subject number')
    parser.add_argument('--n_comps', default=20, type=int, help='Number of components per run')
    parser.add_argument('--load_dir', default='./results_shared/', type=str, help='Directory with the per-run NMF outputs')
    parser.add_argument('--save_dir', default='./results_shared/consensus_nmf/', type=str, help='Directory for saving the consensus response profiles')
    parser.add_argument('--n_runs', default=50, type=int, help='Number of runs to combine')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    data_transformed, labels, density = consensus(args.subj, args.n_comps, args.load_dir, args.save_dir, args.n_runs)
    print('Consensus response profiles: %d images x %d components' % data_transformed.shape)
    print('Components kept after density filter: %d of %d' % (len(labels), len(density)))
    print('Runs per consensus component:', labels.value_counts().sort_index().to_dict())
