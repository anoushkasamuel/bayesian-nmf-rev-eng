import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

### Utensil classifier on CLIP image features, trained on our hand labels, used to score unlabelled images.
### It ranks well but is not precise enough on its own, so its main output is a shortlist to check by hand.


def training_set():
    ### Unique LAION images (both halves labelled) plus the labelled half of the shared images
    u = pd.read_csv('./labels/unique_laion_images.csv')
    eu = np.load('./labels/clip_image_emb_unique_laion.npy')
    yu = u.merge(pd.read_csv('./labels/utensil_labels_unique_laion.csv')[['image_name', 'utensil']], on='image_name', how='left', validate='one_to_one').utensil
    assert yu.notna().all(), 'some unique LAION images have no utensil label'
    shared = pd.read_csv('./ventral_visual_data_shared/subj1_images.csv').image_name
    es = np.load('./labels/clip_image_emb.npy')  # stored in subj1_images.csv order
    half = pd.read_csv('./labels/utensil_labels_half1.csv').set_index('image_name').utensil
    keep = shared.isin(half.index).values
    names = np.r_[u.image_name.values, shared[keep].values]
    X, y = np.r_[eu, es[keep]], np.r_[yu.values, half.loc[shared[keep]].values].astype(int)
    ### Plus the hand-checked shortlist from the first model (1,315 hard cases: meals, kitchenware and real utensils)
    if os.path.exists('./labels/utensil_check_labels.csv'):
        chk = pd.read_csv('./labels/utensil_check_labels.csv')
        new = pd.read_csv('./labels/unlabelled_unique_images.csv')
        en = np.load('./labels/clip_image_emb_unlabelled_unique.npy')
        idx = pd.Series(np.arange(len(new)), index=new.image_name)
        names = np.r_[names, chk.image_name.values]
        X, y = np.r_[X, en[idx[chk.image_name].values]], np.r_[y, chk.utensil.values.astype(int)]
    return names, X, y


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a utensil classifier on hand labels and score unlabelled images')
    parser.add_argument('--recall', default=0.8, type=float, help='Share of utensil images the shortlist should catch (set from cross-validation)')
    parser.add_argument('--C', default=1.0, type=float, help='Inverse regularisation strength; 1 was best of 0.1, 1, 10')
    parser.add_argument('--unlabelled', default='./labels/unlabelled_unique_images.csv', type=str)
    parser.add_argument('--unlabelled_emb', default='./labels/clip_image_emb_unlabelled_unique.npy', type=str)
    parser.add_argument('--out', default='./labels/utensil_predictions_unlabelled_v2.csv', type=str, help='v2 = retrained with the hand-checked shortlist')
    parser.add_argument('--shortlist', default='./labels/utensil_shortlist_unlabelled_v2.csv', type=str)
    args = parser.parse_args()

    names, X, y = training_set()
    model = LogisticRegression(C=args.C, class_weight='balanced', max_iter=5000)
    p = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]
    print('Training images: %d, utensil: %d (%.1f%%)' % (len(y), y.sum(), 100 * y.mean()))
    print('Cross-validated AUC %.3f, average precision %.3f (chance %.3f)' % (roc_auc_score(y, p), average_precision_score(y, p), y.mean()))
    prec, rec, th = precision_recall_curve(y, p)
    i = np.where(rec[:-1] >= args.recall)[0][-1]
    cutoff = th[i]
    f1 = 2 * prec * rec / (prec + rec + 1e-9); j = f1[:-1].argmax(); best_cut = th[j]
    print('Best-F1 cutoff %.3f: %.0f%% precision, %.0f%% recall' % (best_cut, 100 * prec[j], 100 * rec[j]))
    print('Shortlist cutoff %.3f: catches %.0f%% of utensil images; %.0f%% of shortlisted images are utensils; flags %.1f%% of images'
          % (cutoff, 100 * rec[i], 100 * prec[i], 100 * (p >= cutoff).mean()))

    model.fit(X, y)
    new = pd.read_csv(args.unlabelled)
    E = np.load(args.unlabelled_emb)
    assert len(E) == len(new), 'embeddings do not match the image list'
    new['p_utensil'] = model.predict_proba(E)[:, 1].round(4)
    new['shortlist'] = (new.p_utensil >= cutoff).astype(int)
    ### Images we checked by hand keep the hand answer as their label
    if os.path.exists('./labels/utensil_check_labels.csv'):
        chk = pd.read_csv('./labels/utensil_check_labels.csv').set_index('image_name')
        new['hand_label'] = new.image_name.map(chk.utensil)
        new['final_utensil'] = new.hand_label.fillna((new.p_utensil >= best_cut).astype(int)).astype(int)
    new.to_csv(args.out, index=False)
    short = new[new.shortlist == 1][['image_name', 'subject', 'dataset', 'p_utensil']].sort_values(['subject', 'image_name'])
    short.to_csv(args.shortlist, index=False)
    print('Scored %d images; shortlisted %d (%.1f%%)' % (len(new), len(short), 100 * len(short) / len(new)))
    print(short.groupby(['subject', 'dataset']).size().unstack(fill_value=0).to_string())
    print('Expected utensil images on the shortlist: about %d (at %.0f%% precision)' % (round(len(short) * prec[i]), 100 * prec[i]))
