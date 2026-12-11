import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

### Classifier on CLIP image features, trained on 600 hand labels (300 CLIP-picked likely examples + 300 random),
### then used to score every image with CLIP features. Used for handheld tools (Iris's labels) and food.
### For tools, adding the utensil images as extra tool examples made it worse (AP 0.49 vs 0.72), so they are left out.
### Food: python src/labels/handheld_tool_model.py --labels ./labels/food_labels_600.csv --label_col food --out ./labels/food_predictions.csv


def features():
    ### Every image we have CLIP ViT-L features for, with its set
    sets = [('unique_laion', './labels/unique_laion_images.csv', './labels/clip_image_emb_unique_laion.npy'),
            ('unlabelled_unique', './labels/unlabelled_unique_images.csv', './labels/clip_image_emb_unlabelled_unique.npy'),
            ('shared', './ventral_visual_data_shared/subj1_images.csv', './labels/clip_image_emb.npy')]
    frames, embs = [], []
    for name, csv, emb in sets:
        d = pd.read_csv(csv)
        e = np.load(emb)
        assert len(d) == len(e), '%s: embeddings do not match the image list' % name
        frames.append(pd.DataFrame({'image_name': d.image_name, 'subject': d.get('subject', pd.Series(['shared'] * len(d))), 'set': name}))
        embs.append(e)
    return pd.concat(frames, ignore_index=True), np.concatenate(embs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a classifier on 600 hand labels and score all images')
    parser.add_argument('--labels', default='./labels/handheld_tool_labels.csv', type=str)
    parser.add_argument('--label_col', default='handheld_tool', type=str, help='Column with the 0/1 answers')
    parser.add_argument('--C', default=None, type=float, help='Regularisation; default picks the best of 0.1, 1, 10 by cross-validated average precision')
    parser.add_argument('--recall', default=0.8, type=float, help='Share of tool images the shortlist should catch')
    parser.add_argument('--out', default='./labels/handheld_tool_predictions.csv', type=str)
    args = parser.parse_args()

    images, E = features()
    assert images.image_name.is_unique
    idx = pd.Series(np.arange(len(images)), index=images.image_name)
    lab = pd.read_csv(args.labels)
    X, y = E[idx[lab.image_name].values], lab[args.label_col].values.astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = {}
    for C in ([args.C] if args.C else [0.1, 1, 10]):
        pc = cross_val_predict(LogisticRegression(C=C, class_weight='balanced', max_iter=5000), X, y, cv=cv, method='predict_proba')[:, 1]
        scores[C] = (average_precision_score(y, pc), pc)
    C = max(scores, key=lambda c: scores[c][0]); p = scores[C][1]
    model = LogisticRegression(C=C, class_weight='balanced', max_iter=5000)
    print('Training images: %d, %s = 1: %d (%.1f%%); C = %g' % (len(y), args.label_col, y.sum(), 100 * y.mean(), C))
    print('Cross-validated AUC %.3f, average precision %.3f (chance %.3f)' % (roc_auc_score(y, p), average_precision_score(y, p), y.mean()))
    prec, rec, th = precision_recall_curve(y, p)
    i = np.where(rec[:-1] >= args.recall)[0][-1]
    f1 = 2 * prec * rec / (prec + rec + 1e-9); j = f1[:-1].argmax()
    print('Shortlist cutoff %.3f: catches %.0f%% of positives; %.0f%% of shortlisted images are positive' % (th[i], 100 * rec[i], 100 * prec[i]))
    print('Best-F1 cutoff %.3f: %.0f%% precision, %.0f%% recall' % (th[j], 100 * prec[j], 100 * rec[j]))
    print('Note: precision is measured on the labelled sample, half of which CLIP picked as likely positives; on ordinary images they are rarer, so precision there will be lower.')

    model.fit(X, y)
    pcol = 'p_' + args.label_col
    images[pcol] = model.predict_proba(E)[:, 1].round(4)
    images['shortlist'] = (images[pcol] >= th[i]).astype(int)
    images['best_f1_label'] = (images[pcol] >= th[j]).astype(int)
    images['hand_label'] = images.image_name.map(lab.set_index('image_name')[args.label_col])
    images.to_csv(args.out, index=False)
    print('Scored %d images, saved to %s' % (len(images), args.out))
    print(images.groupby('set').agg(images=('shortlist', 'size'), shortlisted=('shortlist', 'sum'), best_f1_yes=('best_f1_label', 'sum'), mean_p=(pcol, 'mean')).round(3).to_string())
