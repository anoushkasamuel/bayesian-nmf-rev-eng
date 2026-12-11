import argparse
import glob
import numpy as np
import pandas as pd

SUBJECTS = [1, 3, 5, 6, 7]
GROUPS = {'FU': 'food + utensil', 'F': 'food alone', 'U': 'utensil alone', 'N': 'neither', 'O': 'non-utensil objects'}
### Each effect: (group A, group B, the images whose labels are shuffled for its null)
EFFECTS = {'Q1 food+utensil - food alone': ('FU', 'F'),
           'Q2 utensil alone - neither': ('U', 'N'),
           'Q2 utensil alone - objects': ('U', 'O'),
           'reference: food alone - neither': ('F', 'N')}


def zscore(a):
    return (a - a.mean(0)) / a.std(0)


def load_subject(s, data_dir, results_dir, labels, clip, k, n_runs=50):
    names = pd.read_csv('%s/subj%d_images.csv' % (data_dir, s)).image_name
    files = glob.glob('%s/consensus_nmf/subj%02d_ncomp_%d_nruns%d.npy' % (results_dir, s, k, n_runs))
    assert len(files) == 1, 'expected one consensus file for subject %d, found %s' % (s, files)
    P = zscore(np.load(files[0]))
    lab = labels.set_index('image_name').loc[names]
    c = clip.set_index('image_name').loc[names]
    group = np.full(len(names), '', dtype=object)
    group[(lab.food == 1) & (lab.utensil == 1)] = 'FU'
    group[(lab.food == 1) & (lab.utensil == 0)] = 'F'
    group[(lab.food == 0) & (lab.utensil == 1)] = 'U'
    group[(lab.food == 0) & (lab.utensil == 0)] = 'N'
    ### Objects: images CLIP calls an object most of all, among those with neither food nor utensil
    objects = (group == 'N') & (c.top_category.values == 'object')
    voxels = np.load('%s/subj%d.npy' % (data_dir, s))
    return {'names': names, 'P': P, 'group': group, 'objects': objects, 'food': lab.food.values,
            'p_face': c.p_face.values, 'voxels': zscore(voxels), 'file': files[0]}


def split(d, seed):
    ### Selection set: a random half of the images with no utensil; everything else is tested
    rng = np.random.default_rng(seed)
    no_utensil = np.flatnonzero(np.isin(d['group'], ['F', 'N']))
    select = np.zeros(len(d['group']), bool)
    select[rng.choice(no_utensil, len(no_utensil) // 2, replace=False)] = True
    return select


def pick(P, target, select):
    r = zscore(P[select]).T @ zscore(target[select].astype(float)) / select.sum()
    return int(r.argmax()), float(r.max())


def masks(d, test):
    g = d['group']
    m = {k: test & (g == k) for k in ('FU', 'F', 'U', 'N')}
    m['O'] = test & d['objects']
    return m


def effects(resp, m):
    return {name: resp[m[a]].mean() - resp[m[b]].mean() for name, (a, b) in EFFECTS.items()}


def permuted(resp, m, rng):
    ### Shuffle group membership among the two groups of each comparison, keeping group sizes
    out = {}
    for name, (a, b) in EFFECTS.items():
        both = np.flatnonzero(m[a] | m[b])
        perm = rng.permutation(resp[both])
        na = m[a].sum()
        out[name] = perm[:na].mean() - perm[na:].mean()
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Do utensils drive the food component? Pooled across subjects')
    parser.add_argument('--data_dir', default='./ventral_visual_data_unique', type=str)
    parser.add_argument('--results_dir', default='./results_unique', type=str)
    parser.add_argument('--labels', default='./labels/unique_laion_labels.csv', type=str)
    parser.add_argument('--clip', default='./labels/clip_scores_unique_laion.csv', type=str)
    parser.add_argument('--k', default=10, type=int, help='Number of NMF components (picks the consensus file)')
    parser.add_argument('--n_runs', default=50, type=int, help='Runs in the consensus file name')
    parser.add_argument('--subjects', default=SUBJECTS, type=int, nargs='+')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--n_splits', default=20, type=int, help='Extra random splits to check the component choice is stable')
    parser.add_argument('--n_perm', default=10000, type=int)
    parser.add_argument('--out', default=None, type=str, help='Default: results_dir/utensil_effects_k<K>.csv')
    args = parser.parse_args()
    args.out = args.out or '%s/utensil_effects_k%d.csv' % (args.results_dir, args.k)
    labels, clip = pd.read_csv(args.labels), pd.read_csv(args.clip)
    rng = np.random.default_rng(args.seed)

    rows, resp_all, mask_all = [], {}, {}
    for s in args.subjects:
        d = load_subject(s, args.data_dir, args.results_dir, labels, clip, args.k, args.n_runs)
        select = split(d, args.seed * 100 + s)
        test = ~select
        m = masks(d, test)
        food_c, food_r = pick(d['P'], d['food'], select)
        face_c, face_r = pick(d['P'], d['p_face'], select)
        stable = np.mean([pick(d['P'], d['food'], split(d, 1000 + i * 100 + s))[0] == food_c for i in range(args.n_splits)])
        resp = d['P'][:, food_c]
        top = np.argsort(-np.where(test, resp, -np.inf))[:50]

        ### Pattern similarity over all reliable voxels: is the utensil pattern closer to food than objects are?
        pat = {k: d['voxels'][m[k]].mean(0) for k in ('F', 'U', 'O')}
        sim_UF = np.corrcoef(pat['U'], pat['F'])[0, 1]
        sim_OF = np.corrcoef(pat['O'], pat['F'])[0, 1]

        row = {'subj': s, 'K': d['P'].shape[1], 'food_component': food_c + 1, 'food_r_select': food_r, 'same_component_in_splits': stable,
               'top50_test_food_pct': 100 * d['food'][top].mean(), 'face_component': face_c + 1, 'face_r_select': face_r,
               **{'n_' + k: int(m[k].sum()) for k in GROUPS}, 'pattern_r_utensil_food': sim_UF, 'pattern_r_objects_food': sim_OF}
        row.update({'food: ' + k: v for k, v in effects(resp, m).items()})
        row.update({'face: ' + k: v for k, v in effects(d['P'][:, face_c], m).items()})
        rows.append(row)
        resp_all[s], mask_all[s] = {'food': resp, 'face': d['P'][:, face_c]}, m

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print('Per subject:')
    print(df.round(3).T.to_string())

    ### Pooled test: mean effect across subjects against a null that shuffles labels within each subject
    print('\nPooled across %d subjects (effects in z units of the component response; p from %d permutations):' % (len(args.subjects), args.n_perm))
    summary = []
    for comp in ('food', 'face'):
        null = {name: np.zeros(args.n_perm) for name in EFFECTS}
        for i in range(args.n_perm):
            per = [permuted(resp_all[s][comp], mask_all[s], rng) for s in args.subjects]
            for name in EFFECTS:
                null[name][i] = np.mean([p[name] for p in per])
        for name in EFFECTS:
            obs = df['%s: %s' % (comp, name)].values
            p = (1 + (np.abs(null[name]) >= abs(obs.mean())).sum()) / (1 + args.n_perm)
            ### Both components are scaled against the food component's own food effect
            ref = df['food: reference: food alone - neither'].mean()
            summary.append({'component': comp, 'effect': name, 'mean': obs.mean(), 'pct_of_food_effect': 100 * obs.mean() / ref,
                            'subjects_positive': int((obs > 0).sum()), 'p_two_sided': p})
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out.replace('.csv', '_pooled.csv'), index=False)
    print(summary.round(4).to_string(index=False))

    diff = df.pattern_r_utensil_food - df.pattern_r_objects_food
    print('\nPattern similarity to food: utensil r = %.3f, objects r = %.3f; utensil closer in %d of %d subjects (mean difference %.3f)'
          % (df.pattern_r_utensil_food.mean(), df.pattern_r_objects_food.mean(), (diff > 0).sum(), len(diff), diff.mean()))
