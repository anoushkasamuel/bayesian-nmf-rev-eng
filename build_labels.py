import numpy as np
import pandas as pd

### One label table for every stimulus image (25,052): food, utensil and handheld tool, each with where it came from.
### Hand labels always win over model or CLIP labels. Always join on image_name, never on row order.
L = './labels/'
FOOD_CUT = 0.117  # CLIP p_food cutoff; checked against 600 hand labels (90% precision, 97% recall)

meta = pd.read_csv('/home/jovyan/shared/stimuli/task-images_metadata.csv')
out = meta[['image_name', 'dataset', 'unique_or_shared']].rename(columns={'unique_or_shared': 'set'}).copy()
out['subject'] = np.where(out.set == 'shared', 'all', meta.participant)
out = out.set_index('image_name')

### Food: CLIP everywhere, hand labels where we have them
clip = pd.concat([pd.read_csv(L + f)[['image_name', 'p_food']] for f in
                  ('clip_scores.csv', 'clip_scores_unique_laion.csv', 'clip_scores_unlabelled_unique.csv')]).set_index('image_name').p_food
out['p_food'] = clip.reindex(out.index).round(4)
out['food'] = (out.p_food >= FOOD_CUT).astype(float)
out['food_source'] = 'clip'
for f, col in (('shared_image_labels (1).csv', 'food'), ('food_labels_600.csv', 'food')):
    hand = pd.read_csv(L + f).set_index('image_name')[col]
    out.loc[hand.index, 'food'] = hand.values
    out.loc[hand.index, 'food_source'] = 'hand'

### Utensil: hand labels everywhere a person looked; the model's leftovers (below its shortlist) count as no
out['utensil'] = np.nan
out['utensil_source'] = ''
out['p_utensil'] = np.nan
def put(df, col, source=None, source_col=None, p=None):
    df = df.set_index('image_name')
    out.loc[df.index, 'utensil'] = df[col].values
    out.loc[df.index, 'utensil_source'] = df[source_col].values if source_col else source
    if p is not None:
        out.loc[df.index, 'p_utensil'] = df[p].round(4).values
put(pd.read_csv(L + 'utensil_labels_unique_laion.csv'), 'utensil', 'hand')
put(pd.read_csv(L + 'utensil_labels_half1.csv'), 'utensil', 'hand')
s2 = pd.read_csv(L + 'utensil_labels_shared_half2.csv')
s2['src'] = np.where(s2.source.str.startswith('model shortlist'), 'hand', 'model')
put(s2, 'utensil', source_col='src', p='p_utensil')
v2 = pd.read_csv(L + 'utensil_predictions_unlabelled_v2.csv')
v2['src'] = np.where(v2.hand_label.notna(), 'hand', 'model')
put(v2, 'final_utensil', source_col='src', p='p_utensil')

### Handheld tool: the tool model everywhere, Iris's 600 hand labels where she labelled
tool = pd.read_csv(L + 'handheld_tool_predictions.csv').set_index('image_name')
out['p_handheld_tool'] = tool.p_handheld_tool.reindex(out.index)
out['handheld_tool'] = tool.best_f1_label.reindex(out.index).astype(float)
out['handheld_tool_source'] = np.where(out.handheld_tool.notna(), 'model', '')
hand = tool.hand_label.dropna()
out.loc[hand.index, 'handheld_tool'] = hand.values
out.loc[hand.index, 'handheld_tool_source'] = 'hand'

for c in ('food', 'utensil', 'handheld_tool'):
    missing = out[c].isna().sum()
    assert missing == 0, '%d images have no %s label' % (missing, c)
    out[c] = out[c].astype(int)
out = out.reset_index()[['image_name', 'subject', 'dataset', 'set', 'food', 'food_source', 'p_food', 'utensil', 'utensil_source', 'p_utensil',
                         'handheld_tool', 'handheld_tool_source', 'p_handheld_tool']]
out.to_csv(L + 'all_image_labels.csv', index=False)
print('Saved %sall_image_labels.csv: %d images' % (L, len(out)))
for c in ('food', 'utensil', 'handheld_tool'):
    print('  %-14s yes: %5d (%.1f%%)   sources: %s' % (c, out[c].sum(), 100 * out[c].mean(), out[c + '_source'].value_counts().to_dict()))
print(out.groupby('set')[['food', 'utensil', 'handheld_tool']].sum().to_string())
