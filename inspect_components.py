import argparse
import io
import os
import re
import h5py
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score

### For every component of an NMF result: a sheet of its top images, and how well it picks out
### handheld tools among THINGS images (whose file names give the object, so the tool labels are exact).
TOOLS = set('''axe chisel crowbar drill file hammer hatchet hoe icepick jackhammer mallet pickax pitchfork pliers rake ratchet saw scraper
screwdriver shears shovel sickle sledgehammer trowel wire_cutters wrench chainsaw blowtorch tool machete pocketknife knife scalpel scissors
tweezers nail_clippers clipper razor needle paintbrush brush broom mop squeegee duster dustpan plunger flyswatter comb hairbrush toothbrush
spatula whisk ladle tongs peeler grater cleaver corkscrew eggbeater rolling sifter scoop skewer slicer fork spoon chopsticks silverware pen
pencil marker crayon chalk highlighter quill stapler ruler magnifier magnifying_glass screw soldering'''.split())


def concept(n):
    c = re.sub(r'^(unique|shared)_(\d+rep_)?(THINGS\+?|THINGSplus)_?(kmeans_\d+_)?', '', n)
    return re.sub(r'\d+$', '', re.sub(r'(_p\d+)?\.(jpg|png)$', '', c))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Top-image sheets and THINGS tool scores for each NMF component')
    parser.add_argument('--consensus', required=True, help='A subjNN_consensus_kK.csv file')
    parser.add_argument('--out', required=True, help='Output folder')
    parser.add_argument('--n_images', default=12, type=int)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.basename(args.consensus).replace('.csv', '')
    meta = pd.read_csv('/home/jovyan/shared/stimuli/task-images_metadata.csv')
    row = pd.Series(np.arange(len(meta)), index=meta.image_name)
    h5 = h5py.File('/home/jovyan/shared/stimuli/task-images_stimuli.h5', 'r')['images']
    lab = pd.read_csv('./labels/all_image_labels.csv').set_index('image_name')

    cons = pd.read_csv(args.consensus)
    names = cons.image_name.values
    cols = [c for c in cons.columns if c != 'image_name']
    P = cons[cols].values
    things = np.array(['THINGS' in n for n in names])
    con = np.array([concept(n) if t else '' for n, t in zip(names, things)])
    is_tool = np.isin(con, list(TOOLS)) & things
    L = lab.loc[names]
    rows = []
    for k, c in enumerate(cols):
        p = P[:, k]
        top20 = np.argsort(-np.where(things, p, -np.inf))[:20]
        top50 = np.argsort(-p)[:50]
        rows.append({'comp': c, 'things_tool_auc': roc_auc_score(is_tool[things], p[things]), 'things_top20_tool_pct': 100 * is_tool[top20].mean(),
                     **{'top50_%s_pct' % l: 100 * L[l].values[top50].mean() for l in ('food', 'utensil', 'handheld_tool')},
                     'top_things': ', '.join(con[top20[:6]])})
    scores = pd.DataFrame(rows)
    scores.to_csv('%s/%s_tool_scores.csv' % (args.out, tag), index=False)

    T, N = 120, args.n_images
    sheet = Image.new('RGB', (N * T + 70, len(cols) * (T + 4)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for k, c in enumerate(cols):
        d.text((4, k * (T + 4) + T // 2 - 6), c, fill=(240, 240, 240))
        for j, i in enumerate(np.argsort(-P[:, k])[:N]):
            im = Image.open(io.BytesIO(h5[row[names[i]]].tobytes())).convert('RGB'); im.thumbnail((T - 4, T - 4))
            sheet.paste(im, (70 + j * T + (T - im.width) // 2, k * (T + 4) + (T - im.height) // 2))
    sheet.save('%s/%s_top_images.jpg' % (args.out, tag), quality=85)
    print('THINGS images %d, of which tools %d' % (things.sum(), is_tool.sum()))
    print(scores.sort_values('things_tool_auc', ascending=False).head(5).round(2).to_string(index=False))
