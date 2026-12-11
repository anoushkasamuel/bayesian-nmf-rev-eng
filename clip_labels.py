import numpy as np
import pandas as pd
import h5py
import io
import os
import argparse
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

### Zero-shot CLIP category scores for each stimulus image (continuous, like salience ratings)
CATEGORIES = {
    'food': ['food', 'a meal', 'a dish of food', 'fruit or vegetables', 'baked goods or dessert'],
    ### 'tool' here means utensils you eat food with, not hand tools or cooking tools
    'tool': ['a fork', 'a spoon', 'a table knife', 'chopsticks', 'cutlery'],
    'food_tool': ['food with a fork', 'a spoon in a bowl of food', 'a plate of food with a knife and fork', 'someone eating with chopsticks', 'a person eating food with cutlery'],
    'face': ['a face', 'a close-up of a person\'s face'],
    'body': ['a person', 'people', 'a human body'],
    'animal': ['an animal'],
    'place': ['a place', 'a landscape', 'a building', 'a room interior', 'a street scene'],
    'text': ['text', 'words or letters', 'a sign with writing'],
    'vehicle': ['a vehicle'],
    'plant': ['a plant or flower'],
    'object': ['an object', 'a household object'],
    'abstract': ['an abstract shape', 'a geometric pattern', 'a texture'],
}

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='CLIP zero-shot labels for LAION-fMRI stimuli')
    parser.add_argument('--images_csv', default='./ventral_visual_data_shared/subj1_images.csv', type=str, help='Images to label (image_name column)')
    parser.add_argument('--stimuli', default='/home/jovyan/shared/stimuli/task-images_stimuli.h5', type=str)
    parser.add_argument('--metadata', default='/home/jovyan/shared/stimuli/task-images_metadata.csv', type=str)
    parser.add_argument('--model', default='openai/clip-vit-large-patch14', type=str)
    parser.add_argument('--out', default='./labels/clip_scores.csv', type=str)
    parser.add_argument('--emb', default='./labels/clip_image_emb.npy', type=str, help='Cached image embeddings; reused when present so only the text prompts are recomputed')
    args = parser.parse_args()

    names = pd.read_csv(args.images_csv).image_name
    meta = pd.read_csv(args.metadata)
    ### h5 images are stored in metadata row order
    h5_idx = pd.Series(np.arange(len(meta)), index=meta.image_name)[names].values

    model = CLIPModel.from_pretrained(args.model).eval()
    proc = CLIPProcessor.from_pretrained(args.model)
    torch.set_grad_enabled(False)

    ### One text embedding per category: mean of its normalized prompt embeddings
    text_emb = []
    for cat, prompts in CATEGORIES.items():
        t = model.get_text_features(**proc(text=['a photo of %s.' % p for p in prompts], return_tensors='pt', padding=True)).pooler_output  # projected embeddings in transformers 5
        t = t / t.norm(dim=-1, keepdim=True)
        t = t.mean(0); text_emb.append(t / t.norm())
    text_emb = torch.stack(text_emb)

    ### Image embeddings are the slow part; cache them so changing categories only reruns the text side
    if os.path.exists(args.emb):
        img_emb = torch.from_numpy(np.load(args.emb))
        assert img_emb.shape[0] == len(names), 'cached embeddings do not match the image list'
    else:
        stim = h5py.File(args.stimuli, 'r')['images']
        ### Save progress every 640 images, and resume from it, so an interrupted run loses little
        partial = args.emb.replace('.npy', '_partial.npy')
        img_emb = [torch.from_numpy(np.load(partial))] if os.path.exists(partial) else []
        done = img_emb[0].shape[0] if img_emb else 0
        if done:
            print('Resuming after %d images' % done, flush=True)
        for start in range(done, len(names), 32):
            imgs = [Image.open(io.BytesIO(stim[i].tobytes())).convert('RGB') for i in h5_idx[start:start + 32]]
            v = model.get_image_features(**proc(images=imgs, return_tensors='pt')).pooler_output
            img_emb.append(v / v.norm(dim=-1, keepdim=True))
            print('%d / %d' % (min(start + 32, len(names)), len(names)), flush=True)
            if (start // 32) % 20 == 19:
                img_emb = [torch.cat(img_emb)]
                np.save(partial, img_emb[0].numpy())
        img_emb = torch.cat(img_emb)
        np.save(args.emb, img_emb.numpy())
        if os.path.exists(partial):
            os.remove(partial)
    sims = (img_emb @ text_emb.T).numpy()

    ### Softmax over categories with CLIP's logit scale gives a probability per category
    logits = sims * model.logit_scale.exp().item()
    probs = np.exp(logits - logits.max(1, keepdims=True)); probs /= probs.sum(1, keepdims=True)

    out = pd.DataFrame(probs, columns=['p_%s' % c for c in CATEGORIES])
    out.insert(0, 'image_name', names.values)
    out.insert(1, 'dataset', meta.set_index('image_name').dataset[names].values)
    for j, c in enumerate(CATEGORIES):
        out['sim_%s' % c] = sims[:, j]
    out['top_category'] = np.array(list(CATEGORIES))[probs.argmax(1)]
    out.to_csv(args.out, index=False)
    print(out.top_category.value_counts())
