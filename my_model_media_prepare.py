import json
import re
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps


def text_clean(text):
    text = re.sub(r'⟨[^⟩]*⟩|https?://\S+|\b[\w.+-]+@[\w.-]+\.[a-zA-Z]+', ' ', str(text or ''))
    return re.sub(r'\s+', ' ', text).strip()


def select_media(bundle, data, output):
    target = output / 'media_selection.joblib'
    if target.exists():
        return joblib.load(target)
    people = set(bundle['pairs']['person'])
    own = {}
    for person in sorted(people):
        path = data / 'posts' / f'{person}.json'
        if path.exists():
            for post in json.loads(path.read_text(encoding='utf-8'))['posts']:
                if isinstance(post.get('author'), dict) and post['author'].get('code') == person:
                    own[(person, post['urn'])] = post.get('postedDateTimestamp') or 0
    images = defaultdict(list)
    allowed = {'post_image', 'article_image', 'document_cover', 'video_poster'}
    with (data / 'media/manifest.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key = row.get('author'), row.get('post')
            if key not in own or row.get('from_reshared_post'):
                continue
            if row['kind'] not in allowed:
                continue
            path = data / 'media' / row['file']
            if not path.is_file() or row.get('bytes', 0) < 1000:
                continue
            value = dict(file=row['file'], post=row['post'], timestamp=own[key])
            images[row['author']].append(value)
    for person, rows in images.items():
        chosen = []
        for row in sorted(rows, key=lambda x: (-x['timestamp'], x['post'], x['file'])):
            if row['post'] not in {x['post'] for x in chosen} and row['file'] not in {x['file'] for x in chosen}:
                chosen.append(row)
            if len(chosen) == 2:
                break
        images[person] = chosen
    selected = dict(images=dict(images))
    joblib.dump(selected, target)
    print(f'Media selection: {len(images)} people with images', flush=True)
    return selected


def clip_vectors(selection, bundle, data, model_path, output):
    import torch
    from transformers import CLIPModel, CLIPTokenizerFast
    target = output / 'clip_vectors.joblib'
    torch.set_num_threads(4)
    model = CLIPModel.from_pretrained(model_path, local_files_only=True).eval()
    model.requires_grad_(False)
    tokenizer = CLIPTokenizerFast.from_pretrained(model_path, local_files_only=True)
    files = sorted({row['file'] for rows in selection['images'].values() for row in rows})
    cache = output / 'clip_cache'
    cache.mkdir(exist_ok=True)
    missing = [file for file in files if not (cache / (Path(file).stem + '.npy')).exists()]
    started = time.monotonic()
    mean = np.array([.48145466, .4578275, .40821073], dtype=np.float32)
    std = np.array([.26862954, .26130258, .27577711], dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(missing), 16):
            pixels, batch = [], []
            for file in missing[start:start + 16]:
                try:
                    with Image.open(data / 'media' / file) as source:
                        im = ImageOps.exif_transpose(source).convert('RGB')
                        size = (224, int(224 * im.height / im.width)) if im.width <= im.height else (int(224 * im.width / im.height), 224)
                        im = im.resize(size, Image.Resampling.BICUBIC)
                        left, top = (im.width - 224) // 2, (im.height - 224) // 2
                        im = im.crop((left, top, left + 224, top + 224))
                        pixels.append(((np.asarray(im, dtype=np.float32) / 255 - mean) / std).transpose(2, 0, 1))
                        batch.append(file)
                except (OSError, ValueError) as error:
                    print(f"Skipping image {file}: {error}", flush=True)
            if pixels:
                value = model.get_image_features(pixel_values=torch.tensor(np.stack(pixels)))
                if not isinstance(value, torch.Tensor):
                    value = value.pooler_output
                vectors = torch.nn.functional.normalize(value, dim=1).numpy()
                for file, vector in zip(batch, vectors):
                    np.save(cache / (Path(file).stem + '.npy'), vector, allow_pickle=False)
            if start % 160 == 0:
                remaining = (time.monotonic() - started) / max(start + 16, 1) * max(len(missing) - start - 16, 0) / 60
                print(f'CLIP {min(start + 16, len(missing))}/{len(missing)}, about {remaining:.1f} min remaining', flush=True)
        texts = list(dict.fromkeys(text_clean(x) for x in bundle['messages']))
        themes = ['a business presentation', 'a software screenshot', 'an infographic with charts', 'a professional conference',
                  'an advertisement for a product', 'a recruitment advertisement', 'a training course', 'an engineering project',
                  'a research poster', 'a group at a business meeting', 'a landscape', 'a motivational quote']
        embeddings = []
        for start in range(0, len(texts + themes), 32):
            encoded = tokenizer((texts + themes)[start:start + 32], padding=True, truncation=True, max_length=77, return_tensors='pt')
            value = model.get_text_features(**encoded)
            if not isinstance(value, torch.Tensor):
                value = value.pooler_output
            embeddings.extend(torch.nn.functional.normalize(value, dim=1).numpy())
    result = dict(images={file: np.load(cache / (Path(file).stem + '.npy'), allow_pickle=False) for file in files if (cache / (Path(file).stem + '.npy')).exists()},
                  messages=dict(zip(texts, embeddings[:len(texts)])), themes=np.array(embeddings[len(texts):]))
    joblib.dump(result, target)
