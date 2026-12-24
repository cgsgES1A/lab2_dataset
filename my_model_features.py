import csv
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from kairos_outreach import features

MODELS = json.loads(Path(__file__).with_name('pretrained.json').read_text(encoding='utf-8'))
REVISION = MODELS['sentence']['revision']


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_model(name, folder):
    model = MODELS[name]
    url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}"
    folder.mkdir(parents=True, exist_ok=True)
    for filename, expected in model['sha256'].items():
        path = folder / filename
        if path.is_file() and checksum(path) == expected:
            continue
        print(f"Downloading {model['repository']}/{filename}", flush=True)
        temp = path.with_suffix(path.suffix + '.part')
        for attempt in range(3):
            try:
                with urllib.request.urlopen(f'{url}/{filename}', timeout=120) as response, temp.open('wb') as stream:
                    for block in iter(lambda: response.read(1024 * 1024), b''):
                        stream.write(block)
                if checksum(temp) != expected:
                    raise OSError(f'Checksum mismatch for {filename}')
                temp.replace(path)
                break
            except OSError:
                temp.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)


def clean_text(text):
    return re.sub(r'⟨(PERSON|ORG|AUTHOR)_\w+⟩', r'⟨\1⟩', str(text or ''))


def load_pairs(data, test=False):
    with (Path(data) / 'pairs.csv').open(encoding='utf-8') as stream:
        if test:
            rows = [{k: v for k, v in row.items() if k != 'label'}
                    for row in csv.DictReader(stream) if row['split'] == 'test']
        else:
            rows = [row for row in csv.DictReader(stream) if row['split'] in ('train', 'val')]
    pairs = pd.DataFrame(rows)
    pairs['first_step'] = pairs['first_step'].astype(int)
    split = json.loads((Path(data) / 'split.json').read_text(encoding='utf-8'))['parts']
    assert pairs['pair'].is_unique
    assert pairs.groupby('person')['split'].nunique().max() == 1
    if test:
        assert len(pairs) == 2727 and set(pairs.person) == set(split['test'])
        return pairs
    pairs['label'] = pairs['label'].astype(int)
    for part, expected in [('train', (7131, 22129, 514)), ('val', (892, 2639, 59))]:
        subset = pairs[pairs['split'] == part]
        assert (subset['person'].nunique(), len(subset), int(subset['label'].sum())) == expected
        assert set(subset['person']) == set(split[part])
    return pairs


def profile_text(profile):
    values = [profile.get('headline', ''), profile.get('summary', '')]
    for item in profile.get('fullPositions') or profile.get('position') or []:
        values.extend(str(item.get(key) or '') for key in ('title', 'description', 'companyIndustry'))
    for item in profile.get('skills') or []:
        values.append(item.get('name', '') if isinstance(item, dict) else str(item))
    return clean_text('\n'.join(values))


def baseline_features(pairs, people, posts, data):
    people = people.set_index('person')
    authors = people.index[people['has_profile'] == 1]
    profiles = pd.DataFrame({person: features.profile_columns(person, data) for person in authors}).T
    history = features.post_columns(posts)
    result = pd.DataFrame(index=pairs.index)
    for channel in ['email', 'linkedin_invite', 'linkedin_message']:
        result[f'first_{channel}'] = (pairs['first_channel'] == channel).astype(int)
    result['first_step'] = pd.to_numeric(pairs['first_step'], errors='coerce')
    title = pairs['lead_title'].fillna('')
    result['has_title'] = (title.str.strip() != '').astype(int)
    result['title_len'] = title.str.len()
    result['title_senior'] = title.str.contains(features.SENIOR).astype(int)
    result['title_manager'] = title.str.contains(features.MANAGER).astype(int)
    for field in ['industry', 'country']:
        result[f'has_{field}'] = (pairs[f'lead_{field}'].fillna('').str.strip() != '').astype(int)
    for kind in ['corporate', 'free', 'none']:
        result[f'email_{kind}'] = (pairs['lead_email'] == kind).astype(int)
    result['has_profile'] = pairs['person'].map(people['has_profile']).fillna(0).astype(int)
    result = result.join(pairs[['person']].join(profiles, on='person').drop(columns='person'))
    result = result.join(pairs[['person']].join(history, on='person').drop(columns='person'))
    return result.astype(float)


def load_inputs(data, output, test=False):
    data, output = Path(data), Path(output)
    pairs = load_pairs(data, test)
    people = pd.read_csv(data / 'people.csv')
    people = people[people['person'].isin(set(pairs['person']))].copy()
    profiles, histories, post_rows = {}, {}, []
    for person in sorted(pairs['person'].unique()):
        histories[person] = []
        path = data / 'authors' / f'{person}.json'
        if not path.exists():
            assert not int(people.set_index('person').loc[person, 'has_profile'])
            profiles[person] = ''
            continue
        feed_path = data / 'posts' / f'{person}.json'
        profiles[person] = profile_text(json.loads(path.read_text(encoding='utf-8')))
        feed = json.loads(feed_path.read_text(encoding='utf-8'))
        assert feed['author'] == person
        for post in feed['posts']:
            owner = post.get('author')
            own = isinstance(owner, dict) and owner.get('code') == person
            row = dict(author=person, own=own,
                       posted_at=post.get('postedDateTimestamp'), content_type=post.get('contentType'),
                       reactions=post.get('totalReactionCount') or 0,
                       comments=post.get('commentsCount') or 0, reposts=post.get('repostsCount') or 0,
                       text_len=len(post.get('text') or ''))
            post_rows.append(row)
            text = clean_text(post.get('text'))
            if own and text.strip():
                histories[person].append((post.get('postedDateTimestamp') or 0, text))
        histories[person].sort(key=lambda row: row[0])
    posts = pd.DataFrame(post_rows)
    numeric = baseline_features(pairs, people, posts, data)
    first = pairs.set_index('pair')[['first_step', 'first_channel']].to_dict('index')
    messages = {}
    with (data / 'sequences.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            if record['pair'] not in first:
                continue
            contact = first[record['pair']]
            selected = [step for step in record['steps']
                        if int(step['step']) == contact['first_step'] and step['channel'] == contact['first_channel']]
            if not selected:
                selected = sorted([step for step in record['steps']
                                   if step['channel'] == contact['first_channel'] and not step.get('branch')],
                                  key=lambda step: int(step['step']))
            step = selected[0] if selected else {}
            messages[record['pair']] = clean_text((step.get('subject') or '') + '\n' + (step.get('text') or ''))
    assert set(messages) == set(pairs['pair'])
    person_texts = [clean_text('\n'.join([row.lead_title, row.lead_industry,
                    profiles[row.person]])) for row in pairs.itertuples()]
    message_texts = [messages[pair] for pair in pairs['pair']]
    histories = {person: [text for _, text in rows] for person, rows in histories.items()}
    bundle = dict(pairs=pairs, numeric=numeric, profiles=person_texts, messages=message_texts, histories=histories)
    joblib.dump(bundle, output / 'inputs.joblib')
    return bundle


class Encoder:
    def __init__(self, model_path, cache):
        self.model_path = model_path
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)

    def path(self, text):
        key = hashlib.sha256(('sentence-minilm-multilingual-v1|' + REVISION + '|' + text).encode()).hexdigest()
        return self.cache / f'{key}.npy'

    def encode(self, texts):
        missing = list(dict.fromkeys(text for text in texts if text.strip() and not self.path(text).exists()))
        print(f'Embeddings: {len(texts)} texts, {len(missing)} uncached', flush=True)
        if missing:
            import torch
            from transformers import AutoModel, AutoTokenizer
            torch.set_num_threads(4)
            tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
            model = AutoModel.from_pretrained(self.model_path, local_files_only=True).eval()
            model.requires_grad_(False)
            pending, owners, weights = [], [], []
            sums, totals, remaining = {}, {}, {}
            started = time.monotonic()

            def flush():
                if not pending:
                    return
                inputs = tokenizer.pad(pending, padding=True, return_tensors='pt')
                with torch.inference_mode():
                    hidden = model(**inputs).last_hidden_state
                    mask = inputs['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                    pooled = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).numpy()
                for owner, weight, vector in zip(owners, weights, pooled):
                    sums[owner] += vector * weight
                    totals[owner] += weight
                    remaining[owner] -= 1
                    if remaining[owner] == 0:
                        value = sums.pop(owner) / totals.pop(owner)
                        value /= max(np.linalg.norm(value), 1e-12)
                        np.save(self.path(owner), value, allow_pickle=False)
                        del remaining[owner]
                pending.clear()
                owners.clear()
                weights.clear()

            for number, text in enumerate(missing):
                ids = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
                if not ids:
                    np.save(self.path(text), np.zeros(384, dtype=np.float32), allow_pickle=False)
                    continue
                sums[text] = np.zeros(384, dtype=np.float32)
                totals[text] = 0
                remaining[text] = (len(ids) + 125) // 126
                for start in range(0, len(ids), 126):
                    chunk = [tokenizer.cls_token_id, *ids[start:start + 126], tokenizer.sep_token_id]
                    pending.append(dict(input_ids=chunk, attention_mask=[1] * len(chunk), token_type_ids=[0] * len(chunk)))
                    owners.append(text)
                    weights.append(len(chunk) - 2)
                    if len(pending) == 16:
                        flush()
                if (number + 1) % 500 == 0:
                    elapsed = time.monotonic() - started
                    remaining_minutes = elapsed / (number + 1) * (len(missing) - number - 1) / 60
                    print(f'Encoded {number + 1}/{len(missing)}, remaining about {remaining_minutes:.1f} min', flush=True)
            flush()
            assert not remaining
            del model
        result = np.zeros((len(texts), 384), dtype=np.float32)
        for index, text in enumerate(texts):
            if text.strip():
                result[index] = np.load(self.path(text), allow_pickle=False)
        return result


def prepare_embeddings(bundle, args):
    basic = args.cache / 'embeddings.joblib'
    posts = args.context_cache / 'post_vectors.joblib'
    if basic.exists() and posts.exists():
        return
    prepare_model('sentence', args.encoder)
    encoder = Encoder(args.encoder, args.cache / 'embeddings_cache')
    if not basic.exists():
        profiles = encoder.encode(bundle['profiles'])
        messages = encoder.encode(bundle['messages'])
        joblib.dump(dict(profile=profiles, message=messages), basic)
    if not posts.exists():
        histories = bundle['histories']
        texts = list(dict.fromkeys(text for history in histories.values() for text in history))
        lookup = dict(zip(texts, encoder.encode(texts)))
        vectors = {person: np.array([lookup[text] for text in history], dtype=np.float32).reshape(-1, 384)
                   for person, history in histories.items()}
        joblib.dump(vectors, posts)


def arguments(training=False):
    import argparse

    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=root / 'data')
    parser.add_argument('--results', type=Path, default=root / 'model_artifacts')
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('--clip', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--output', '--predictions', type=Path)
    parser.add_argument('--split', choices=['val', 'both'], default='both')
    if training:
        parser.add_argument('--cv', action='store_true')
    options = parser.parse_args()
    r = options.results
    if options.output is None:
        options.output = r / 'val.csv' if options.split == 'val' else root / 'results/predictions/my_predictions.csv'
    options.model = options.model or r / 'final_model.joblib'
    return options, feature_args(options)


def feature_args(options, test=False):
    from types import SimpleNamespace

    r = options.results / 'test' if test else options.results
    weights = options.results / 'pretrained'
    return SimpleNamespace(data=options.data, test=test, cache=r / 'my_model', rank_cache=r / 'my_model_ranker',
        context_cache=r / 'my_model_context', professional_cache=r / 'my_model_professional',
        media_cache=r / 'my_model_media', correction_cache=r / 'my_model_correction',
        stability_cache=r / 'my_model_stability',
        encoder=options.encoder or weights / 'sentence', clip=options.clip or weights / 'clip')


def prepare_inputs(args):
    from my_model_ranker_features import behaviour_features
    from my_model_media_prepare import select_media, clip_vectors

    for folder in [args.cache, args.rank_cache, args.context_cache, args.professional_cache,
                   args.media_cache, args.correction_cache, args.stability_cache]:
        folder.mkdir(parents=True, exist_ok=True)
    path = args.cache / 'inputs.joblib'
    bundle = joblib.load(path) if path.exists() else load_inputs(args.data, args.cache, args.test)
    assert set(bundle['pairs']['split']) == ({'test'} if args.test else {'train', 'val'})
    assert ('label' in bundle['pairs']) != args.test
    prepare_embeddings(bundle, args)
    path = args.rank_cache / 'behaviour.joblib'
    if not path.exists():
        joblib.dump(behaviour_features(args.data, bundle), path)
    if not (args.media_cache / 'visual_inputs.joblib').exists():
        selection = select_media(bundle, args.data, args.media_cache)
        if not (args.media_cache / 'clip_vectors.joblib').exists():
            prepare_model('clip', args.clip)
            clip_vectors(selection, bundle, args.data, args.clip, args.media_cache)
    return bundle
