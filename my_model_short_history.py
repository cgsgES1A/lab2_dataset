from types import SimpleNamespace

import joblib
import numpy as np

from my_model_context_features import bm25_history, neighbour_features, neighbour_quality
from my_model_signals_features import Neighbours


def fold_data(bank, fit, key=None, indices=None, matcher=None):
    from my_model_training import LexicalMatcher

    if indices is None:
        indices = np.arange(len(bank.pairs))
    pairs = bank.pairs.iloc[indices].reset_index(drop=True)
    people = sorted(set(pairs.iloc[fit]['person']))
    path = bank.args.context_cache / f'fold_{key}.joblib'
    if key is not None and path.exists():
        saved = joblib.load(path)
        assert saved['fit_people'] == people
        assert saved['pairs'] == pairs.pair.tolist()
        return assemble(bank, indices, **saved['features'])
    if matcher is None:
        matcher = LexicalMatcher().fit(bank.bundle, indices[fit])
    vectors = joblib.load(bank.args.context_cache / 'post_vectors.joblib')
    knn, confidence, limits = neighbour_features(pairs, bank.profiles[indices], bank.posts[indices], fit)
    features = dict(lexical=matcher.transform(bank.bundle, indices),
                    history=bm25_history(bank.bundle, bank.embeddings, vectors, matcher, indices),
                    knn=knn, confidence=confidence, limits=limits)
    if key is not None:
        joblib.dump(dict(fit_people=people, pairs=pairs.pair.tolist(), features=features), path)
    return assemble(bank, indices, **features)


def test_data(model, bank, fit, query):
    ref = bank.pairs.iloc[fit]
    indices = np.arange(len(query.pairs))
    matcher = model['matcher']
    lexical = matcher.transform(query.bundle, indices)
    vectors = joblib.load(query.args.context_cache / 'post_vectors.joblib')
    history = bm25_history(query.bundle, query.embeddings, vectors, matcher, indices)
    neighbours = Neighbours().fit(ref, bank.profiles[fit])
    knn = neighbours.transform(query.pairs, query.profiles)
    quality = neighbour_quality(query.pairs, query.profiles, ref, bank.profiles[fit])
    return assemble(query, indices, lexical, history, knn, quality, model['limits'])


def assemble(bank, indices, lexical, history, knn, confidence, limits):
    pairs = bank.pairs.iloc[indices].reset_index(drop=True)
    numeric = bank.bundle['numeric'].iloc[indices].to_numpy(dtype=float)
    reliable = ((confidence[:, 0] >= limits['similarity25']) &
                (confidence[:, 1] >= limits['effective25']) & (confidence[:, -1] >= 10))
    full = np.column_stack([numeric, bank.engagement.iloc[indices], lexical])
    bm253 = np.column_stack([full, history])
    matrices = dict(full=full, bm253=bm253, knn_profile=np.column_stack([full, knn]),
                    pro_roles=np.column_stack([bm253, bank.professional['roles'][indices]]),
                    extra_visual=np.column_stack([bm253, bank.visual[indices]]))
    return SimpleNamespace(pairs=pairs, matrices=matrices, posts=bank.posts[indices], reliable=reliable, limits=limits)
