import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize

from my_model_signals_features import Neighbours


def neighbour_features(pairs, vectors, posts, fit):
    values = np.full((len(pairs), 18), np.nan, dtype=np.float32)
    quality = np.full((len(pairs), 3), np.nan, dtype=np.float32)
    outside = np.setdiff1d(np.arange(len(pairs)), fit)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=2026)
    splits = [(fit, outside)]
    splits += [(fit[a], fit[b]) for a, b in splitter.split(fit, pairs.iloc[fit]['label'], pairs.iloc[fit]['person'])]
    for ref, held in splits:
        model = Neighbours().fit(pairs.iloc[ref], vectors[ref])
        values[held] = model.transform(pairs.iloc[held], vectors[held])
        quality[held] = neighbour_quality(pairs.iloc[held], vectors[held], pairs.iloc[ref], vectors[ref])
    eligible = fit[posts[fit] > 0]
    limits = dict(similarity25=float(np.nanquantile(quality[eligible, 0], .25)),
                  effective25=float(np.nanquantile(quality[eligible, 1], .25)))
    return values, quality, limits


def neighbour_quality(pairs, vectors, references, reference_vectors):
    def stats(query, reference):
        result = np.zeros((len(query), 2), dtype=np.float32)
        result[:, 0] = np.nan
        reference = reference[np.linalg.norm(reference, axis=1) > 0]
        if not len(reference):
            return result
        k = min(50, len(reference))
        for start in range(0, len(query), 256):
            block = query[start:start + 256]
            scores = block @ reference.T
            nearest = np.partition(scores, len(reference) - k, axis=1)[:, -k:]
            weights = np.maximum(nearest, 0) ** 2
            effective = weights.sum(axis=1) ** 2 / np.maximum((weights ** 2).sum(axis=1), 1e-12)
            result[start:start + len(block)] = np.column_stack([nearest.max(axis=1), effective])
            missing = np.linalg.norm(block, axis=1) == 0
            result[start:start + len(block)][missing] = [np.nan, 0]
        return result

    query = pairs[['person', 'campaign']].reset_index(drop=True)
    refs = references[['person', 'campaign']].reset_index(drop=True)
    assert not set(query['person']) & set(refs['person'])
    first = query.drop_duplicates('person').index.to_numpy()
    ref_first = refs.drop_duplicates('person').index.to_numpy()
    global_values = stats(vectors[first], reference_vectors[ref_first])
    positions = dict(zip(query.iloc[first]['person'], range(len(first))))
    global_values = global_values[[positions[person] for person in query['person']]]
    valid = np.linalg.norm(reference_vectors, axis=1) > 0
    counts = refs.loc[valid, 'campaign'].value_counts()
    local = query['campaign'].map(counts).fillna(0).to_numpy(dtype=np.float32)
    local = np.where(np.linalg.norm(vectors, axis=1) > 0, local, 0)
    return np.column_stack([global_values, local])


def bm25_history(bundle, embeddings, posts, matcher, indices):
    pairs = bundle['pairs'].iloc[indices].reset_index(drop=True)
    queries = matcher.vectorizer.transform([bundle['messages'][i] for i in indices])
    queries.data[:] = 1
    X = np.full((len(indices), 9), np.nan, dtype=np.float32)
    X[:, -1] = 0
    for person, local_ids in pairs.groupby('person', sort=False).indices.items():
        vectors = posts[person]
        if not len(vectors):
            continue
        documents = matcher.bm25(bundle['histories'][person])
        for local in local_ids:
            i = indices[local]
            lexical = (documents @ queries[local].T).toarray().ravel()
            dense = vectors @ embeddings['message'][i]
            chosen = np.argsort(-lexical, kind='stable')[:3]
            dense_order = np.argsort(-dense, kind='stable')[:3]
            mean = normalize(vectors[chosen].mean(axis=0).reshape(1, -1))[0]
            X[local] = [mean @ embeddings['message'][i], mean @ embeddings['profile'][i],
                        lexical[chosen].mean(), lexical[chosen].max(), dense[chosen].mean(), dense[chosen].min(),
                        len(set(chosen) & set(dense_order)) / len(chosen), len(chosen) / 3, 1]
    return X
