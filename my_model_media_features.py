import joblib
import numpy as np

from my_model_media_prepare import text_clean


def visual_inputs(bundle, output):
    pairs = bundle['pairs']
    path = output / 'visual_inputs.joblib'
    if path.exists():
        saved = joblib.load(path)
        assert saved['pair_order'] == pairs['pair'].tolist()
        return saved['X']
    selection = joblib.load(output / 'media_selection.joblib')
    clip = joblib.load(output / 'clip_vectors.joblib')
    X = np.full((len(pairs), 29), np.nan, dtype=np.float32)
    for person, indices in pairs.groupby('person', sort=False).indices.items():
        vectors = [clip['images'][row['file']] for row in selection['images'].get(person, []) if row['file'] in clip['images']]
        X[indices, -2:] = [len(vectors), bool(vectors)]
        if vectors:
            vectors = np.array(vectors)
            themes = vectors @ clip['themes'].T
            diversity = float(vectors[0] @ vectors[1]) if len(vectors) > 1 else np.nan
            for i in indices:
                similarity = vectors @ clip['messages'][text_clean(bundle['messages'][i])]
                X[i, :27] = np.r_[similarity.max(), similarity.mean(), themes.max(axis=0), themes.mean(axis=0), diversity]
    joblib.dump(dict(X=X, pair_order=pairs['pair'].tolist()), path)
    return X
