import joblib
import numpy as np
from sklearn.preprocessing import normalize


def history_features(bank):
    path = bank.args.stability_cache / 'fixed_features.joblib'
    if path.exists():
        pack = joblib.load(path)
        assert pack['pair_order'] == bank.pairs['pair'].tolist()
        return pack['blocks']['history']
    embeddings = bank.embeddings
    post_vectors = joblib.load(bank.args.context_cache / 'post_vectors.joblib')
    size = len(bank.pairs)
    history = np.full((size, 10), np.nan, dtype=np.float32)
    for person, ids in bank.pairs.groupby('person', sort=False).indices.items():
        posts = post_vectors[person]
        n = len(posts)
        history[ids, 0] = np.log1p(n)
        history[ids, -1] = n == 1
        if not n:
            continue
        mean = posts.mean(axis=0)
        normalized = normalize(mean.reshape(1, -1))[0]
        coherence = (n * float(mean @ mean) - 1) / (n - 1) if n > 1 else np.nan
        for i in ids:
            similarities = posts @ embeddings['message'][i]
            shrunk = [normalize((n * mean + k * embeddings['profile'][i]).reshape(1, -1))[0] @ embeddings['message'][i] for k in [5, 20]]
            history[i, 1:9] = [coherence, normalized @ embeddings['profile'][i], similarities.mean(),
                               similarities.std(), similarities.max(), np.sort(similarities)[-3:].mean(), *shrunk]
    joblib.dump(dict(blocks=dict(history=history), pair_order=bank.pairs['pair'].tolist()), path)
    return history
