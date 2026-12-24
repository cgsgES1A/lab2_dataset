import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from my_model_features import prepare_inputs
from my_model_media_features import visual_inputs
from my_model_professional_features import inputs
from my_model_suitability_features import fixed_inputs
from stability_features import history_features
from robust import outreach_features, recipient_texts


class ContextBank:
    def __init__(self, args):
        self.args = args
        self.bundle = prepare_inputs(args)
        self.pairs = self.bundle['pairs']
        self.posts = np.array([len(self.bundle['histories'][p]) for p in self.pairs['person']])
        self.short = (self.posts >= 1) & (self.posts <= 5)
        self.engagement = joblib.load(args.rank_cache / 'behaviour.joblib').filter(regex='^engagement_')
        self.embeddings = joblib.load(args.cache / 'embeddings.joblib')
        profiles = pd.DataFrame(self.embeddings['profile']).groupby(self.pairs['person'].to_numpy()).transform('mean')
        self.profiles = normalize(profiles.to_numpy()).astype(np.float32)
        self.professional = inputs(self.bundle, args.data, args.professional_cache)
        self.visual = visual_inputs(self.bundle, args.media_cache)
        self.quality = fixed_inputs(self)
        self.gate = self.quality[:, -2] * self.quality[:, -1]
        self.history = np.column_stack([self.quality, history_features(self)]).astype(np.float32)
        self.outreach, self.references, self.details = outreach_features(self)
        self.texts = recipient_texts(self)


def neighbour_predictions(bank, fit, query, held):
    pairs = bank.pairs
    assert not set(pairs.iloc[fit]['person']) & set(query.pairs.iloc[held]['person'])
    profiles = bank.profiles
    rows = pairs.iloc[fit].groupby('person', sort=True).indices
    refs = [fit[ids] for ids in rows.values()]
    first = np.array([ids[0] for ids in refs])
    valid = np.linalg.norm(profiles[first], axis=1) > 0
    first = first[valid]
    refs = [ids for ids, keep in zip(refs, valid) if keep]
    labels = pairs['label'].to_numpy()
    rates = np.array([labels[ids].mean() for ids in refs])
    prior = float(rates.mean())
    result = np.full(len(held), prior)
    maximum = min(120, len(first))
    for start in range(0, len(held), 256):
        ids = held[start:start + 256]
        similarities = query.profiles[ids] @ profiles[first].T
        nearest = np.argpartition(-similarities, maximum - 1, axis=1)[:, :maximum]
        for local, i in enumerate(ids):
            if np.linalg.norm(query.profiles[i]) == 0:
                continue
            people = nearest[local]
            weights = (np.maximum(similarities[local, people], 0) ** 2).astype(float)
            order = np.argsort(-weights, kind='stable')
            chosen = order[:20]
            result[start + local] = (weights[chosen] @ rates[people[chosen]] + 5 * prior) / (weights[chosen].sum() + 5)
    return result
