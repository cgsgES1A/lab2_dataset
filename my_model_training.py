from collections import Counter

import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from my_model_campaigns import comparison_pairs, fit_campaigns
from my_model_posting import fit_posting
from my_model_short_history import fold_data
from my_model_ranker_features import relative_activity
from predict import audience_ranks, predict_base
from robust import TextRanker, audience_features, audience_matrix, audience_sample, ranking_matrix, without_audience

SEEDS = [42, 73, 123]


class LexicalMatcher:
    def fit(self, bundle, indices):
        people = set(bundle['pairs'].iloc[indices]['person'])
        corpus = list(dict.fromkeys([bundle['profiles'][index] for index in indices]
                      + [text for person in sorted(people) for text in bundle['histories'][person]]))
        self.vectorizer = TfidfVectorizer(min_df=2, max_features=30000, sublinear_tf=True)
        self.vectorizer.fit(corpus)
        analyzer = self.vectorizer.build_analyzer()
        lengths = [len(analyzer(text)) for text in corpus]
        self.average_length = max(float(np.mean(lengths)), 1.0)
        document_frequency = (len(corpus) + 1) * np.exp(1 - self.vectorizer.idf_) - 1
        self.idf = np.log1p((len(corpus) - document_frequency + 0.5) / (document_frequency + 0.5))
        return self

    def bm25(self, texts):
        analyzer = self.vectorizer.build_analyzer()
        vocabulary = self.vectorizer.vocabulary_
        rows, columns, values = [], [], []
        for row, text in enumerate(texts):
            terms = analyzer(text)
            counts = Counter(vocabulary[term] for term in terms if term in vocabulary)
            length = len(terms) / self.average_length
            for column, count in counts.items():
                rows.append(row)
                columns.append(column)
                values.append(self.idf[column] * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * length)))
        return sparse.csr_matrix((values, (rows, columns)), shape=(len(texts), len(vocabulary)))

    def transform(self, bundle, indices):
        pairs = bundle['pairs'].iloc[indices]
        profile_texts = [bundle['profiles'][index] for index in indices]
        queries = self.vectorizer.transform([bundle['messages'][index] for index in indices])
        profiles = self.vectorizer.transform(profile_texts)
        binary_queries = queries.copy()
        binary_queries.data[:] = 1
        profile_bm25 = self.bm25(profile_texts)
        result = np.zeros((len(indices), 8), dtype=np.float32)
        result[:, 0] = np.asarray(profiles.multiply(queries).sum(axis=1)).ravel()
        result[:, 1] = np.asarray(profile_bm25.multiply(binary_queries).sum(axis=1)).ravel()
        history_vectors = {}
        for local, person in enumerate(pairs['person']):
            texts = bundle['histories'][person]
            if not texts:
                continue
            if person not in history_vectors:
                history_vectors[person] = self.vectorizer.transform(texts), self.bm25(texts)
            vectors, bm25 = history_vectors[person]
            cosine = (vectors @ queries[local].T).toarray().ravel()
            lexical = (bm25 @ binary_queries[local].T).toarray().ravel()
            result[local, 2:5] = [cosine.max(), cosine.mean(), np.sort(cosine)[-3:].mean()]
            result[local, 5:8] = [lexical.max(), lexical.mean(), np.sort(lexical)[-3:].mean()]
        return result


def campaign_weights(labels, campaigns):
    frame = pd.DataFrame({'label': labels, 'campaign': campaigns})
    positive = frame.groupby('campaign')['label'].transform('sum').to_numpy()
    negative = frame.groupby('campaign')['label'].transform('size').to_numpy() - positive
    weights = np.where(np.asarray(labels) == 1, negative, positive).astype(float)
    return weights / weights.mean()


def pair_loss(labels, campaigns):
    left, right = comparison_pairs(labels, campaigns)
    factor = len(labels) / (2 * len(left))

    def objective(scores, _):
        scores = np.asarray(scores).reshape(-1)
        probability = expit(scores[left] - scores[right])
        gradient = (probability - 1) * factor
        curvature = probability * (1 - probability) * factor
        first = np.bincount(left, weights=gradient, minlength=len(labels)) - np.bincount(right, weights=gradient, minlength=len(labels))
        second = np.bincount(left, weights=curvature, minlength=len(labels)) + np.bincount(right, weights=curvature, minlength=len(labels))
        return first, second

    return objective


def fit_single(X, labels, campaigns, hist=False):
    if hist:
        weights = campaign_weights(labels, campaigns)
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=.03, max_leaf_nodes=15,
                    min_samples_leaf=100, max_bins=63, l2_regularization=10, early_stopping=False, random_state=42)
        model.fit(X, labels, sample_weight=weights)
        return dict(kind='hist', model=model)
    parameters = dict(tree_method='hist', device='cpu', nthread=4, max_depth=3, eta=.03,
                      min_child_weight=30, reg_lambda=30, subsample=.9, colsample_bytree=.7,
                      max_bin=64, seed=42, disable_default_eval_metric=True, objective='reg:squarederror', base_score=0.0)
    objective = pair_loss(labels, campaigns)
    matrix = xgb.DMatrix(X, label=labels, nthread=4)
    model = xgb.train(parameters, matrix, num_boost_round=250, obj=objective)
    return dict(kind='xgb', model=model)


def cv_splits(pairs, train, seed):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    data = pairs.iloc[train]
    splits = []
    for a, b in splitter.split(train, data.label, data.person):
        assert not set(data.person.iloc[a]) & set(data.person.iloc[b])
        splits.append((train[a], train[b]))
    return splits


def fit_correction(X, labels, campaigns, scores, gate, rounds, penalty, min_weight):
    objective = pair_loss(labels, campaigns)
    offset = 4 * scores

    def residual(predictions, matrix):
        first, second = objective(offset + gate * np.asarray(predictions).reshape(-1), matrix)
        return first * gate, second * gate ** 2

    parameters = dict(tree_method='hist', device='cpu', nthread=4, max_depth=2, eta=.03,
                      min_child_weight=min_weight, reg_lambda=penalty, subsample=1, colsample_bytree=1,
                      max_bin=64, seed=42, objective='reg:squarederror', base_score=0, disable_default_eval_metric=True)
    matrix = xgb.DMatrix(np.column_stack([X, scores]), label=labels, nthread=4)
    model = xgb.train(parameters, matrix, num_boost_round=rounds, obj=residual)
    return dict(kind='xgb', model=model)


def train_base(data, fit):
    pairs = data.pairs.iloc[fit]
    labels = pairs['label'].to_numpy()
    campaigns = pairs['campaign'].to_numpy()

    def single(variant, hist=False):
        model = fit_single(data.matrices[variant][fit], labels, campaigns, hist)
        return dict(type='single', variant=variant, model=model)

    def blend(first, second, weight):
        return dict(type='blend', members=[first, second], weights=[weight, 1 - weight])

    base = blend(single('full'), single('full', hist=True), .75)
    base = dict(type='reliability', members=[base, single('knn_profile')], weight=.65, fallback=.5)
    base = blend(single('bm253'), base, .25)
    base = blend(single('pro_roles'), base, .1)
    return blend(single('extra_visual'), base, .1)


def train_core(bank, fit, base, scores, folds):
    pairs = bank.pairs.iloc[fit]
    groups = pd.MultiIndex.from_arrays([pairs['campaign'], folds]).factorize()[0]
    labels = pairs['label'].to_numpy()
    gate = bank.gate[fit]
    quality = fit_correction(bank.quality[fit], labels, groups, scores, gate, 80, 30, 10)
    history = fit_correction(bank.history[fit], labels, groups, scores, gate, 160, 100, 30)
    matrix = ranking_matrix(bank, fit)
    model = train_rankers(bank, fit, matrix)
    model.update(base=base, text=TextRanker().fit(bank, fit), quality=quality, history=history,
                 fit_people=sorted(set(pairs.person)))
    return model, matrix


def train_adjustments(model, bank, fit, scores, folds):
    assert np.isfinite(scores).all() and (folds >= 0).all()
    with threadpool_limits(1):
        model['campaigns'] = fit_campaigns(bank, fit, scores, folds)
        model['posting'] = fit_posting(bank, fit)


def guide(bank, fit, key):
    path = bank.args.correction_cache / f'guide_{key}.joblib'
    if path.exists():
        pack = joblib.load(path)
        assert np.array_equal(pack['indices'], fit)
        assert pack['training_threads'] == 4
        return pack['score'], pack['folds']
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=2028)
    scores = np.full(len(fit), np.nan)
    folds = np.full(len(fit), -1)
    pairs = bank.pairs.iloc[fit]
    for number, (a, b) in enumerate(splitter.split(fit, pairs['label'], pairs['person'])):
        assert not set(pairs.iloc[a]['person']) & set(pairs.iloc[b]['person'])
        print(f'Nested base {key}: {number + 1}/2', flush=True)
        data = fold_data(bank, a, indices=fit)
        base = train_base(data, a)
        scores[b], folds[b] = predict_base(base, data, b), number
    assert np.isfinite(scores).all() and (folds >= 0).all()
    joblib.dump(dict(indices=fit, score=scores, folds=folds, training_threads=4), path)
    return scores, folds


def train_ranker(bank, matrix, fit, seed=42, regularized=False):
    campaigns = bank.pairs.campaign.to_numpy()
    rows = fit[campaigns[fit].argsort(kind='stable')]
    labels = bank.pairs.iloc[rows].label.to_numpy()
    objective = pair_loss(labels, campaigns[rows])
    params = dict(tree_method='hist', nthread=4, max_depth=3, eta=.03, min_child_weight=30,
                  reg_lambda=60 if regularized else 30, subsample=.9,
                  colsample_bytree=1. if regularized else .9, max_bin=64, seed=seed,
                  disable_default_eval_metric=True, objective='reg:squarederror', base_score=0.)
    return xgb.train(params, xgb.DMatrix(matrix[rows], label=labels, nthread=4),
                     num_boost_round=200, obj=objective)


def audience_rankers(bank, fit, matrix):
    models = []
    for seed in [None, *SEEDS]:
        rows = audience_sample(bank, fit, seed)
        data = matrix if seed is None else ranking_matrix(bank, rows)
        full = train_ranker(bank, data, rows, seed or 42)
        masked = train_ranker(bank, without_audience(bank, data), rows, seed or 42)
        models.append((seed, full, masked))
    return models


def train_audience(bank, fit):
    pairs = bank.pairs.iloc[fit]
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=2028)
    parts = []
    groups = []
    for fold, (a, b) in enumerate(splitter.split(fit, pairs.label, pairs.person)):
        train, held = fit[a], fit[b]
        assert not set(pairs.person.iloc[a]) & set(pairs.person.iloc[b])
        matrix = ranking_matrix(bank, train)
        models = audience_rankers(bank, train, matrix)
        main, gaps = audience_ranks(models, bank, train, bank, held, matrix)
        activity = relative_activity(bank, train, bank)[held]
        parts.append((main, *audience_features(bank, held, activity, gaps)))
        groups.append(bank.pairs.iloc[held][['campaign', 'label']].assign(fold=fold))
    main, core, context, known = [np.concatenate(values) for values in zip(*parts)]
    center = np.nanmean(context[known], axis=0)
    scale = np.maximum(np.nanstd(context[known], axis=0), .1)
    data = np.column_stack([main, audience_matrix(core, context, center, scale)])
    rows = pd.concat(groups, ignore_index=True)
    codes = pd.MultiIndex.from_frame(rows[['campaign', 'fold']]).factorize()[0]
    left, right = comparison_pairs(rows.label.to_numpy(), codes)

    def loss(weights):
        scores = data @ weights
        gap = scores[left] - scores[right]
        delta = (expit(gap) - 1) / len(left)
        grad = data.T @ (np.bincount(left, delta, len(rows)) - np.bincount(right, delta, len(rows)))
        grad[1:] += 2 * weights[1:]
        return np.logaddexp(-gap, 0).mean() + np.sum(weights[1:] ** 2), grad

    initial = np.zeros(data.shape[1])
    initial[0] = 3
    result = minimize(loss, initial, method='L-BFGS-B', jac=True, options={'maxiter': 80, 'ftol': 1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    return center, scale, result.x[1:]


def train_rankers(bank, fit, matrix):
    activity = relative_activity(bank, fit, bank)
    short = [train_ranker(bank, data, fit, regularized=True)
             for data in [matrix, np.column_stack([matrix, activity[:, :3]])]]
    return dict(short_rankers=short, rankers=audience_rankers(bank, fit, matrix), audience=train_audience(bank, fit))
