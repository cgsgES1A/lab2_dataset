import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit


def comparison_pairs(labels, campaigns):
    left, right = [], []
    for campaign in np.unique(campaigns):
        positive = np.flatnonzero((campaigns == campaign) & (labels == 1))
        negative = np.flatnonzero((campaigns == campaign) & (labels == 0))
        if len(positive) and len(negative):
            left.append(np.repeat(positive, len(negative)))
            right.append(np.tile(negative, len(positive)))
    return np.concatenate(left), np.concatenate(right)


def expected_memberships(rows, numeric, memberships, codes, n):
    fields = numeric[['has_title', 'has_industry', 'has_country', 'has_profile']].copy()
    fields['channel'] = rows.first_channel
    fields['campaign'] = codes
    group = pd.MultiIndex.from_frame(fields).factorize()[0]
    fields['audience'] = np.searchsorted([1, 7, 9], numeric.followers_log.fillna(0))
    fields['active'] = numeric.n_own_posts.fillna(0) > 0
    fields['manager'] = numeric.title_manager + numeric.title_senior > 0
    detail = pd.MultiIndex.from_frame(fields).factorize()[0]

    def average(keys, fit, held, prior=None):
        matrix = sparse.csr_matrix((np.ones(len(fit)), (keys[fit], np.arange(len(fit)))),
                                   shape=(keys.max() + 1, len(fit)))
        count = np.bincount(keys[fit], minlength=matrix.shape[0])[keys[held], None]
        total = (matrix @ memberships[fit])[keys[held]]
        if prior is None:
            return total / np.maximum(1, count)
        return (total + 20 * prior) / (20 + count)

    if len(rows) == n:
        people = np.random.default_rng(907).permutation(rows.person.unique())
        masks = [rows.person.isin(part).to_numpy() for part in np.array_split(people, 3)]
    else:
        masks = [np.arange(len(rows)) >= n]
    result = np.zeros_like(memberships)
    for mask in masks:
        fit, held = np.flatnonzero(~mask), np.flatnonzero(mask)
        prior = average(codes, fit, held)
        typical = average(group, fit, held, prior)
        result[held] = average(detail, fit, held, typical)
    return result


def campaign_matrix(bank, fit, query=None, indices=None):
    rows = bank.pairs.iloc[fit].drop(columns='label')
    numeric = bank.bundle['numeric'].iloc[fit]
    n = len(rows)
    if query is not None:
        target = query.pairs.iloc[indices]
        assert not set(rows.person) & set(target.person)
        rows = pd.concat([rows, target[rows.columns]])
        numeric = pd.concat([numeric, query.bundle['numeric'].iloc[indices]])
    rows = rows.reset_index(drop=True)
    numeric = numeric.reset_index(drop=True)
    codes, names = pd.factorize(rows.campaign)
    people, users = pd.factorize(rows.person)
    members = np.zeros((len(users), len(names)))
    members[people, codes] = 1
    other = members[people]
    other[np.arange(len(rows)), codes] = 0
    expected = expected_memberships(rows, numeric, other, codes, n)
    features = .35 * np.column_stack([other, other - expected])
    return sparse.csr_matrix(features if query is None else features[n:])


def fit_campaigns(bank, fit, scores, folds):
    matrix = campaign_matrix(bank, fit)
    rows = bank.pairs.iloc[fit]
    codes = pd.factorize(rows.campaign)[0]
    groups = pd.MultiIndex.from_arrays([codes, folds]).factorize()[0]
    left, right = comparison_pairs(rows.label.to_numpy(), groups)
    offset = 5 * scores
    n = len(rows)

    def loss(weights):
        values = offset + matrix @ weights
        gap = values[left] - values[right]
        delta = (expit(gap) - 1) / len(left)
        grad = matrix.T @ (np.bincount(left, delta, n) - np.bincount(right, delta, n))
        return np.logaddexp(-gap, 0).mean() + .005 * (weights @ weights), grad + .01 * weights

    result = minimize(loss, np.zeros(matrix.shape[1]), method='L-BFGS-B', jac=True,
                      options={'maxiter': 200, 'ftol': 1e-11})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x
