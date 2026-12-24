import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from threadpoolctl import threadpool_limits


def rank_percentiles(scores, campaigns):
    return pd.Series(scores).groupby(np.asarray(campaigns)).rank(method='average', pct=True).to_numpy()


def predict(model, X):
    if model['kind'] == 'hist':
        return model['model'].predict_proba(X)[:, 1]
    return model['model'].predict(xgb.DMatrix(X, nthread=4), output_margin=True)


def predict_base(saved, data, indices):
    if saved['type'] == 'single':
        return predict(saved['model'], data.matrices[saved['variant']][indices]).astype(float)
    campaigns = data.pairs.iloc[indices]['campaign']
    a, b = [rank_percentiles(predict_base(member, data, indices), campaigns) for member in saved['members']]
    if saved['type'] == 'reliability':
        weight = saved['weight'] * np.where(data.reliable[indices], 1, saved['fallback'])
        return np.round(a + (data.posts[indices] > 0) * weight * (b - a), 12)
    assert saved['type'] == 'blend'
    left, right = saved['weights']
    return np.round(left * a + right * b, 12)


def predict_core(saved, bank, indices, fit, base, matrix, query):
    from contextual_features import neighbour_predictions

    assert saved['fit_people'] == sorted(set(bank.pairs.iloc[fit]['person']))
    assert not set(bank.pairs.iloc[fit]['person']) & set(query.pairs.iloc[indices]['person'])
    gate = query.gate[indices]
    quality = predict(saved['quality'], np.column_stack([query.quality[indices], base])).astype(float)
    history = predict(saved['history'], np.column_stack([query.history[indices], base])).astype(float)
    old = 4 * base + .5 * gate * quality
    new = 4 * base + .5 * gate * history
    short = query.short[indices]
    stable = old + .25 * short * (new - old)
    knn = neighbour_predictions(bank, fit, query, indices)
    campaigns = query.pairs.iloc[indices]['campaign'].to_numpy()
    a, b = rank_percentiles(stable, campaigns), rank_percentiles(knn, campaigns)
    previous = a + .3 * short * (b - a)
    main, gaps = audience_ranks(saved['rankers'], bank, fit, query, indices, matrix)
    blended = np.round(.75 * main + .25 * rank_percentiles(previous, campaigns), 12)
    score, correction, adaptive = combine_scores(bank, fit, query, indices, blended)
    text = saved['text'].predict(query.texts[indices], campaigns)
    result = np.round(score + correction + .09 * text, 12)
    history_score = adjust_history(saved, bank, fit, query, indices, matrix, main, gaps, result)
    return np.round(history_score + adaptive, 12)


def adjust_scores(saved, bank, fit, query, indices, scores):
    from my_model_campaigns import campaign_matrix
    from my_model_posting import posting_score

    with threadpool_limits(1):
        graph = campaign_matrix(bank, fit, query, indices)
        shift = graph @ saved['campaigns'] / 5
        posts = posting_score(saved['posting'], query, indices)
    return np.round(np.round(scores + posts, 12) + shift, 12)


def predict_final(saved, bank, indices, fit, base, matrix, query=None):
    query = bank if query is None else query
    scores = predict_core(saved, bank, indices, fit, base, matrix, query)
    return adjust_scores(saved, bank, fit, query, indices, scores)


def combine_scores(bank, fit, query, indices, blended):
    from robust import activity_scores, campaign_similarity, group_scores

    train = bank.pairs.iloc[fit]
    target = query.pairs.iloc[indices]
    train_numeric = bank.bundle['numeric'].iloc[fit]
    query_numeric = query.bundle['numeric'].iloc[indices]

    def rank(values):
        return rank_percentiles(values, target.campaign)

    words = campaign_similarity(train, target)
    people, users = pd.factorize(bank.pairs.person)
    folds = np.random.default_rng(20261224).integers(0, 3, size=len(users))[people[fit]]
    profile, contact, presence, correction, adaptive = group_scores(train, target, train_numeric, query_numeric, folds)
    activity = activity_scores(train, target, train_numeric, query_numeric)
    score = .6 * blended + .1 * rank(words) + .15 * (profile + contact)
    score = .9 * score + .1 * presence
    return np.round(.9 * score + .1 * rank(activity), 12), correction, adaptive


def write_predictions(options, model, bank, train, val, scores):
    from contextual_features import ContextBank
    from my_model_features import feature_args
    from my_model_short_history import test_data
    from robust import ranking_matrix

    frame = pd.DataFrame({'pair': bank.pairs.iloc[val].pair.to_numpy(), 'score': scores})
    if options.split == 'both':
        query = ContextBank(feature_args(options, test=True))
        assert not set(query.pairs.person) & set(bank.pairs.person)
        indices = np.arange(len(query.pairs))
        data = test_data(model, bank, train, query)
        base = predict_base(model['base'], data, indices)
        matrix = ranking_matrix(bank, train, query)
        predictions = predict_final(model, bank, indices, train, base, matrix, query)
        test = pd.DataFrame({'pair': query.pairs.pair.to_numpy(), 'score': predictions})
        frame = pd.concat([frame, test], ignore_index=True)
    assert frame.pair.is_unique and np.isfinite(frame.score).all()
    options.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(options.output, index=False)
    print(f'Written {len(frame)} predictions to {options.output}', flush=True)


def main():
    from my_model_features import arguments
    from contextual_features import ContextBank
    from my_model_short_history import fold_data
    from robust import ranking_matrix

    options, args = arguments()
    if not options.model.is_file():
        raise FileNotFoundError(f'Model not found: {options.model}. Run python my_model.py first.')
    model = joblib.load(options.model)
    if model.get('version') != 9:
        raise ValueError('Run python my_model.py to train the current model.')
    with threadpool_limits(limits=4):
        bank = ContextBank(args)
        train = np.flatnonzero(bank.pairs.split.eq('train'))
        val = np.flatnonzero(bank.pairs.split.eq('val'))
        base = predict_base(model['base'], fold_data(bank, train, 'full'), val)
        scores = predict_final(model, bank, val, train, base, ranking_matrix(bank, train))
        write_predictions(options, model, bank, train, val, scores)


def audience_ranks(models, bank, fit, query, indices, matrix):
    from robust import audience_sample, ranking_matrix, without_audience

    campaigns = query.pairs.campaign.iloc[indices]

    def ranks(model, data):
        scores = model.predict(xgb.DMatrix(data, nthread=4))
        return rank_percentiles(scores, campaigns)

    gaps = []
    for seed, full, masked in models:
        if seed is not None:
            rows = audience_sample(bank, fit, seed)
            matrix = ranking_matrix(bank, rows, None if bank is query else query)
        data = matrix[indices]
        rank = ranks(full, data)
        if seed is None:
            main = rank
        gaps.append(ranks(masked, without_audience(query, data)) - rank)
    return main, np.array(gaps)


def adjust_history(saved, bank, fit, query, indices, matrix, main, gaps, result):
    from my_model_ranker_features import relative_activity
    from robust import audience_features, audience_matrix

    activity = relative_activity(bank, fit, query)[indices]
    campaigns = query.pairs.campaign.iloc[indices]
    data = matrix[indices]
    short_scores = []
    for model, features in zip(saved['short_rankers'], [data, np.column_stack([data, activity[:, :3]])]):
        scores = model.predict(xgb.DMatrix(features, nthread=4))
        change = rank_percentiles(scores, campaigns) - main
        short_scores.append(np.round(result + .3645 * change, 12))
    core, context, _ = audience_features(query, indices, activity, gaps)
    center, scale, weights = saved['audience']
    delta = audience_matrix(core, context, center, scale) @ weights / 4
    posts = query.posts[indices]
    short = query.short[indices] * (short_scores[1] - short_scores[0])
    middle = .5 * ((posts >= 6) & (posts <= 20)) * delta.clip(-.14, .14)
    return np.round(result + short + middle, 12)


if __name__ == '__main__':
    main()
