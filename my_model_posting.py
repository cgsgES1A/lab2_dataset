import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def post_tables(bank, indices):
    part = bank.pairs.split.iloc[indices[0]]
    if not hasattr(bank, 'posting'):
        bank.posting = {}
    if part in bank.posting:
        return bank.posting[part]
    mask = bank.pairs.split.eq(part)
    people = bank.pairs.person[mask]
    audience = bank.bundle['numeric'].followers_log[mask].groupby(people).first()
    events, posts = [], []
    for person in people.unique():
        if not person.startswith('AUTHOR_'):
            continue
        path = bank.args.data / 'posts' / f'{person}.json'
        feed = json.loads(path.read_text(encoding='utf-8'))
        dates = []
        for post in feed['posts']:
            if (post.get('author') or {}).get('code') != person or not post.get('postedDateTimestamp'):
                continue
            day = post['postedDateTimestamp'] / 86400000
            dates.append(day)
            text = post.get('text') or ''
            posts.append((person, day, post.get('contentType'), post.get('totalReactionCount') or 0,
                          post.get('commentsCount') or 0, len(text), len(post.get('mentions') or []),
                          int('?' in text), int(bool(post.get('resharedPost')))))
        times = np.sort(dates)
        gaps = np.diff(times)
        for j, day in enumerate(times):
            age = day - times[:j]
            past = gaps[:j]
            tail = past[-5:]
            values = [j, day - times[0], *(int((age < k).sum()) for k in (3, 7, 30, 90, 365)),
                      *(past[-k] if j >= k else np.nan for k in (1, 2, 3)),
                      np.mean(past) if j else np.nan, np.std(past) if j else np.nan,
                      np.mean(tail) if j else np.nan, np.std(tail) if j else np.nan, day % 7, day % 1]
            target = int(gaps[j] <= 30) if j < len(gaps) else -1
            events.append((person, day, target, values))
    history = pd.DataFrame(events, columns=['person', 'day', 'target', 'values'])
    frame = pd.DataFrame(posts, columns='person time fmt react comments length mentions question reshared'.split())
    frame = frame.sort_values(['person', 'time'])
    frame['aud'] = frame.person.map(audience)
    frame['year'] = pd.to_datetime(frame.time, unit='D').dt.year
    frame['log'] = np.log1p(frame.comments)
    bank.posting[part] = history, frame
    return history, frame


def comment_features(posts):
    fields = ['aud', 'react', 'fmt', 'year', 'length', 'reshared', 'mentions', 'question']
    return pd.get_dummies(posts[fields], columns=['fmt']).astype(float)


def fit_posting(bank, fit):
    rows = bank.pairs.iloc[fit]
    history, posts = post_tables(bank, fit)
    events = history[history.person.isin(rows.person) & history.target.ge(0)]
    speed = HistGradientBoostingClassifier(learning_rate=.07, max_leaf_nodes=8, l2_regularization=10,
                                           max_iter=70, min_samples_leaf=100, early_stopping=False, random_state=42)
    speed.fit(np.stack(events['values']), events.target)
    posts = posts[posts.person.isin(rows.person)]
    comments = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=9, learning_rate=.07,
                                            min_samples_leaf=100, l2_regularization=10, early_stopping=False, random_state=42)
    comments.fit(comment_features(posts), posts.log)
    last = history[history.target.eq(-1)].set_index('person').day
    dates = rows.person.map(last).dropna()
    reference = {key: np.sort(values.to_numpy()) for key, values in dates.groupby(rows.campaign)}
    return speed, comments, reference


def posting_score(models, query, indices):
    speed, comments, reference = models
    rows = query.pairs.iloc[indices]
    history, posts = post_tables(query, indices)
    posts = posts[posts.person.isin(rows.person)]
    if not len(posts):
        return np.zeros(len(rows))
    design = comment_features(posts).reindex(columns=comments.feature_names_in_, fill_value=0)
    dev = posts.log - comments.predict(design)
    counts = dev.groupby(posts.person).agg(['sum', 'size'])
    excess = counts['sum'] / (counts['size'] + 5)
    result = .10 * rows.person.map(excess).fillna(0).to_numpy()
    last = history[history.target.eq(-1)].set_index('person').reindex(rows.person)
    active = last.day.notna().to_numpy()
    probability = np.zeros(len(rows))
    probability[active] = speed.predict_proba(np.stack(last['values'][active]))[:, 1]
    for campaign, group in rows.groupby('campaign').indices.items():
        dates = reference.get(campaign, [])
        n = len(dates)
        if n < 2:
            continue
        ix = group[active[group]]
        day = last.day.to_numpy()[ix]
        lo, hi = np.quantile(dates, [.90, .95])
        rank = (np.searchsorted(dates, day, 'left') + np.searchsorted(dates, day, 'right') - n) / (2 * n) + .5
        change = 30 / (30 + hi - lo) * (rank ** 2 - 1 / 3) * n / (n + 20)
        result[ix] += .15 * change * np.clip(2 * probability[ix], .3, 1.5)
    return result
