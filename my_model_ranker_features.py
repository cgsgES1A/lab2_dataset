import json
from pathlib import Path

import numpy as np
import pandas as pd


def behaviour_features(data, bundle):
    rows = {}
    people = bundle['pairs']['person']
    numeric = bundle['numeric'].set_index(people).groupby(level=0).first()
    for person in sorted(people.unique()):
        if not numeric.loc[person, 'has_profile']:
            rows[person] = {}
            continue
        feed = json.loads((Path(data) / 'posts' / f'{person}.json').read_text(encoding='utf-8'))
        assert feed['author'] == person
        posts = [post for post in feed['posts'] if isinstance(post.get('author'), dict)
                 and post['author'].get('code') == person]
        row = {}
        rows[person] = row
        if not posts:
            continue
        reactions = np.array([post.get('totalReactionCount') or 0 for post in posts], dtype=float)
        comments = np.array([post.get('commentsCount') or 0 for post in posts], dtype=float)
        reposts = np.array([post.get('repostsCount') or 0 for post in posts], dtype=float)
        for name, values in [('reactions', reactions), ('comments', comments), ('reposts', reposts)]:
            row[f'engagement_{name}_median'] = np.log1p(np.median(values))
            row[f'engagement_{name}_q90'] = np.log1p(np.quantile(values, .9))
            row[f'engagement_{name}_zero_share'] = np.mean(values == 0)
        row['engagement_reactions_iqr'] = np.log1p(np.quantile(reactions, .75) - np.quantile(reactions, .25))
        row['engagement_top3_share'] = np.sort(reactions)[-3:].sum() / max(reactions.sum(), 1)
        followers = np.expm1(numeric.loc[person, 'followers_log'])
        row['engagement_per_follower'] = np.log1p(reactions.mean() / (followers + 1))
    frame = pd.DataFrame.from_dict(rows, orient='index').reindex(people).reset_index(drop=True)
    return frame.astype(float)


def post_table(bank):
    if hasattr(bank, 'post_table'):
        return bank.post_table
    numeric = bank.bundle['numeric']
    rows = []
    for i in np.flatnonzero(~bank.pairs.person.duplicated() & numeric.has_profile.eq(1)):
        person = bank.pairs.person.iat[i]
        path = bank.args.data / 'posts' / f'{person}.json'
        followers = round(np.expm1(numeric.followers_log.iat[i])) if pd.notna(numeric.followers_log.iat[i]) else 0
        bucket = max(0, followers).bit_length()
        for post in json.loads(path.read_text(encoding='utf-8'))['posts']:
            if (post.get('author') or {}).get('code') == person:
                rows.append((person, bucket, post.get('contentType') or 'other', len(post.get('text') or ''),
                             post.get('totalReactionCount') or 0, post.get('commentsCount') or 0,
                             post.get('repostsCount') or 0))
    bank.post_table = pd.DataFrame(rows, columns=['person', 'bucket', 'format', 'length', 'react', 'comment', 'repost'])
    return bank.post_table


def peer_medians(group, owner, train, values):
    n = owner.max() + 1
    keys, unit = np.unique(group * n + owner, return_inverse=True)
    groups = keys // n
    own = np.bincount(unit[train], minlength=len(keys))
    size = np.bincount(group[train], minlength=groups.max() + 1)
    count = size[groups] - own
    authors = np.bincount(groups[own > 0], minlength=len(size))[groups] - (own > 0)
    offset = np.cumsum(size) - size
    start = np.cumsum(own) - own
    row = np.arange(train.sum())
    medians = []
    for column in values[train].T:
        order = np.lexsort((column, group[train]))
        ids = unit[train][order]
        by_author = np.argsort(ids, kind='stable')
        ids = ids[by_author]
        before = by_author - offset[groups[ids]] - (row - start[ids])

        def other_value(k):
            skip = np.bincount(ids[before <= k[ids]], minlength=len(keys))
            return column[order[np.minimum(offset[groups] + k + skip, len(order) - 1)]]

        medians.append(.5 * (other_value(count // 2) + other_value(np.maximum(0, (count - 1) // 2))))
    return np.column_stack(medians)[unit], (count[unit] >= 30) & (authors[unit] >= 8)


def relative_activity(bank, fit, query):
    posts = post_table(bank)
    if query is not bank:
        posts = pd.concat([posts[posts.person.isin(bank.pairs.person.iloc[fit])], post_table(query)])
    owner, people = pd.factorize(posts.person)
    train = posts.person.isin(bank.pairs.person.iloc[fit]).to_numpy()
    raw = posts[['react', 'comment', 'repost']].to_numpy(float)
    values = np.log1p(raw)
    bucket = posts.bucket.to_numpy()
    kind = pd.MultiIndex.from_frame(posts[['bucket', 'format']]).factorize()[0]
    detail = kind * 5 + np.searchsorted([1, 151, 501, 1201], posts.length, side='right')
    missing = np.ones(len(posts), bool)
    reference = np.empty_like(values)
    for group in [detail, kind, bucket, bucket // 2, np.zeros(len(posts), int)]:
        medians, enough = peer_medians(group, owner, train, values)
        reference[missing & enough] = medians[missing & enough]
        missing &= ~enough
        if not missing.any():
            break
    assert not missing.any()
    diff = values - reference
    size = np.bincount(owner)[:, None]
    total = np.column_stack([np.bincount(owner, weights=col) for col in diff.T])
    order = np.lexsort((-raw.sum(1), owner))
    peak = diff[order[np.r_[True, np.diff(owner[order]) != 0]]]
    change = np.abs(total / size - (total - peak) / np.maximum(size - 1, 1))
    change[size[:, 0] == 1] = np.nan
    features = np.column_stack([total / (size + 5), change, size == 1])
    return pd.DataFrame(features, index=people).reindex(query.pairs.person).to_numpy()
