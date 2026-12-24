import json
import re

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfTransformer, TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def content_words(text):
    tokens = re.findall(r'[^\W\d_]{3,}', re.sub('⟨[^⟩]+⟩', ' ', text.lower()))
    return ' '.join(word for word in tokens if word not in ENGLISH_STOP_WORDS)


def words(text):
    return set(re.findall(r'\w{2,}', re.sub('⟨[^⟩]+⟩', ' ', str(text or '')).lower()))


def overlap(a, b):
    return len(a & b) / len(a | b) if a and b else np.nan


def clean(value):
    return re.sub(r'⟨[^⟩]*⟩|https?://\S+', ' ', str(value or '')).lower().strip()


def contracts(jobs, current):
    if not jobs:
        return [np.nan] * 19
    kinds = [clean(job.get('employmentType')) for job in jobs]
    active = [clean(job.get('employmentType')) for job in current]
    counts = np.unique([k for k in kinds if k], return_counts=True)[1]
    result = [0, 0, np.nan, np.nan, np.nan]
    if len(counts):
        shares = counts / counts.sum()
        result = [len(counts), counts.sum(), max(shares), -sum(shares * np.log(shares)), sum(counts >= 2)]
    result.extend([sum(a != b for a, b in zip(kinds, kinds[1:])), sum(bool(k) for k in active)])
    for word in ['full', 'part', 'contract', 'self', 'freelance', 'intern']:
        result.extend([sum(word in k for k in kinds), any(word in k for k in active)])
    return result


def person_features(person, data):
    path = data / 'authors' / f'{person}.json'
    if not path.exists():
        return [np.nan] * 14, (set(), set(), set()), '', ([np.nan] * 21, '')
    profile = json.loads(path.read_text(encoding='utf-8'))
    jobs = profile.get('fullPositions') or profile.get('position') or []
    current = [j for j in jobs if not (j.get('end') or {}).get('year')]
    job = (current or jobs or [{}])[0]
    years = [(j.get('start') or {}).get('year') for j in jobs]
    years = [y for y in years if y]
    first = min(years, default=np.nan)
    size = re.findall('[0-9]+', str(job.get('companyStaffCountRange') or '').replace(',', ''))
    headline = words(profile.get('headline'))
    titles = words(' '.join(str(j.get('title') or '') for j in current))
    industries = words(' '.join(str(j.get('companyIndustry') or '') for j in current))
    career = [max(years, default=np.nan) - first, sum(bool(j.get('description')) for j in jobs),
              bool(profile.get('isCreator')), int(size[0]) if size else np.nan, len(current), len(headline), first]
    raw = json.loads((data / 'posts' / f'{person}.json').read_text(encoding='utf-8'))
    own = [s for s in raw['posts'] if (s.get('author') or {}).get('code') == person]
    texts = ' '.join(s.get('text') or '' for s in own)
    tags = re.findall(r'⟨((?:ORG|AUTHOR|PERSON)_\d+)⟩', texts)
    references = ' '.join(tag for tag in tags if tag != person)
    service = ' '.join(clean(item.get('title')) for item in profile.get('volunteering') or [])
    articles = ' '.join(clean(s[key].get('title')) for s in own for key in ['article', 'entity'] if s.get(key))
    work = contracts(jobs, current)
    lengths = [len(service.split()), len(articles.split())] if jobs else [np.nan, np.nan]
    lines = [content_words(line) for post in own for line in (post.get('text') or '').splitlines() if line.strip()]
    posts = ' '.join(' '.join(dict.fromkeys(lines)).split()[:220])
    details = work + lengths, posts
    if not own:
        return career + [np.nan] * 7, (titles, headline, industries), references, details
    comments = np.array([s.get('commentsCount') or 0 for s in own])
    reactions = sum(s.get('totalReactionCount') or 0 for s in own)
    likes = sum(s.get('likeCount') or 0 for s in own)
    latest = max(s.get('postedDateTimestamp') or 0 for s in own)
    activity = [comments.sum() / (reactions + 5), pd.Timestamp(latest, unit='ms').year if latest else np.nan,
                np.mean(comments >= 2), np.mean([bool(s.get('mentions')) for s in own]),
                np.mean([bool(s.get('resharedPost')) for s in own]),
                len(set(re.findall(r'⟨(?:PERSON|AUTHOR)_\d+⟩', texts))), (reactions - likes) / (reactions + 10)]
    return career + activity, (titles, headline, industries), references, details


def extra_features(pairs, messages, data):
    records = {u: person_features(u, data) for u in sorted(set(pairs.person))}
    profiles, offers, roles = [], [], []
    for row, text in zip(pairs.itertuples(), messages):
        values, (titles, headline, industries), _, _ = records[row.person]
        title, industry, query = words(row.lead_title), words(row.lead_industry), words(text)
        profiles.append([*values[:6], overlap(title, titles), *values[6:]])
        offers.append([len(text), len(query), text.count('⟨'), text.count('⟨QUOTE⟩'), text.count('⟨RECIPIENT⟩'),
                       text.count('⟨RECIPIENT_ORG⟩'), text.count('?'), overlap(title, query),
                       overlap(headline, query), overlap(titles, query)])
        roles.append([len(title), len(industry), overlap(industry, industries), bool(title & {'founder', 'owner', 'ceo', 'cofounder'}),
                      bool(title & {'vice', 'vp', 'president'}), bool(title & {'head', 'director', 'lead'}),
                      bool(title & {'sales', 'business', 'account'}), bool(title & {'marketing', 'media', 'brand'})])
    matrix = np.column_stack([profiles, offers, roles]).astype(float)
    return matrix, {u: r[2] for u, r in records.items()}, {u: r[3] for u, r in records.items()}


def graph_features(people, references, fit):
    ids, index = np.unique(people, return_inverse=True)
    rows = np.unique(index[fit])
    vectorizer = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, max_df=.02)
    training = vectorizer.fit_transform([references[ids[i]] for i in rows])
    matrix = vectorizer.transform([references[u] for u in ids])
    edges = (matrix @ training.T).tocoo()
    edges.data[edges.row == rows[edges.col]] = 0
    edges.eliminate_zeros()
    edges = edges.tocsr()
    mass = edges.sum(axis=1).A1
    rank = np.full(len(rows), 1 / len(rows))
    for _ in range(12):
        incoming = edges @ (rank / np.maximum(mass[rows], 1e-10))
        rank = .15 / len(rows) + .85 * incoming[rows]
    exposure = (matrix @ training.getnnz(axis=0)) / np.maximum(1, matrix.sum(axis=1).A1)
    return np.column_stack([edges.getnnz(axis=1), mass, edges.max(axis=1).toarray().ravel(),
                            incoming, matrix.getnnz(axis=1), exposure])[index]


def outreach_features(bank):
    path = bank.args.cache.parent / 'outreach_features.joblib'
    if path.exists():
        saved = joblib.load(path)
        assert bank.pairs.pair.tolist() == saved['order']
        return saved['matrix'], saved['references'], saved['details']
    extra, references, details = extra_features(bank.pairs, bank.bundle['messages'], bank.args.data)
    matrix = np.column_stack([bank.bundle['numeric'], bank.engagement, bank.history[:, -10:], extra])
    joblib.dump(dict(order=bank.pairs.pair.tolist(), matrix=matrix, references=references, details=details), path)
    return matrix, references, details


def ranking_matrix(bank, fit, query=None):
    people = bank.pairs.person.to_numpy()
    references = bank.references
    if query is None:
        query = bank
    else:
        people = np.concatenate([people, query.pairs.person.to_numpy()])
        references = {**references, **query.references}
    graph = graph_features(people, references, fit)
    work = [query.details[u][0] for u in query.pairs.person]
    return np.column_stack([query.outreach, graph[-len(query.pairs):], work])


def lead_text(rows):
    texts = []
    for row in rows.itertuples():
        words = ['title' + w for w in re.findall(r'\w+', row.lead_title.lower())]
        words.append('industry' + row.lead_industry.lower().replace(' ', '_'))
        texts.append(' '.join(words))
    return texts


def campaign_similarity(train, query):
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=5)
    features = vectorizer.fit_transform(lead_text(train))
    targets = vectorizer.transform(lead_text(query))
    campaigns = query.campaign.to_numpy()
    scores = np.zeros(len(query))
    for campaign, rows in train.groupby('campaign').indices.items():
        recipients = np.flatnonzero(campaigns == campaign)
        if not len(recipients):
            continue
        labels = train.label.to_numpy()[rows]
        direction = features[rows].T @ (labels - labels.mean())
        scores[recipients] = targets[recipients] @ direction
    return scores.round(10)


def group_scores(train, query, train_numeric, query_numeric, folds):
    def groups(rows, numeric):
        fields = rows[['campaign', 'lead_email', 'first_channel', 'first_step']].reset_index(drop=True)
        for key in ['lead_title', 'lead_industry', 'lead_country']:
            fields[key] = rows[key].to_numpy() != ''
        fields['profile'] = numeric['has_profile'].to_numpy()
        return fields

    fit = groups(train, train_numeric)
    target = groups(query, query_numeric)
    labels = train.label.to_numpy()
    fields = ['lead_title', 'lead_industry']
    columns = [fields + ['profile'], fields + ['lead_country', 'lead_email', 'first_channel', 'first_step'], ['profile']]
    ranks = np.zeros((len(query), 3))
    adjustments = np.zeros_like(ranks)
    campaigns = fit.groupby('campaign').indices
    targets = target.groupby('campaign').indices
    group_codes = []
    for k, keys in enumerate(columns):
        combined = pd.concat([fit[keys], target[keys]], ignore_index=True)
        codes, unique = pd.MultiIndex.from_frame(combined).factorize()
        group_codes.append(codes)
        for campaign, rows in targets.items():
            ids = campaigns.get(campaign, [])
            replies = ids[labels[ids] == 1] if len(ids) else []
            if not len(replies):
                ranks[rows, k] = (len(rows) + 1) / (2 * len(rows))
                continue
            group = codes[len(fit) + rows]
            size = np.bincount(codes[ids], minlength=len(unique))[group]
            hits = np.bincount(codes[replies], minlength=len(unique))[group]
            removed = np.vstack([np.zeros(len(rows)), codes[replies, None] == group])
            rate = (len(replies) - 1) / max(1, len(ids) - 1)
            rates = np.r_[len(replies) / len(ids), np.full(len(replies), rate)]
            values = (hits - removed - (size - removed) * rates[:, None]) / np.sqrt(size - removed + 20)
            ranks_all = rankdata(values.round(10), axis=1) / len(rows)
            ranks[rows, k] = ranks_all[0]
            variance = np.square(ranks_all[1:] - ranks_all[0]).sum(axis=0)
            centered = ranks_all[0] - ((len(rows) + 1) / (2 * len(rows)))
            adjustments[rows, k] = centered * (1 / (1 + variance / .75**2) - 1)
    correction = adjustments @ np.array([.1215, .1215, .09])
    adaptive = np.zeros(len(query))
    original = .1215 * (ranks[:, 0] + ranks[:, 1]) + .09 * ranks[:, 2] + correction
    for campaign, rows in targets.items():
        ids = campaigns.get(campaign, [])
        if len(ids) and 0 < labels[ids].sum() < len(ids):
            indices = np.r_[ids, len(fit) + rows]
            effect = adaptive_groups(labels[ids], folds[ids], group_codes[1][indices], group_codes[0][indices])
            adaptive[rows] = .3 * (.2 * effect - (original[rows] - original[rows].mean()))
    return ranks[:, 0], ranks[:, 1], ranks[:, 2], correction, adaptive


def activity_scores(train, query, train_numeric, query_numeric):
    columns = train_numeric.loc[:, 'n_own_posts':'n_posts_with_reposts'].columns
    low, high = np.nanpercentile(train_numeric[columns], [1, 99], axis=0)

    def scale(numeric):
        values = numeric[columns].to_numpy()
        scaled = (values - low) / np.maximum(high - low, 1e-4)
        return np.nan_to_num(np.clip(scaled, 0, 1) - .5)

    features = scale(train_numeric)
    targets = scale(query_numeric)
    labels = train.label.to_numpy()
    known = train_numeric[columns].notna().any(axis=1).to_numpy()
    available = query_numeric[columns].notna().any(axis=1).to_numpy()
    campaigns = query.campaign.to_numpy()
    scores = np.zeros(len(query))
    for campaign, rows in train.groupby('campaign').indices.items():
        fit = rows[known[rows]]
        recipients = np.flatnonzero((campaigns == campaign) & available)
        if len(fit) < 2 or not len(recipients):
            continue
        direction = features[fit].T @ (labels[fit] - labels[fit].mean())
        scores[recipients] = (targets[recipients] - features[fit].mean(axis=0)) @ direction
    return scores.round(9)


def recipient_texts(bank):
    texts = []
    for row, profile in zip(bank.pairs.itertuples(), bank.bundle['profiles']):
        lead = content_words(row.lead_title + ' ' + row.lead_industry)
        body = content_words(profile.split('\n', 2)[-1])
        texts.append(' '.join([lead, body, bank.details[row.person][-1]]))
    return np.array(texts, dtype=object)


class TextRanker:
    def fit(self, bank, fit):
        train = bank.pairs.iloc[fit]
        labels = train.label.to_numpy()
        people, ids, n = np.unique(train.person, return_inverse=True, return_counts=True)
        vectorizer = CountVectorizer(dtype=np.float64)
        counts = vectorizer.fit_transform(bank.texts[fit])
        rows = sparse.csr_matrix((np.ones(len(ids)), (ids, np.arange(len(ids)))))
        documents = (rows @ counts).sign()
        freq = documents.sum(axis=0).A1
        keep = np.flatnonzero((freq >= 5) & (freq < .75 * len(people)))
        if len(keep) > 11000:
            keep = keep[np.argsort(-freq[keep], kind='stable')[:11000]]
        self.vectorizer = CountVectorizer(vocabulary=vectorizer.get_feature_names_out()[keep], dtype=np.float64)
        self.tfidf = TfidfTransformer(sublinear_tf=True).fit(documents[:, keep])
        x = self.tfidf.transform(counts[:, keep])
        weights = n[ids] ** (-.5)
        weights /= weights.mean()
        self.models = []
        for rows, _ in GroupKFold(5).split(x, labels, ids):
            values = chi2(x[rows].sign(), labels[rows])[0]
            columns = np.argsort(values)[-1500:]
            model = LogisticRegression(C=2, solver='liblinear', random_state=42)
            model.fit(x[rows][:, columns], labels[rows], sample_weight=weights[rows])
            self.models.append((columns, model))
        return self

    def predict(self, texts, campaigns):
        x = self.tfidf.transform(self.vectorizer.transform(texts))
        middle = pd.Series(np.zeros(len(texts))).groupby(campaigns).rank(pct=True).to_numpy()
        ranks = []
        for columns, model in self.models:
            scores = pd.Series(model.decision_function(x[:, columns]))
            ranks.append(scores.groupby(campaigns).rank(pct=True).to_numpy() - middle)
        return np.mean(ranks, axis=0)


def audience_sample(bank, fit, seed):
    if seed is None:
        return fit
    people = bank.pairs.person.to_numpy()
    ids = np.unique(people[fit])
    selected = np.random.default_rng(seed).choice(ids, round(.85 * len(ids)), replace=False)
    return fit[np.isin(people[fit], selected)]


def without_audience(bank, matrix):
    columns = bank.bundle['numeric'].columns.append(bank.engagement.columns)
    masked = matrix.copy()
    masked[:, columns.get_loc('followers_log')] = np.nan
    masked[:, columns.get_loc('engagement_per_follower')] = np.nan
    return masked


def audience_features(bank, indices, activity, gaps):
    from my_model_professional_features import role_matches

    if not hasattr(bank, 'role_matches'):
        bank.role_matches = role_matches(bank)
    roles = bank.role_matches[indices]
    current, past = roles[:, 0], roles[:, 5]
    posts = bank.posts[indices]
    context = np.column_stack([roles, np.nan_to_num(current) - np.nan_to_num(past),
                               np.isfinite(current), np.isfinite(past), activity, bank.short[indices],
                               (posts >= 6) & (posts <= 20), np.log1p(posts)])
    known = bank.bundle['numeric'].followers_log.iloc[indices].to_numpy() > 0
    mean = gaps[1:].mean(0)
    stable = mean / (1 + (gaps[1:].std(0) / .08) ** 2)
    core = np.column_stack([gaps[0], mean, stable]) / .1
    core[~known] = 0
    return core, context, known


def audience_matrix(core, context, center, scale):
    features = np.nan_to_num((context - center) / scale).clip(-3, 3)
    return np.column_stack([core, features * core[:, :2].mean(1, keepdims=True)])


def adaptive_groups(labels, folds, contact, profile):
    def one_hot(codes):
        indices, levels = pd.factorize(codes)
        return np.eye(len(levels))[indices]

    contact = one_hot(contact)
    joint = np.column_stack([contact, one_hot(profile)])
    designs = [contact * np.sqrt(1.5), joint * np.sqrt(.75)]

    def effects(train, target):
        y = labels[train]
        rate = y.mean()
        result = []
        for matrix in designs:
            x = matrix[train]
            x = x - x.mean(0)
            hessian = rate * (1 - rate) * (x.T @ x) + np.eye(x.shape[1])
            coefficients = np.linalg.solve(hessian, x.T @ (y - rate))
            result.append(matrix[target] @ coefficients)
        return np.array(result)

    advantage = 0.
    if labels.sum() >= 2:
        for fold in range(3):
            train = np.flatnonzero(folds != fold)
            held = np.flatnonzero(folds == fold)
            y = labels[held]
            if not labels[train].sum() or not 0 < y.sum() < len(y):
                continue
            z = effects(train, held)
            gap = z[:, y == 1, None] - z[:, None, y == 0]
            loss = np.logaddexp(0, -gap).mean(axis=(1, 2))
            advantage += (loss[0] - loss[1]) * y.sum()
    weight = expit(advantage)
    first, second = effects(np.arange(len(labels)), slice(len(labels), None))
    score = (1 - weight) * first + weight * second
    return score - score.mean()
