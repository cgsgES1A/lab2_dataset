import json
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from contextual_features import ContextBank
from kairos_outreach.metric import campaign_counts, within_campaign_auc
from my_model_features import arguments
from my_model_short_history import fold_data
from my_model_training import SEEDS, LexicalMatcher, cv_splits, guide, train_adjustments, train_base, train_core
from predict import adjust_scores, predict_base, predict_core, predict_final, write_predictions


def nested_scores(bank, splits, seed):
    result = np.full((len(splits), len(bank.pairs)), np.nan)
    for i, (other, fit) in enumerate(splits):
        print(f'Inner fold {seed} {i + 1}/{len(splits)}', flush=True)
        local = np.arange(len(fit))
        data = fold_data(bank, local, indices=np.r_[fit, other])
        base = train_base(data, local)
        model, matrix = train_core(bank, fit, base, *guide(bank, fit, f'{seed}-{i}'))
        for j, (_, held) in enumerate(splits):
            if i == j:
                continue
            positions = len(fit) + np.searchsorted(other, held)
            assert np.array_equal(data.pairs.pair.iloc[positions], bank.pairs.pair.iloc[held])
            scores = predict_base(base, data, positions)
            excluded = next(k for k in range(len(splits)) if k not in (i, j))
            result[excluded, held] = predict_core(model, bank, held, fit, scores, matrix, bank)
    return result


def cross_validate(bank, train, seed, cv):
    pairs = bank.pairs
    splits = cv_splits(pairs, train, seed)
    folds = np.full(len(pairs), -1)
    for fold, (_, held) in enumerate(splits):
        folds[held] = fold
    nested = nested_scores(bank, splits, seed) if cv else None
    oof = np.full(len(pairs), np.nan)
    core = np.full(len(pairs), np.nan)
    frames = []
    for fold, (fit, held) in enumerate(splits):
        print(f'Fold {seed} {fold + 1}/{len(splits)}', flush=True)
        key = f'{seed}_{fold}'
        data = fold_data(bank, fit, key)
        base = train_base(data, fit)
        oof[held] = predict_base(base, data, held)
        model, matrix = train_core(bank, fit, base, *guide(bank, fit, key))
        core[held] = predict_core(model, bank, held, fit, oof[held], matrix, bank)
        if cv:
            train_adjustments(model, bank, fit, nested[fold, fit], folds[fit])
            frame = pairs.iloc[held][['pair', 'campaign']].copy()
            frame['repeat'], frame['fold'] = seed, fold
            frame['score'] = adjust_scores(model, bank, fit, bank, held, core[held])
            frames.append(frame)
    return oof[train], core[train], folds[train], frames


def run(options, args):
    started = time.monotonic()
    bank = ContextBank(args)
    pairs = bank.pairs
    train = np.flatnonzero(pairs['split'].eq('train'))
    val = np.flatnonzero(pairs['split'].eq('val'))
    assert not set(pairs.iloc[train]['person']) & set(pairs.iloc[val]['person'])
    assert len(train) and len(val)
    oof, core, folds, cv_frames = cross_validate(bank, train, SEEDS[0], options.cv)
    if options.cv:
        for seed in SEEDS[1:]:
            cv_frames.extend(cross_validate(bank, train, seed, True)[-1])
    print('Training final model', flush=True)
    matcher = LexicalMatcher().fit(bank.bundle, train)
    data = fold_data(bank, train, 'full', matcher=matcher)
    base = train_base(data, train)
    model, matrix = train_core(bank, train, base, oof, folds)
    train_adjustments(model, bank, train, core, folds)
    model['version'] = 9
    model['matcher'] = matcher
    model['limits'] = data.limits
    scores = predict_final(model, bank, val, train, predict_base(base, data, val), matrix)
    auc = within_campaign_auc(pairs.iloc[val]['label'], scores, pairs.iloc[val]['campaign'])
    options.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, options.model, compress=3)
    truth = options.results / 'final_val_truth'
    truth.mkdir(parents=True, exist_ok=True)
    pairs.iloc[val].to_csv(truth / 'pairs.csv', index=False)
    summary = dict(version=model["version"], val_auc=auc, train_pairs=len(train), val_pairs=len(val), training_threads=4, test_labels_used=False)
    if cv_frames:
        cv = pd.concat(cv_frames, ignore_index=True)
        cv.to_csv(options.model.with_suffix('.cv.csv'), index=False)
        truth = pairs.set_index('pair')
        repeats = []
        for seed, frame in cv.groupby('repeat', sort=True):
            counts = pd.concat([campaign_counts(truth.loc[part['pair'], 'label'], part['score'], part['campaign'])
                                for _, part in frame.groupby('fold', sort=True)])
            repeats.append(float(counts['concordant'].sum() / counts['twos'].sum()))
        summary.update(cv_repeat=repeats, cv_mean=float(np.mean(repeats)))
    write_predictions(options, model, bank, train, val, scores)
    summary['seconds'] = time.monotonic() - started
    options.model.with_suffix('.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run(*arguments(training=True))
