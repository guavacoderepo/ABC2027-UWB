"""Three-fold, recording-grouped GridSearchCV, restricted to TRAIN recordings.

The seven PyTorch architectures and fusion remain on their existing training path;
GridSearchCV here tunes the three sklearn classifier families only.
"""
from __future__ import annotations
from experiment_state import ExperimentState

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from data_processing import create_fall_labels, stream_id_from_path


def model_space(seed):
    return {
        'LogisticRegression': (
            Pipeline([('scale', StandardScaler()), ('clf', LogisticRegression(max_iter=500, class_weight='balanced', random_state=seed))]),
            {'clf__C': [0.1, 1.0, 10.0], 'clf__solver': ['lbfgs']},
        ),
        'GradientBoosting': (
            HistGradientBoostingClassifier(early_stopping=False, random_state=seed, class_weight='balanced'),
            {'learning_rate': [0.03, 0.06], 'max_iter': [150, 300], 'max_leaf_nodes': [15, 31], 'min_samples_leaf': [20, 35]},
        ),
        'RandomForest': (
            RandomForestClassifier(class_weight='balanced_subsample', n_jobs=1, random_state=seed),
            {'n_estimators': [100, 200], 'max_depth': [12, None], 'min_samples_leaf': [2, 5]},
        ),
    }


def run_grid_search(experiment: ExperimentState):
    """Search on a fixed per-stream subsample; grouped CV never uses validation/test."""
    cfg = experiment.settings
    experiment.TUNED_PARAMETERS = {}
    if not cfg.get('gridsearch_enabled', True):
        print('GridSearchCV disabled in config.yaml; default estimator settings will be used.')
        return
    X_parts, y_parts, groups = [], [], []
    cap = int(cfg.get('gridsearch_max_bins_per_stream', 3000))
    if cap < 1:
        raise ValueError('gridsearch_max_bins_per_stream must be positive')
    rng = np.random.default_rng(experiment.RANDOM_SEED)
    for path in experiment.train_paths:
        sid = stream_id_from_path(experiment, path)
        features = experiment.X_all[sid]
        labels, valid = create_fall_labels(experiment, sid, len(features), experiment.truth, experiment.BIN_S)
        indices = np.flatnonzero(valid)
        # Sample both classes, without swapping stream membership.
        pos, neg = indices[labels[indices] == 1], indices[labels[indices] == 0]
        n_pos = min(len(pos), cap // 2)
        selected_pos = rng.choice(pos, n_pos, replace=False) if n_pos else np.array([], dtype=int)
        remain = cap - len(selected_pos)
        selected_neg = rng.choice(neg, min(len(neg), remain), replace=False) if remain else np.array([], dtype=int)
        selected = np.sort(np.r_[selected_pos, selected_neg])
        if len(selected):
            X_parts.append(features[selected])
            y_parts.append(labels[selected])
            groups.extend([sid] * len(selected))
    if not X_parts:
        raise ValueError('No training bins available for GridSearchCV')
    X, y = np.concatenate(X_parts), np.concatenate(y_parts)
    groups = np.asarray(groups)
    if len(np.unique(groups)) < 3:
        raise ValueError('GridSearchCV needs at least three training recordings')
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=experiment.RANDOM_SEED)
    splits = list(cv.split(X, y, groups))
    if any(len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2 for train, test in splits):
        raise ValueError('One of the 3 grouped folds lacks fall/non-fall examples; adjust sampling or training streams')
    fold_rows = [{'Fold': i, 'Train bins': len(tr), 'CV bins': len(te),
                  'Train streams': len(set(groups[tr])), 'CV streams': len(set(groups[te])),
                  'Train fall bins': int(y[tr].sum()), 'CV fall bins': int(y[te].sum())}
                 for i, (tr, te) in enumerate(splits, 1)]
    pd.DataFrame(fold_rows).to_csv(experiment.REPORT_DIR / 'gridsearch_fold_configuration.csv', index=False)
    rows, detailed = [], []
    for name, (estimator, grid) in model_space(experiment.RANDOM_SEED).items():
        print(f'GridSearchCV (3 recording-grouped folds): {name}', flush=True)
        search = GridSearchCV(estimator, grid, scoring='f1', cv=splits,
                              n_jobs=int(cfg.get('gridsearch_jobs', 1)), refit=True,
                              return_train_score=False, error_score='raise')
        search.fit(X, y)
        experiment.TUNED_PARAMETERS[name] = search.best_params_
        rows.append({'Model': name, 'CV F1': search.best_score_,
                     'Best parameters': json.dumps(search.best_params_, sort_keys=True),
                     'Candidates': len(search.cv_results_['params']), 'Folds': 3,
                     'Tuning bins': len(y), 'Tuning streams': len(np.unique(groups))})
        results = pd.DataFrame(search.cv_results_)
        results.insert(0, 'Model', name)
        detailed.append(results)
    leaderboard = pd.DataFrame(rows).sort_values('CV F1', ascending=False).reset_index(drop=True)
    leaderboard.insert(0, 'CV Rank', np.arange(1, len(leaderboard) + 1))
    leaderboard.to_csv(experiment.REPORT_DIR / 'gridsearch_top3_best_parameters.csv', index=False)
    pd.concat(detailed, ignore_index=True).to_csv(experiment.REPORT_DIR / 'gridsearch_all_candidates.csv', index=False)
    print(leaderboard.to_string(index=False))


def get_tuned_estimator(experiment: ExperimentState, name):
    estimator, _ = model_space(experiment.RANDOM_SEED)[name]
    estimator.set_params(**getattr(experiment, 'TUNED_PARAMETERS', {}).get(name, {}))
    return estimator


def fit_tuned(experiment: ExperimentState, name, X, y):
    estimator = get_tuned_estimator(experiment, name)
    estimator.fit(X, y)
    return estimator
