"""Classical scikit-learn estimator definitions and their tuned instantiation.

``model_space`` defined the three classical families (Logistic Regression,
Histogram Gradient Boosting, Random Forest) with their default settings and the
search grids. ``fit_tuned`` instantiated a family with any parameters accepted
by model tuning (``ExperimentState.TUNED_PARAMETERS``); before tuning these were
empty, so the defaults below were used.
"""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .experiment_state import ExperimentState


def model_space(seed):
    """The classical estimator families and their parameter grids were defined."""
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


def get_tuned_estimator(experiment: ExperimentState, name):
    """A fresh estimator of one family was created with any accepted tuned parameters."""
    estimator, _ = model_space(experiment.RANDOM_SEED)[name]
    estimator.set_params(**getattr(experiment, 'TUNED_PARAMETERS', {}).get(name, {}))
    return estimator


def fit_tuned(experiment: ExperimentState, name, X, y):
    """A classical estimator was fitted with its (possibly tuned) parameters."""
    estimator = get_tuned_estimator(experiment, name)
    estimator.fit(X, y)
    return estimator
