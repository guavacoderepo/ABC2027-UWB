"""FallTrack: continuous multi-radar UWB fall detection for the ABC 2027 challenge.

Modules
-------
experiment_state       Typed container shared by all pipeline stages.
reporting              Logging and inline/file presentation of results.
data_processing        Recording discovery, 56-feature extraction, radar diagnostics.
modeling               Classical and neural models, decoder calibration, fusion.
hyperparameter_tuning  Classical estimator definitions.
model_tuning           Top-four shortlist and grouped 3-fold GridSearchCV.
fine_bin_experiment    Stage 5: retrains the top two individual models with 0.1 s bins.
evaluation             Validation, submission exports, plots and benchmarking.
pipeline               Seven-stage orchestration used by main.py and the notebook.
"""

__version__ = "1.0.0"