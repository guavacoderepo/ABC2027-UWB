# ABC2027 UWB FallTrack — reviewer-oriented code

This is a **structural refactor** of the supplied research pipeline. The existing algorithms and settings remain in their original modules. The dynamic `SimpleNamespace` and the `context` function argument have been removed. Instead, `experiment_state.py` documents the fields produced and consumed by the six pipeline stages.

## Architecture

| Module | Responsibility |
| --- | --- |
| `main.py` | Six named orchestration stages, progress and timing |
| `experiment_state.py` | Explicit, inspectable experiment inputs and stage outputs |
| `data_processing.py` | Recording ingestion, source composition and 56 motion features |
| `modeling.py` | Classical and neural architectures, training, decoder calibration and fusion |
| `stage4_tuning.py` | Top-four selection, 3-fold grouped OOF tuning and baseline guard |
| `hyperparameter_tuning.py` | Classical sklearn estimator definitions |
| `evaluation.py` | Event-level F1, submission CSVs, plots and timing |
| `config.yaml` | Training and CV settings |

## Execute

Place original `src/abc2027/` utilities and the `streams/train`, `streams/val`, and optionally `streams/test` HDF5 data in the project tree, then run:

```powershell
python -m pip install -r requirements.txt
python main.py
```

## Scientific invariants carried over

- 56 radar-motion features and 31-bin temporal windows.
- All classical and neural architectures, including the original BiLSTM.
- Neural checkpoint selection and early stopping by **average precision**.
- Stage-4 3-fold recording-grouped, source-overlap-aware OOF **F1** search; 12 configurations from Adam/AdamW/NAdam, learning rate, weight decay; 12 epochs.
- BiLSTM baseline protection, decoder calibration and probability fusion.
- Independent held-out event-level validation; five-stream test CSV and inference reports.

## Limitations

This is **not** a full functional-programming rewrite. `ExperimentState` remains a declared artifact store for large intermediate arrays and models; its fields are documented rather than created dynamically on an untyped namespace. All computational routines are otherwise carried over, minimizing unintentional numerical changes. A strict end-to-end equivalence claim requires running the original and refactored versions on the HDF5 data with identical seeds and comparing output files. This distribution does not contain `src/abc2027/` or the HDF5 dataset.

Use `python -m compileall .` for a syntax check.

## Stage 4: top-four architecture and optimizer tuning

Stage 4 selects the four best initial model families from training-only calibration and
runs a source-overlap-purged, three-fold grouped search. The top four are **dynamic**:
not necessarily four neural models. Neural candidates search these **12 configurations**:

- `depth_variant`: `0` (original architecture), `1` (shallower recurrent/TCN,
  one extra CNN refinement layer), or `2` (deeper recurrent/TCN, two extra CNN
  refinement layers). CNN variants add layers to the **original** architecture,
  rather than removing existing convolutional blocks.
- `optimizer_name`: AdamW or NAdam.
- `lr`: 0.0003 or 0.001.
- `weight_decay`: fixed at 0.0001; epochs: fixed at 12.

BiLSTM depth 0 / 1 / 2 means 2 / 1 / 3 LSTM layers, respectively; TCN depth
0 / 1 / 2 means 4 / 2 / 6 residual dilated blocks. The unchanged depth-0
constructors are checkpoint-compatible with the original model weights.

Three grouped CV folds estimate **bin-level F1**, with fold-specific normalization;
source intervals shared with held-out fold streams are excluded from fitting.
OOF predictions and baseline comparisons are saved under `reports/full_pipeline/`.
Tuned models are only substituted when the configured OOF F1 improvement guard
passes. `gridsearch_replace_bilstm: false` retains the original BiLSTM by default,
but still evaluates its architectural variants for research comparison.

AP remains the early stopping/checkpoint metric for final neural training; held-out
validation reports event-level F1. Architectural options are saved with newly tuned
checkpoints and reconstructed when reloaded.

The full H5 recordings and the official `src/abc2027` utility package are not
bundled. Run `python main.py` after restoring those dependencies; compare final
validation metrics against your pre-refactor reference run.
