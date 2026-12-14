# ABC 2027 UWB Challenge — FallTrack

Continuous fall **detection and temporal localisation** from three synchronised UWB radars (50 Hz, 368 CIR values per frame), submitted to the ABC 2027 UWB challenge.

The pipeline converts each 30-minute recording into 0.2 s feature bins, trains classical and neural detectors, calibrates an event decoder for every model on training data only, fuses the best neural models, validates everything on the held-out validation split and writes the official `submission.csv` for the five test streams.

<!-- **Paper:** [Calibrated Event Decoding for Continuous Multi-Radar UWB Fall Localisation](PAPER_URL) --> 

---

## Quick start

```bash
python -m pip install -r requirements.txt

# Option A – script: all figures, tables, models and logs are written to results/py
python3 main.py

# Option B – notebook: figures and tables are displayed on the page
jupyter notebook "ABC2027 UWB pipeline.ipynb"      # run all cells from the project root
```

Both entry points use `config.yaml` and seed 2027. The notebook calls the stages directly, while `falltrack.pipeline.run_all()` runs them in the order listed below.

### Expected data layout

The HDF5 recordings are not distributed with this repository and must be placed as follows:

```
streams/
├── train/stream_00.h5 … stream_12.h5     # 13 training streams
├── val/stream_00.h5   … stream_04.h5     # 5 validation streams
└── test/stream_00.h5  … stream_04.h5     # 5 test streams (optional; required for submission.csv)
```

Each file contains `cir` with shape `(3 radars, T frames, 368)`, timestamps `t` and `radar_serials`. `python tools/inspect_test_recording.py [path]` prints the structure of one recording.

---

## Repository structure

```
ABC2027-UWB/
├── main.py                        # Script entry point  -> results/py
├── ABC2027_UWB_pipeline.ipynb     # Notebook entry point -> inline results (+ results/ipynb)
├── config.yaml                    # Run settings (epochs, sampling, tuning search space, 0.1 s experiment …)
├── requirements.txt / pyproject.toml
├── falltrack/                     # Project code
│   ├── pipeline.py                # Seven-stage orchestration, step timing and logging
│   ├── experiment_state.py        # Typed container for every stage input/output
│   ├── reporting.py               # Logging + inline (notebook) / file (script) presentation
│   ├── data_processing.py         # Recording discovery, preprocessing, 56 features, diagnostics
│   ├── modeling.py                # Classical & neural models, decoder calibration, fusion
│   ├── hyperparameter_tuning.py   # Classical estimator definitions and search grids
│   ├── model_tuning.py            # Top-four shortlist and grouped 3-fold GridSearchCV
│   ├── feature_ablation.py        # Stage 5a: best model without each feature group (report only)
│   ├── fine_bin_experiment.py     # Stage 5b: top-two models at 0.1 s bins (report only)
│   └── evaluation.py              # Validation, submission export, plots, benchmarking
├── src/abc2027/                   # Official challenge utilities (unchanged)
├── configs/                       # Official challenge-kit configs (reference only, unused)
├── tools/inspect_test_recording.py
├── streams_events.csv             # Ground-truth fall events (train + val)
├── streams_composition.csv        # Source segments that make up each synthetic stream
├── sample_submission.csv          # Official submission example
└── results/
    ├── py/                        # Everything written by main.py
    └── ipynb/                     # Required artefacts written by the notebook
```

### What is written where

| Output | `results/py` (script) | `results/ipynb` (notebook) |
| --- | --- | --- |
| Figures (PNG) | saved under `reports/…` | **shown inline**, not saved |
| Summary tables (dataset, validation, inference, tuning decisions, bin comparison …) | saved as CSV and echoed to the log | **shown inline**, not saved |
| Trained models (`models/`) | saved | saved |
| Prediction CSVs, metrics JSON, decoder-search and OOF records | saved | saved |
| `submission.csv` (best model by validation F1) | saved | saved |
| Run log | console + `logs/run_<timestamp>.log` | printed in the cell outputs |

The feature cache (`cache/features/`) is shared by both entry points, so features are computed only once per recording.

---

## Method

### Stage 1 — recording split checks
The official `src/abc2027` utilities are imported, the train/validation/test HDF5 files are discovered, and Python, NumPy and PyTorch are seeded with 2027. A missing train or validation split stops the run; the test split is optional unless `require_test_split: true`.

### Stage 2 — dataset inspection
Ground truth is loaded with `ignore_flagged=True`, so low-quality and needs-review events become ignore zones (the official test rule). Recording durations, scored/ignored event counts, fall-type distributions and duration statistics are reported, together with a background-residual diagnostic around the first annotated fall of `train_00` that marks the synthetic segment joins.

### Stage 3 — features, models and calibration

**Preprocessing and features (56 per 0.2 s bin).** A causal EMA background (τ = 3 s) is removed per radar and range bin, processed in 5,000-frame chunks with the filter state carried across chunks. Residual energy and frame-difference energy are summed over range bins, binned into 10-frame (0.2 s) means and peaks, and normalised by the stream median (`log1p`). The 56 features are:

| Columns | Group |
| --- | --- |
| 0–11 | Mean and peak residual / difference energy (3 radars × 4) |
| 12–29 | Moving averages of the 6 mean channels at 0.6 s, 1.8 s and 4.2 s |
| 30–35 | Local variability (1.8 s) |
| 36–41 | Local maxima (1.8 s) |
| 42–47 | Temporal derivatives (0.6 s smoothing, clipped to ±30) |
| 48–55 | Cross-radar agreement (largest, second-largest, gap, spread) |

**Labels.** A bin is a fall when its centre lies inside a scored event. Bins within 0.1 s of a scored boundary and bins inside ignored events (± 2 s) are excluded from training.

**Event decoder.** Probabilities are smoothed, thresholded, gap-merged and filtered by duration. Each model selects its own decoder from 2,080 candidates (13 thresholds 0.30–0.90 × minimum duration {0.2, 0.4, …, 2.0} s × merge gap {0, 0.2, 0.4, 0.6} s × smoothing {1, 3, 5, 7} bins), ranked by the official event F1, then median onset error, then false alarms per hour. A boundary correction (0.75 × median boundary error, clipped to ± 0.4 s, needing at least 8 matched events) is accepted only if F1 rises by ≥ 0.005, or if F1 is unchanged and the median onset error falls by ≥ 0.02 s without extra false alarms.

**Leakage control.** Training streams are synthesised from shared source recordings, so whenever a model is fitted on some training streams and calibrated on others, bins that reuse the held-out streams' source material are purged (± 5 s for the classical OOF folds, ± 10 s for neural training).

**Classical models.** Logistic Regression (standardised, balanced), Histogram Gradient Boosting (balanced) and Random Forest (balanced subsample). Decoders are calibrated on 3-fold out-of-fold training scores and the final classifier is refitted on all valid training bins. Gradient Boosting also receives a boundary-correction search. `GradientBoostingHoldout` reuses the same classifier with a decoder calibrated on streams `train_02/06/10` held out from a separate fit.

**Neural models.** Seven architectures read a centred 31-bin window (6.2 s) of standardised features:

| Model | Summary |
| --- | --- |
| CNN_Small | 3 temporal convolutions, centre + mean pooling head |
| CNN_MultiScale | Parallel kernels 3/7/11 with residual refinement |
| TCN | Non-causal dilated residual blocks, centre + mean + max head |
| BiLSTM | 2-layer bidirectional LSTM (hidden 64) |
| ResNet1D | Five 1-D residual blocks (64 → 128 channels) |
| VGG1D | Stacked 3-tap convolutions with two max-pool stages |
| AlexNet1D | Progressive 7/5/3 kernels with two max-pool stages |

They are trained on 10 training streams (AdamW, lr 1e-3, weight decay 1e-4, batch 256, up to 12 epochs of 12,000 weighted samples, positive draw weight √(neg/pos) clipped to [3, 12], gradient clip 2.0). Early stopping and checkpoint selection use **average precision** on the held-out streams `train_02`, `train_06` and `train_10` (patience 4), which then calibrate each neural decoder.

**Fusion.** The three neural models with the best calibration F1 are combined by a weighted average. The weight vector is chosen from seven presets on `train_06` with a fixed decoder, and the fusion decoder is then selected on `train_10`.

### Stage 4 — top-four tuning (`model_tuning.py`) and validation
All models except `GradientBoostingHoldout` are ranked by bin-level F1 on the calibration streams (classical models are refitted temporarily on the neural fit streams for a fair comparison). The four leaders are tuned with a stream-grouped, source-purged 3-fold `GridSearchCV` on up to 160 windows per stream:

- **Neural:** 12 configurations = `depth_variant` {0, 1, 2} × optimizer {AdamW, NAdam} × learning rate {3e-4, 1e-3}; weight decay 1e-4, 12 epochs. Depth 0 is the original architecture. TCN depth 0/1/2 uses 3/2/4 dilated blocks, BiLSTM 2/1/3 LSTM layers, and the CNN families add 0/1/2 residual refinement layers.
- **Classical:** LR `C` ∈ {0.3, 1, 3}; GB learning rate {0.03, 0.06} × max leaf nodes {15, 31}; RF trees {100, 200} × min samples per leaf {2, 5}.

A tuned model replaces its baseline only if its mean CV F1 improves by at least 0.02 **and** its pooled OOF F1 does not decrease. The BiLSTM is protected by default (`gridsearch_replace_bilstm: false`), so its tuning is diagnostic only. Accepted models are retrained with the full Stage-3 protocol (a classical model also re-selects its decoder). If any neural model was replaced, all neural decoders are re-calibrated. The fusion is always re-calibrated, and the frozen settings are saved to `models/selected_decoders.json`.

All frozen models are then evaluated on the validation streams with the official evaluator (primary temporal IoU θ = 0.3; F1 is also reported at θ = 0.1/0.5/0.7). For the best individual model, the per-event onset and offset errors of matched falls are saved (`<model>_onset_errors.csv`) and plotted as histograms (`<model>_onset_error_histogram.png`).

### Stage 5a — feature-group ablation
The best individual neural model (by validation ranking F1, fusion excluded) is retrained six times, each time without one feature group: energy summaries (columns 0–11), temporal averages (12–29), local variability (30–35), local maxima (36–41), temporal derivatives (42–47) and inter-radar statistics (48–55). Removed columns are dropped; normalisation and the network input width are recomputed from the remaining features. Seeds, training settings, any accepted tuning settings, calibration streams and the decoder grid are unchanged, and each decoder is recalibrated before validation. This **report-only** experiment runs on a copy of the experiment state; its outputs are `feature_ablation.csv` and `feature_ablation.png`, with per-group models and records in `models/feature_ablation/` and `reports/feature_ablation/`.

### Stage 5b — extra experiment: 0.1 s feature bins
This experiment evaluates whether finer temporal bins improve detection and localisation. The two best individual models of the main run (by validation ranking F1, fusion excluded) are retrained from scratch with **0.1 s bins** (5 frames) and compared with their 0.2 s versions on the same validation streams.

The comparison keeps the feature definitions and training protocol consistent while adapting the bin width and window lengths:
- **Features:** the same 56 features, whose smoothing windows are defined in seconds (0.6 / 1.8 / 4.2 s), so the time spans stay the same. They are cached separately (`*_100ms.npz`).
- **Neural context:** 61 bins × 0.1 s = 6.1 s, the nearest odd window to the main run's 31 × 0.2 s = 6.2 s.
- **Decoder grid:** the same thresholds, minimum durations and merge gaps (in seconds). Smoothing uses 1/5/9/13 bins (0.1–1.3 s), close to the 1/3/5/7 bins (0.2–1.4 s) of the main run.
- **Training protocol unchanged:** seeds, calibration streams (`train_02/06/10`), source-overlap purging, OOF calibration, AP early stopping, and any settings accepted during model tuning are carried over.

This **report-only** experiment runs after validation (Stage 4) and before test prediction and submission export (Stage 6). It runs on a copy of the experiment state, preserving the 0.2 s models and validation results used to select the submission model. Its output is the table `fine_bin_comparison.csv` and the chart `fine_bin_comparison.png` (validation F1, false alarms per hour and onset error for both resolutions). The models and decoder records go to `models/fine_bin_100ms/` and `reports/fine_bin_100ms/`.

### Stage 6 — submission exports and test predictions
Validation predictions are exported for the three best individual models and the fusion model. When test streams are present, the same frozen models predict them, every CSV passes the official validator, and `submission.csv` is written by the model with the best validation ranking F1. Test labels are never used.

### Stage 7 — inference benchmarking
Feature-to-event prediction and decoding are timed for every model on the first 1,500 bins of `val_00` (one warm-up and three timed repeats). When test recordings are available, the submission models are also timed on every test stream, with three repeats per stream by default (`test_inference_repeats`). Both benchmarks exclude feature extraction and disk I/O.

---

## Configuration (`config.yaml`)

| Key | Value | Meaning |
| --- | --- | --- |
| `random_seed` | 2027 | Global seed |
| `neural_max_epochs` / `neural_samples_per_epoch` | 12 / 12000 | Neural training budget |
| `neural_calibration_samples` / `neural_batch_size` | 10000 / 256 | Early-stopping set size, batch size |
| `compare_gradient_boosting_holdout` | true | Adds the `GradientBoostingHoldout` variant |
| `gridsearch_enabled` | true | Runs model tuning (Stage 4a) |
| `gridsearch_max_bins_per_stream` / `gridsearch_neural_epochs` | 160 / 12 | Tuning sampling and training budget |
| `gridsearch_min_f1_gain` | 0.02 | Replacement guard |
| `gridsearch_replace_bilstm` | false | Keeps the original BiLSTM |
| `test_inference_repeats` | 3 | Timed repeats per test stream |
| `require_test_split` / `force_recompute` | false / false | Strict test check, cache refresh |
| `feature_ablation` / `feature_ablation_model` | true / (empty) | Stage-5a feature ablation; empty model = best by validation |
| `fine_bin_experiment` / `fine_bin_seconds` / `fine_bin_top_models` | true / 0.1 / 2 | Stage-5b bin-resolution experiment |

---