"""Dataset loading, feature extraction, and radar diagnostics.
The original ABC2027 utilities are loaded during experiment setup."""
from __future__ import annotations
from experiment_state import ExperimentState

from collections import defaultdict
from functools import partial
from pathlib import Path
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import lfilter, lfilter_zi
import csv
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import sys
import time
import torch

def configure(experiment: ExperimentState):
    """Recording splits, original utility imports and experiment settings were checked.
    Missing train/validation files raised errors; test files were checked when required."""
    experiment.WORK_ROOT = experiment.project_root
    utility_dir = experiment.WORK_ROOT / 'src' / 'abc2027'
    if not utility_dir.is_dir():
        raise FileNotFoundError(f'Missing original utility package: {utility_dir}. Add your src/abc2027 directory.')
    SRC_ROOT = experiment.WORK_ROOT / 'src'
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from abc2027.background import ema_alpha, subtract_background
    experiment.ema_alpha = ema_alpha
    experiment.subtract_background = subtract_background
    from abc2027.baseline import fit_window_model
    experiment.fit_window_model = fit_window_model
    from abc2027.evaluate import (
        evaluate,
        load_ground_truth,
        stream_durations,
        validate_predictions,
        temporal_iou,
        _match_stream,
    )
    experiment.evaluate = evaluate
    experiment.load_ground_truth = load_ground_truth
    experiment.stream_durations = stream_durations
    experiment.validate_predictions = validate_predictions
    experiment.temporal_iou = temporal_iou
    experiment._match_stream = _match_stream
    experiment.RATE_HZ = 50
    experiment.FRAMES_PER_BIN = 10
    experiment.BIN_S = experiment.FRAMES_PER_BIN / experiment.RATE_HZ
    experiment.TAU_S = 3.0
    experiment.REQUIRED_RADARS = 3
    experiment.RANGE_BINS = 368
    experiment.FEATURE_VERSION = 'abc2027-motion-frames'
    experiment.IGNORE_MARGIN_S = 2.0
    experiment.BOUNDARY_MARGIN_S = 0.1
    experiment.RANDOM_SEED = 2027
    experiment.CHUNK_FRAMES = 5000
    experiment.FORCE_RECOMPUTE = False
    experiment.RUN_FULL_TRAINING = True
    experiment.REUSE_SAVED_NEURAL_CHECKPOINTS = False
    REQUIRE_TEST_SPLIT = False
    experiment.RANDOM_SEED = int(experiment.settings.get('random_seed', experiment.RANDOM_SEED))
    experiment.CHUNK_FRAMES = int(experiment.settings.get('chunk_frames', experiment.CHUNK_FRAMES))
    experiment.FORCE_RECOMPUTE = bool(experiment.settings.get('force_recompute', experiment.FORCE_RECOMPUTE))
    REQUIRE_TEST_SPLIT = bool(experiment.settings.get('require_test_split', False))
    experiment.PURGE_MARGIN_S = 5.0
    experiment.PREVIEW_STREAM = 'train_00'
    experiment.PREVIEW_EVENT_NUMBER = 0
    RADAR_TO_DISPLAY = 0
    experiment.SECONDS_BEFORE = 6
    experiment.SECONDS_AFTER = 6
    experiment.STREAMS_DIR = experiment.WORK_ROOT / 'streams'
    experiment.EVENTS_CSV = experiment.WORK_ROOT / 'streams_events.csv'
    experiment.COMPOSITION_CSV = experiment.WORK_ROOT / 'streams_composition.csv'
    experiment.CACHE_DIR = experiment.WORK_ROOT / 'cache' / 'features'
    experiment.MODEL_DIR = experiment.WORK_ROOT / 'models'
    experiment.REPORT_DIR = experiment.WORK_ROOT / 'reports' / 'full_pipeline'
    for folder in (experiment.CACHE_DIR, experiment.MODEL_DIR, experiment.REPORT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    for file in (experiment.EVENTS_CSV, experiment.COMPOSITION_CSV):
        if not file.is_file():
            raise FileNotFoundError(f'Required metadata is missing: {file}')
    experiment.TRAIN_DIR = experiment.STREAMS_DIR / 'train'
    VAL_DIR = experiment.STREAMS_DIR / 'val'
    TEST_DIR_CANDIDATES = (experiment.STREAMS_DIR / 'test', experiment.WORK_ROOT / 'test')
    experiment.train_paths = sorted(experiment.TRAIN_DIR.glob('stream_*.h5'))
    experiment.val_paths = sorted(VAL_DIR.glob('stream_*.h5'))
    experiment.TEST_DIR = next(
        (
            folder
            for folder in TEST_DIR_CANDIDATES
            if folder.is_dir() and any(folder.rglob('stream_*.h5'))
        ),
        None,
    )
    experiment.test_paths = sorted(experiment.TEST_DIR.rglob('stream_*.h5')) if experiment.TEST_DIR is not None else []
    missing_splits = [name for name, files in (('train', experiment.train_paths), ('val', experiment.val_paths)) if not files]
    if missing_splits:
        raise FileNotFoundError(f"Missing HDF5 recordings for: {', '.join(missing_splits)}. Expected folders under {experiment.STREAMS_DIR}")
    if REQUIRE_TEST_SPLIT and (not experiment.test_paths):
        raise FileNotFoundError('Test recordings were required but no test/stream_*.h5 files were found')
    print(
        'Recordings | train:',
        len(experiment.train_paths),
        '| val:',
        len(experiment.val_paths),
        '| test:',
        len(experiment.test_paths) if experiment.test_paths else 'not available'
    )
    if not experiment.test_paths:
        print('Test inference and test visualisations are skipped until test recordings are supplied.')
    random.seed(experiment.RANDOM_SEED)
    np.random.seed(experiment.RANDOM_SEED)
    torch.manual_seed(experiment.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(experiment.RANDOM_SEED)
    experiment.DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute device: {experiment.DEVICE}")


def save_chart(experiment: ExperimentState, figure, filename: str) -> Path:
    """Save a generated chart without changing its displayed appearance."""
    chart_dir = experiment.REPORT_DIR / "figures"
    chart_dir.mkdir(parents=True, exist_ok=True)
    output_path = chart_dir / filename
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    # print(f"  [CHART] {output_path.name} | folder: {output_path.parent.name}")
    return output_path


def save_table(experiment: ExperimentState, table: pd.DataFrame, filename: str, *, index: bool = False) -> Path:
    """Save a results table and report only its filename and parent folder."""
    output_path = experiment.REPORT_DIR / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=index)
    # print(f"  [TABLE] {output_path.name} | folder: {output_path.parent.name}")
    return output_path


def stream_id_from_path(experiment: ExperimentState, path: Path) -> str:
    """Extract the stream ID from an HDF5 recording path."""
    if not path.stem.startswith('stream_'):
        raise ValueError(f'Invalid recording filename: {path.name}')
    return f"{path.parent.name}_{int(path.stem.split('_')[-1]):02d}"


def get_stream_files(experiment: ExperimentState, split: str) -> list[Path]:
    """Find all radar recordings in the selected dataset split."""
    folder = experiment.STREAMS_DIR / split
    files = sorted(folder.glob('stream_*.h5'))
    if not files:
        raise FileNotFoundError(f'No {split} recordings found in {folder}')
    return files


def load_training_composition(experiment: ExperimentState, path: Path):
    """Load source-recording information for synthetic training streams."""
    if not path.is_file():
        raise FileNotFoundError(f'Composition file not found: {path}')
    required = {'stream_id', 'path', 't_start', 't_end', 'source_t0', 'source_t1'}
    composition_by_sid = defaultdict(list)
    with path.open(newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing columns: {sorted(missing)}')
        for row in reader:
            stream_id = row['stream_id'].strip()
            if not stream_id.startswith('train_'):
                continue
            segment = {
                'path': row['path'].strip(),
                't_start': float(row['t_start']),
                't_end': float(row['t_end']),
                'source_t0': float(row['source_t0']),
                'source_t1': float(row['source_t1'])
            }
            if segment['t_end'] <= segment['t_start'] or segment['source_t1'] <= segment['source_t0']:
                raise ValueError(f'Invalid composition interval: {stream_id}')
            composition_by_sid[stream_id].append(segment)
    return dict(composition_by_sid)


def purge_shared_intervals(
    experiment: ExperimentState,
    stream_id,
    n_bins,
    composition_by_sid,
    held_sources,
    margin_s=5.0
):
    """Exclude fitting bins sharing original source-time data with held-out streams."""
    if margin_s < 0:
        raise ValueError('Purge margin cannot be negative')
    if stream_id not in composition_by_sid:
        raise ValueError(f'Missing composition metadata: {stream_id}')
    keep_mask = np.ones(n_bins, dtype=bool)
    bin_centres = (np.arange(n_bins) + 0.5) * experiment.BIN_S
    overlap_count = 0
    for segment in composition_by_sid[stream_id]:
        source_start = segment['source_t0']
        source_end = segment['source_t1']
        for held_start, held_end in held_sources.get(segment['path'], []):
            overlap_start = max(source_start, held_start)
            overlap_end = min(source_end, held_end)
            if overlap_end <= overlap_start:
                continue
            overlap_count += 1
            scale = (segment['t_end'] - segment['t_start']) / (source_end - source_start)
            start_time = segment['t_start'] + scale * (overlap_start - source_start)
            end_time = segment['t_start'] + scale * (overlap_end - source_start)
            start_idx = np.searchsorted(bin_centres, start_time - margin_s, side='left')
            end_idx = np.searchsorted(bin_centres, end_time + margin_s, side='right')
            keep_mask[start_idx:end_idx] = False
    return (keep_mask, overlap_count)


def summarise_dataset(experiment: ExperimentState):
    """Dataset composition and fall annotations were summarised for the training and validation streams."""
    metadata = pd.read_csv(experiment.EVENTS_CSV)
    records = []
    for split, paths in (('Training', experiment.train_paths), ('Validation', experiment.val_paths)):
        for path in paths:
            with h5py.File(path, 'r') as handle:
                shape = handle['cir'].shape
            if len(shape) != 3 or shape[0] != experiment.REQUIRED_RADARS or shape[2] != experiment.RANGE_BINS:
                raise ValueError(f'Unexpected radar shape {shape}: {path}')
            records.append({
                'Split': split,
                'Frames': shape[1],
                'Duration (min)': shape[1] / experiment.RATE_HZ / 60
            })
    recordings_summary = pd.DataFrame(records).groupby('Split', sort=False).agg(
        Streams=('Frames', 'size'),
        Frames=('Frames', 'sum'),
        Duration_min=('Duration (min)', 'sum')
    )
    recordings_summary.loc['Total'] = recordings_summary.sum()
    print(recordings_summary.round(2).to_string())
    save_table(experiment, recordings_summary, "dataset_recording_summary.csv", index=True)
    print(
        'Ground-truth events:',
        len(experiment.truth),
        '| Scored:',
        sum((not e['ignore'] for e in experiment.truth))
    )
    labels_table = metadata.copy()
    labels_table['split'] = labels_table['stream_id'].str.split('_').str[0]
    labels_table['duration_s'] = labels_table['t_end'] - labels_table['t_start']
    labels_table['ignore'] = [event['ignore'] for event in experiment.truth]
    event_counts = (
        labels_table.groupby(['split', 'ignore'])
        .size()
        .unstack(fill_value=0)
        .rename(columns={False: 'Evaluable', True: 'Ignored'})
    )
    save_table(experiment, event_counts, "dataset_event_counts.csv", index=True)
    fall_counts = labels_table.groupby(['split', 'fall_type']).size().unstack(fill_value=0)
    save_table(experiment, fall_counts, "dataset_fall_types.csv", index=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    event_counts.plot(kind='bar', stacked=True, ax=axes[0], rot=0)
    axes[0].set(
        title='Fall Events by Dataset Split',
        xlabel='Dataset Split',
        ylabel='Number of Events'
    )
    fall_counts.plot(kind='bar', ax=axes[1], rot=0)
    axes[1].set(title='Fall Type Distribution', xlabel='Dataset Split', ylabel='Number of Events')
    plt.tight_layout()
    save_chart(experiment, fig, "dataset_fall_distributions.png")
    plt.close(fig)
    duration_stats = labels_table.groupby('split')['duration_s'].describe().round(2)
    print('Fall Duration Statistics (seconds):')
    save_table(experiment, duration_stats, "dataset_duration_statistics.csv", index=True)


def extract_recording_features(experiment: ExperimentState):
    """The original 56 radar-motion features were extracted or restored from validated caches."""
    experiment.X_all = {}
    experiment.durations = {}
    for path in experiment.train_paths + experiment.val_paths:
        sid = stream_id_from_path(experiment, path)
        experiment.X_all[sid], experiment.durations[sid] = extract_features(
            experiment,
            path,
            bin_s=experiment.BIN_S,
            cache_dir=experiment.CACHE_DIR,
            chunk_frames=experiment.CHUNK_FRAMES,
            force=experiment.FORCE_RECOMPUTE
        )
    assert all((x.shape[1] == 56 for x in experiment.X_all.values()))
    experiment.TRAIN_IDS = [stream_id_from_path(experiment, p) for p in experiment.train_paths]
    experiment.VAL_IDS = [stream_id_from_path(experiment, p) for p in experiment.val_paths]
    experiment.VAL_DURATIONS = {sid: experiment.durations[sid] for sid in experiment.VAL_IDS}
    print('Feature streams:', len(experiment.X_all), '| Bin duration:', experiment.BIN_S, 's')


def preprocess_stream(experiment: ExperimentState, path: Path, chunk_frames: int=5000):
    """Extract motion energy from a continuous three-radar UWB recording."""
    if chunk_frames <= 0:
        raise ValueError('chunk_frames must be greater than zero')
    alpha = experiment.ema_alpha(experiment.TAU_S, experiment.RATE_HZ)
    b, a = ([1 - alpha], [1, -alpha])
    with h5py.File(path, 'r') as file:
        cir = file['cir']
        if cir.ndim != 3 or cir.shape[0] != experiment.REQUIRED_RADARS or cir.shape[2] != experiment.RANGE_BINS:
            raise ValueError(f'Unexpected CIR shape: {cir.shape}')
        n_radars, n_frames, n_bins = cir.shape
        if n_frames == 0:
            raise ValueError('Empty radar recording')
        residual_energy = np.empty((n_radars, n_frames), dtype=np.float32)
        difference_energy = np.empty_like(residual_energy)
        filter_state = None
        previous_frame = None
        for start in range(0, n_frames, chunk_frames):
            end = min(start + chunk_frames, n_frames)
            raw = cir[:, start:end, :].astype(np.float64)
            if filter_state is None:
                zi = lfilter_zi(b, a)
                filter_state = zi.reshape(1, 1, 1) * raw[:, :1, :]
            background, filter_state = lfilter(b, a, raw, axis=1, zi=filter_state)
            residual = raw - background
            residual_energy[:, start:end] = np.sum(residual ** 2, axis=2)
            if previous_frame is None:
                previous = raw[:, :1, :]
            else:
                previous = previous_frame
            difference = np.diff(raw, axis=1, prepend=previous)
            difference_energy[:, start:end] = np.sum(difference ** 2, axis=2)
            previous_frame = raw[:, -1:, :].copy()
    return (residual_energy, difference_energy, n_frames)


def bin_motion_energy(experiment: ExperimentState, energy: np.ndarray, frames_per_bin: int=10):
    """Calculate mean and peak energy for each time bin."""
    cuts = np.arange(0, energy.shape[1], frames_per_bin)

    totals = np.add.reduceat(
        energy.astype(np.float64), cuts, axis=1
    )

    counts = np.minimum(
        frames_per_bin, energy.shape[1] - cuts
    )

    mean_energy = totals / counts[None, :]
    peak_energy = np.maximum.reduceat(energy, cuts, axis=1)

    return mean_energy.astype(np.float32), peak_energy.astype(np.float32)


def normalize_motion(experiment: ExperimentState, energy: np.ndarray):
    """Scale each radar-energy channel relative to its stream median."""
    median = np.median(energy, axis=1, keepdims=True)
    scale = np.maximum(median, 1e-12)

    normalized = np.clip(
        energy.astype(np.float64) / scale, 0, 1e10
    )

    return np.log1p(normalized).astype(np.float32)


def make_features(
    experiment: ExperimentState,
    residual_energy: np.ndarray,
    diff_energy: np.ndarray,
    bin_s: float=0.2
) -> np.ndarray:
    """Extract 56 motion features at the selected bin duration."""
    if residual_energy.shape != diff_energy.shape:
        raise ValueError('Residual and difference energies must have matching shapes')
    if residual_energy.ndim != 2 or residual_energy.shape[0] != 3:
        raise ValueError('Expected energy arrays with shape (3, T)')
    if residual_energy.shape[1] == 0:
        raise ValueError('Cannot extract features from an empty recording')
    frames_per_bin = round(bin_s * experiment.RATE_HZ)
    if frames_per_bin < 1 or not np.isclose(frames_per_bin / experiment.RATE_HZ, bin_s):
        raise ValueError('Invalid feature-bin duration')

    def window(seconds):
        size = max(1, round(seconds / bin_s))
        return size if size % 2 else size + 1
    short, medium, long = (window(0.6), window(1.8), window(4.2))
    residual_mean, residual_peak = bin_motion_energy(experiment, residual_energy, frames_per_bin)
    diff_mean, diff_peak = bin_motion_energy(experiment, diff_energy, frames_per_bin)
    channels = np.concatenate([
        normalize_motion(experiment, residual_mean),
        normalize_motion(experiment, diff_mean),
        normalize_motion(experiment, residual_peak),
        normalize_motion(experiment, diff_peak)
    ], axis=0)
    motion = channels[:6]
    features = [channels.T]
    for size in (short, medium, long):
        smoothed = uniform_filter1d(motion, size=size, axis=1, mode='nearest')
        features.append(smoothed.T)
    mean = uniform_filter1d(motion, size=medium, axis=1, mode='nearest')
    mean_sq = uniform_filter1d(motion ** 2, size=medium, axis=1, mode='nearest')
    variability = np.sqrt(np.maximum(mean_sq - mean ** 2, 0))
    features.append(variability.T)
    peak_motion = maximum_filter1d(motion, size=medium, axis=1, mode='nearest')
    features.append(peak_motion.T)
    short_motion = uniform_filter1d(motion, size=short, axis=1, mode='nearest')
    if motion.shape[1] >= 2:
        derivative = np.gradient(short_motion, bin_s, axis=1)
    else:
        derivative = np.zeros_like(motion)
    features.append(np.clip(derivative, -30, 30).T)
    for start in (0, 3):
        radar = channels[start:start + 3]
        ordered = np.sort(radar, axis=0)
        features.extend([
            ordered[2, :, None],
            ordered[1, :, None],
            (ordered[2] - ordered[1])[:, None],
            np.std(radar, axis=0)[:, None]
        ])
    result = np.concatenate(features, axis=1).astype(np.float32)
    return np.nan_to_num(result, nan=0, posinf=30, neginf=-30)


def create_fall_labels(experiment: ExperimentState, stream_id: str, n_bins: int, truth: list[dict], bin_s: float=0.2):
    """Create fall labels and valid training masks at 5 Hz."""
    bin_times = (np.arange(n_bins) + 0.5) * bin_s
    labels = np.zeros(n_bins, dtype=np.uint8)
    ignored_core = np.zeros(n_bins, dtype=bool)
    ignored_margin = np.zeros(n_bins, dtype=bool)
    uncertain_mask = np.zeros(n_bins, dtype=bool)
    events = [event for event in truth if event['stream_id'] == stream_id]
    for event in events:
        if not event['ignore']:
            continue
        start = float(event['t_start'])
        end = float(event['t_end'])
        ignored_core |= (bin_times >= start) & (bin_times < end)
        ignored_margin |= (bin_times >= start - experiment.IGNORE_MARGIN_S) & (bin_times < end + experiment.IGNORE_MARGIN_S)
    for event in events:
        if event['ignore']:
            continue
        start = float(event['t_start'])
        end = float(event['t_end'])
        labels[(bin_times >= start) & (bin_times < end)] = 1
        if experiment.BOUNDARY_MARGIN_S > 0:
            uncertain_mask |= np.abs(bin_times - start) < experiment.BOUNDARY_MARGIN_S
            uncertain_mask |= np.abs(bin_times - end) < experiment.BOUNDARY_MARGIN_S
    valid_mask = ~ignored_margin
    valid_mask[labels == 1] = True
    valid_mask[ignored_core] = False
    valid_mask[uncertain_mask] = False
    return (labels, valid_mask)


def extract_features(
    experiment: ExperimentState,
    path: Path,
    bin_s: float=0.2,
    feature_fn=None,
    cache_dir: Path=None,
    chunk_frames: int=5000,
    force: bool=False
) -> tuple[np.ndarray, float]:
    """Extract or load cached radar features at the requested resolution."""
    if cache_dir is None:
        cache_dir = experiment.CACHE_DIR
    if bin_s <= 0:
        raise ValueError('bin_s must be positive')
    frames_per_bin = round(bin_s * experiment.RATE_HZ)
    if frames_per_bin < 1 or not np.isclose(frames_per_bin / experiment.RATE_HZ, bin_s):
        raise ValueError('bin_s must correspond to a whole number of radar frames')
    if feature_fn is None:
        feature_fn = partial(make_features, experiment)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stream_id = stream_id_from_path(experiment, path)
    resolution = f'{int(round(bin_s * 1000))}ms'
    cache_path = cache_dir / f'{stream_id}_{experiment.FEATURE_VERSION}_{resolution}.npz'
    source = path.stat()
    if cache_path.exists() and (not force):
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                valid = (
                    str(data['feature_version'].item()) == experiment.FEATURE_VERSION
                    and np.isclose(float(data['bin_s'].item()), bin_s)
                    and int(data['frames_per_bin'].item()) == frames_per_bin
                    and int(data['source_size'].item()) == source.st_size
                    and int(data['source_mtime_ns'].item()) == source.st_mtime_ns
                )
                if valid:
                    features = data['features'].astype(np.float32)
                    if features.ndim != 2 or features.shape[1] != 56:
                        raise ValueError('Invalid cached feature shape')
                    print(f'Loaded cached features: {stream_id} ({resolution})')
                    return (features, float(data['duration_s'].item()))
        except (OSError, KeyError, ValueError, EOFError):
            print(f'Invalid cache for {stream_id}. Recalculating.')
    started = time.perf_counter()
    residual_energy, diff_energy, n_frames = preprocess_stream(
        experiment,
        path,
        chunk_frames=chunk_frames
    )
    features = feature_fn(residual_energy, diff_energy, bin_s=bin_s).astype(np.float32)
    expected_bins = int(np.ceil(n_frames / frames_per_bin))
    if features.ndim != 2 or features.shape[1] != 56:
        raise ValueError(f'Expected 56 features, got {features.shape}')
    if abs(len(features) - expected_bins) > 1:
        raise ValueError(f'{stream_id}: Expected approximately {expected_bins} bins at {bin_s}s, got {len(features)}. Check the feature aggregation size.')
    if not np.isfinite(features).all():
        raise ValueError(f'Non-finite features: {stream_id}')
    duration_s = n_frames / experiment.RATE_HZ
    np.savez_compressed(
        cache_path,
        features=features,
        duration_s=np.float64(duration_s),
        bin_s=np.float64(bin_s),
        frames_per_bin=np.int64(frames_per_bin),
        source_size=np.int64(source.st_size),
        source_mtime_ns=np.int64(source.st_mtime_ns),
        feature_version=np.array(experiment.FEATURE_VERSION)
    )
    print(f'Extracted {stream_id} ({resolution}): {n_frames:,} frames, {features.shape[0]:,} time bins, {features.shape[1]} features ({time.perf_counter() - started:.1f}s)')
    return (features, duration_s)


def inspect_training_preview(experiment: ExperimentState):
    """An annotated training fall and source-segment joins were examined in the radar preview."""
    assert experiment.PREVIEW_STREAM.startswith('train_'), 'Select a training stream.'
    preview_events = [r for r in experiment.truth if r['stream_id'] == experiment.PREVIEW_STREAM and (not r['ignore'])]
    assert preview_events, f'No evaluable falls found in {experiment.PREVIEW_STREAM}'
    assert 0 <= experiment.PREVIEW_EVENT_NUMBER < len(preview_events), 'Invalid event index.'
    selected_event = preview_events[experiment.PREVIEW_EVENT_NUMBER]
    preview_path = experiment.TRAIN_DIR / f"stream_{experiment.PREVIEW_STREAM.split('_')[-1]}.h5"
    assert preview_path.is_file(), f'Recording not found: {preview_path}'
    with h5py.File(preview_path, 'r') as f:
        shape = f['cir'].shape
        n = shape[1]
        experiment.ev_start = selected_event['t_start']
        experiment.ev_end = selected_event['t_end']
        stream_t0 = float(f['t'][0])
        i0 = max(0, int(np.floor((experiment.ev_start - experiment.SECONDS_BEFORE - stream_t0) * experiment.RATE_HZ)))
        i1 = min(n, int(np.ceil((experiment.ev_end + experiment.SECONDS_AFTER - stream_t0) * experiment.RATE_HZ)) + 1)
        radar_serials = f['radar_serials'][:]
        raw = f['cir'][:, i0:i1, :].astype(np.float32)
        experiment.times = f['t'][i0:i1].astype(float)
    print('Original HDF5 shape:', shape)
    print('Extracted shape:', raw.shape)
    print(f'Time interval: {experiment.times[0]:.2f}-{experiment.times[-1]:.2f} s')
    print('Radars:', radar_serials)
    print('Selected event:', selected_event['stream_id'])
    print(f'Fall interval: {experiment.ev_start:.2f}-{experiment.ev_end:.2f} s')
    assert raw.shape[1] > 2 and np.isfinite(raw).all()
    preview_signal = raw.astype(np.float64)
    residual_preview = experiment.subtract_background(
        preview_signal,
        tau_s=experiment.TAU_S,
        rate_hz=experiment.RATE_HZ
    )
    experiment.residual_energy = np.sum(residual_preview.astype(np.float64) ** 2, axis=2).astype(np.float32)
    preview_difference = np.diff(preview_signal, axis=1, prepend=preview_signal[:, :1, :])
    experiment.difference_energy = np.sum(preview_difference ** 2, axis=2).astype(np.float32)
    assert experiment.residual_energy.shape == experiment.difference_energy.shape == raw.shape[:2]
    print('Preview energies:', experiment.residual_energy.shape, experiment.difference_energy.shape)
    join_table = pd.read_csv(experiment.COMPOSITION_CSV)
    join_table = join_table[join_table['stream_id'] == experiment.PREVIEW_STREAM].copy()
    near = join_table[(join_table['t_start'] <= float(experiment.times[-1]) + 1) & (join_table['t_end'] >= float(experiment.times[0]) - 1)]
    print('Source segments intersecting this preview window:')
    save_table(experiment, near[['segment_id', 'kind', 'label', 't_start', 't_end']].round(3), "preview_source_segments.csv")
    experiment.start_joins = sorted(near.loc[near['t_start'].between(experiment.times[0], experiment.times[-1]), 't_start'].unique())
    fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    for k in range(3):
        ax.plot(
            experiment.times,
            np.log10(np.maximum(experiment.residual_energy[k], 1e-12)),
            lw=1,
            label=f'Radar {k + 1}: log10 residual energy'
        )
    for j, join_time in enumerate(experiment.start_joins):
        ax.axvline(
            float(join_time),
            color='tab:red',
            ls='--',
            lw=1.4,
            label='Source-segment start' if j == 0 else '_nolegend_'
        )
    ax.axvspan(
        experiment.ev_start,
        experiment.ev_end,
        color='limegreen',
        alpha=0.17,
        label='Annotated fall'
    )
    ax.set(
        xlim=(float(experiment.times[0]), float(experiment.times[-1])),
        xlabel='Stream time (s)',
        ylabel='log10 residual energy',
        title='Background Residual Energy vs Synthetic Segment Joins (TRAIN Diagnostic)'
    )
    ax.legend(ncol=2, fontsize=9)
    REVIEW_OUTPUTS = experiment.WORK_ROOT / 'reports' / 'visual_lab'
    REVIEW_OUTPUTS.mkdir(parents=True, exist_ok=True)
    output_path = REVIEW_OUTPUTS / 'background_residual_join_diagnostic.png'
    fig.savefig(output_path, dpi=160)
    print(f"  [CHART] {output_path.name} | folder: {output_path.parent.name}")
    plt.close(fig)


def visualise_radar_features(experiment: ExperimentState):
    """The original CIR, motion-energy and feature-level visualisations were retained."""
    preview_falls = [e for e in experiment.truth if e['stream_id'] == experiment.PREVIEW_STREAM and (not e['ignore'])]
    if preview_falls:
        event = preview_falls[0]
        stream_path = next((p for p in experiment.train_paths if stream_id_from_path(experiment, p) == experiment.PREVIEW_STREAM))
        first = max(0, int((event['t_start'] - 5) * experiment.RATE_HZ))
        last = min(int(experiment.durations[experiment.PREVIEW_STREAM] * experiment.RATE_HZ), int((event['t_end'] + 5) * experiment.RATE_HZ))
        with h5py.File(stream_path, 'r') as handle:
            cir_view = handle['cir'][:, first:last, :]
        fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
        for radar_id, axis in enumerate(axes):
            axis.imshow(
                cir_view[radar_id].T,
                origin='lower',
                aspect='auto',
                extent=(first / experiment.RATE_HZ, last / experiment.RATE_HZ, 0, experiment.RANGE_BINS)
            )
            axis.axvspan(event['t_start'], event['t_end'], alpha=0.22)
            axis.set(ylabel='Range bin', title=f'Radar {radar_id + 1}')
        axes[-1].set_xlabel('Time (s)')
        save_chart(experiment, fig, "radar_raw_cir_preview.png")
        plt.close(fig)
    X_preview = make_features(
        experiment,
        experiment.residual_energy.astype(np.float32),
        experiment.difference_energy.astype(np.float32),
        bin_s=experiment.BIN_S
    )
    feature_times = experiment.times[0] + (np.arange(len(X_preview)) + 0.5) * experiment.BIN_S
    feature_groups = [
        (0, 12, 'Mean and peak energy'),
        (12, 30, 'Temporal smoothing'),
        (30, 36, 'Local variability'),
        (36, 42, 'Local maxima'),
        (42, 48, 'Motion derivatives'),
        (48, 56, 'Radar agreement')
    ]
    assert X_preview.shape[1] == 56
    median = np.median(X_preview, axis=0)
    std = np.std(X_preview, axis=0)
    X_scaled = (X_preview - median) / np.maximum(std, 1e-05)
    X_scaled = np.clip(X_scaled, -3, 3)
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 11),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={'height_ratios': [1, 1, 3]}
    )
    for r in range(3):
        axes[0].plot(feature_times, X_preview[:, r], lw=1.2, label=f'Radar {r + 1}')
    axes[0].set(title='Background-residual motion (3 radars)', ylabel='Log-relative energy')
    axes[0].legend(ncol=3, fontsize=9)
    for r in range(3):
        axes[1].plot(feature_times, X_preview[:, r + 3], lw=1.2, label=f'Radar {r + 1}')
    axes[1].set(title='Frame-difference motion (3 radars)', ylabel='Log-relative energy')
    axes[1].legend(ncol=3, fontsize=9)
    im = axes[2].imshow(
        X_scaled.T,
        origin='lower',
        aspect='auto',
        extent=[feature_times[0] - experiment.BIN_S / 2, feature_times[-1] + experiment.BIN_S / 2, 0, 56],
        interpolation='nearest',
        cmap='RdBu_r',
        vmin=-3,
        vmax=3
    )
    for start, end, name in feature_groups[:-1]:
        axes[2].axhline(end, color='black', linestyle='--', linewidth=0.8, alpha=0.7)
    axes[2].set_yticks([(start + end) / 2 for start, end, _ in feature_groups])
    axes[2].set_yticklabels([name for _, _, name in feature_groups], fontsize=9)
    axes[2].set(title='56 engineered motion features', xlabel='Stream time (seconds)')
    fig.colorbar(im, ax=axes[2], pad=0.01, label='Standardised feature value')
    for ax in axes:
        ax.axvspan(
            experiment.ev_start,
            experiment.ev_end,
            color='limegreen',
            alpha=0.18,
            label='Annotated fall'
        )
        for transition_index, transition_time in enumerate(experiment.start_joins):
            ax.axvline(
                transition_time,
                color='black',
                linestyle=':',
                linewidth=1.3,
                label='Segment transition' if transition_index == 0 else '_nolegend_'
            )
    axes[0].legend(ncol=5, fontsize=9)
    axes[-1].set_xlim(experiment.times[0], experiment.times[-1])
    save_chart(experiment, fig, "radar_feature_heatmap.png")
    plt.close(fig)
    feature_summary = pd.DataFrame([
        {'Feature columns': f'{start}–{end - 1}', 'Feature group': name, 'Number of features': end - start} for start,
        end,
        name in feature_groups
    ])
    save_table(experiment, feature_summary, "feature_summary.csv", index=True)


