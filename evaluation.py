"""Validation, prediction exports, scientific plots, and inference benchmarking.
Saved classifiers and selected decoders are reused throughout evaluation."""
from __future__ import annotations
from experiment_state import ExperimentState

from IPython.display import display
from pathlib import Path
from scipy.ndimage import uniform_filter1d
import csv
import h5py
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
import torch

from data_processing import (
    extract_features,
    save_chart,
    save_table,
)

from modeling import (
    blend_probabilities,
    decode_streams,
    model_decoder,
    model_scores,
    normalise_features,
    predict_continuous,
)

def summary_row(experiment: ExperimentState, name, report):
    ranking = report['ranking_score']
    return {
        'Model': name,
        'Ranking F1': ranking['f1_mean'],
        'False alarms/h': ranking['false_alarms_per_hour'],
        'Median start error (s)': ranking['start_error_median_abs'],
        **{f'F1 {theta}': report['by_theta'][str(theta)]['f1'] for theta in (0.1, 0.3, 0.5, 0.7)}
    }


def evaluate_frozen(
    experiment: ExperimentState,
    name,
    feature_map,
    normalized_map,
    duration_map,
    reference_events=None,
    output_dir=None
):
    if output_dir is None:
        output_dir = experiment.REPORT_DIR
    scores = model_scores(experiment, name, feature_map, normalized_map)
    decoder, correction = model_decoder(experiment, name)
    detections = decode_streams(experiment, scores, decoder, duration_map, correction)
    path = output_dir / f'{name}_predictions.csv'
    save_predictions(experiment, path, detections)
    verified = experiment.validate_predictions(path, duration_map)
    report = experiment.evaluate(
        reference_events,
        verified,
        duration_map
    ) if reference_events is not None else None
    if report is not None:
        (output_dir / f'{name}_metrics.json').write_text(json.dumps(report, indent=2, default=str))
    return {'probabilities': scores, 'events': detections, 'report': report, 'csv': path}


def evaluate_validation(experiment: ExperimentState):
    """The frozen classical, neural and fusion models were scored on held-out validation recordings."""
    experiment.ALL_MODEL_NAMES = [*experiment.MODEL_NAMES, *experiment.NN_MODEL_NAMES, experiment.FUSION_NAME]
    validation_features = {sid: experiment.X_all[sid] for sid in experiment.VAL_IDS}
    validation_normalized = {sid: experiment.NN_NORMALIZED[sid] for sid in experiment.VAL_IDS}
    experiment.VALIDATION_RESULTS = {}
    for name in experiment.ALL_MODEL_NAMES:
        experiment.VALIDATION_RESULTS[name] = evaluate_frozen(
            experiment,
            name,
            validation_features,
            validation_normalized,
            experiment.VAL_DURATIONS,
            experiment.truth
        )
        print(f"{name:24} F1 = {experiment.VALIDATION_RESULTS[name]['report']['ranking_score']['f1_mean']:.4f}")
    experiment.VALIDATION_TABLE = pd.DataFrame([summary_row(
        experiment,
        name,
        experiment.VALIDATION_RESULTS[name]['report']
    ) for name in experiment.ALL_MODEL_NAMES]).set_index('Model')
    experiment.VALIDATION_TABLE.to_csv(experiment.REPORT_DIR / 'model_validation_comparison.csv')
    display(experiment.VALIDATION_TABLE.round(4))


def save_predictions(experiment: ExperimentState, path: Path, predictions: list[dict]):
    """Save detected fall events in the ABC2027 submission format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ('stream_id', 't_start', 't_end', 'score')
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for event in predictions:
            writer.writerow({
                'stream_id': event['stream_id'],
                't_start': f"{event['t_start']:.3f}",
                't_end': f"{event['t_end']:.3f}",
                'score': f"{event['score']:.8f}"
            })


def export_event_predictions(experiment: ExperimentState, path, events, valid_durations):
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = []
    for event in sorted(events, key=lambda e: (e['stream_id'], e['t_start'])):
        sid = event['stream_id']
        if sid not in valid_durations:
            raise ValueError(f'Unrecognised stream ID: {sid}')
        start, end, score = (float(event['t_start']), float(event['t_end']), float(event['score']))
        raw_alarm = event.get('t_alarm')
        alarm = start if raw_alarm is None else float(raw_alarm)
        if not np.isfinite([start, end, score, alarm]).all():
            raise ValueError(f'Invalid event: {event}')
        if not (0 <= start < end <= valid_durations[sid] + 1e-06 and 0 <= score <= 1 and (start <= alarm <= end)):
            raise ValueError(f'Invalid event timing or score: {event}')
        cleaned.append({
            'stream_id': sid,
            't_start': f'{start:.3f}',
            't_end': f'{end:.3f}',
            'score': f'{score:.8f}',
            't_alarm': f'{alarm:.3f}'
        })
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=experiment.SUBMISSION_FIELDS)
        writer.writeheader()
        writer.writerows(cleaned)
    experiment.validate_predictions(path, valid_durations)
    return path


def export_submissions(experiment: ExperimentState):
    """Validation event submissions were exported using the official required columns."""
    experiment.SUBMISSION_FIELDS = ('stream_id', 't_start', 't_end', 'score', 't_alarm')
    experiment.SUBMISSION_DIR = experiment.WORK_ROOT / 'reports' / 'event_submissions'
    experiment.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    INDIVIDUAL_RANKING = experiment.VALIDATION_TABLE.loc[[*experiment.MODEL_NAMES, *experiment.NN_MODEL_NAMES]].sort_values('Ranking F1', ascending=False)
    experiment.SUBMISSION_MODELS = list(dict.fromkeys([*INDIVIDUAL_RANKING.index[:3], experiment.FUSION_NAME]))
    experiment.VALIDATION_EXPORTS = {}
    for name in experiment.SUBMISSION_MODELS:
        path = experiment.SUBMISSION_DIR / 'validation' / f'{name}_predictions.csv'
        experiment.VALIDATION_EXPORTS[name] = export_event_predictions(
            experiment,
            path,
            experiment.VALIDATION_RESULTS[name]['events'],
            experiment.VAL_DURATIONS
        )
    print('Frozen submission model list:', experiment.SUBMISSION_MODELS)


def display_test_results(experiment: ExperimentState):
    """Display the top three tested models ranked by held-out validation F1."""
    if not getattr(experiment, 'TEST_RESULTS', None):
        print('  [SKIPPED] No test predictions are available.')
        return

    # Select only models for which test inference has completed successfully.
    tested_models = list(experiment.TEST_RESULTS)
    top_three = experiment.VALIDATION_TABLE.loc[tested_models].sort_values(
        ['Ranking F1', 'False alarms/h', 'Median start error (s)'],
        ascending=[False, True, True],
        na_position='last',
    ).head(3)

    rows = []
    for position, (name, validation) in enumerate(top_three.iterrows(), start=1):
        result = experiment.TEST_RESULTS[name]
        row = {
            'Rank': position,
            'Model': name,
            'Validation F1': validation['Ranking F1'],
            'Validation false alarms/h': validation['False alarms/h'],
            'Test streams': len(result['probabilities']),
            'Predicted test events': len(result['events']),
        }

        # Calculate actual test metrics only if test annotations were supplied.
        if result['report'] is not None:
            ranking = result['report']['ranking_score']
            row.update({
                'Test F1': ranking['f1_mean'],
                'Test false alarms/h': ranking['false_alarms_per_hour'],
                'Test median start error (s)': ranking['start_error_median_abs'],
            })
        rows.append(row)

    experiment.TEST_TOP3_TABLE = pd.DataFrame(rows).set_index('Rank')
    save_table(experiment, experiment.TEST_TOP3_TABLE, 'test_top3_summary.csv', index=True)

    print('\n' + '=' * 76)
    print('  TEST PREDICTIONS | TOP 3 MODELS BY VALIDATION F1')
    print('=' * 76)
    with pd.option_context(
        'display.max_columns', None,
        'display.width', 180,
        'display.float_format', '{:.4f}'.format,
    ):
        display(experiment.TEST_TOP3_TABLE)

    if not any(result['report'] is not None for result in experiment.TEST_RESULTS.values()):
        print('  Test ground truth unavailable: test F1 cannot be calculated.')
    print('  Models were ranked using validation F1, not test prediction counts.')


def run_test_inference(experiment: ExperimentState):
    """The frozen models were applied to test recordings when the test split was available."""
    experiment.TEST_RESULTS, TEST_EXPORTS, TEST_DURATIONS = ({}, {}, {})
    if not experiment.test_paths:
        print('No held-out test recordings detected. Validation exports are available.')
    else:
        TEST_FEATURES = {}
        experiment.TEST_FEATURES = TEST_FEATURES
        for path in experiment.test_paths:
            sid = f"test_{int(path.stem.split('_')[-1]):02d}"
            if sid in TEST_FEATURES:
                raise ValueError(f'Duplicate test stream identifier: {sid}')
            TEST_FEATURES[sid], TEST_DURATIONS[sid] = extract_features(
                experiment,
                path,
                bin_s=experiment.BIN_S,
                cache_dir=experiment.CACHE_DIR / 'heldout_test',
                chunk_frames=experiment.CHUNK_FRAMES,
                force=experiment.FORCE_RECOMPUTE
            )
        test_normalized = {sid: normalise_features(experiment, features) for sid, features in TEST_FEATURES.items()}
        test_annotation_candidates = [
            experiment.TEST_DIR / 'streams_events.csv',
            experiment.TEST_DIR / 'test_events.csv',
            experiment.WORK_ROOT / 'test_events.csv',
            experiment.WORK_ROOT / 'streams_test_events.csv'
        ]
        test_ground_truth_file = next((p for p in test_annotation_candidates if p.is_file()), None)
        test_ground_truth = experiment.load_ground_truth(test_ground_truth_file, ignore_flagged=True) if test_ground_truth_file is not None else None
        for name in experiment.SUBMISSION_MODELS:
            experiment.TEST_RESULTS[name] = evaluate_frozen(
                experiment,
                name,
                TEST_FEATURES,
                test_normalized,
                TEST_DURATIONS,
                test_ground_truth,
                experiment.REPORT_DIR / 'test'
            )
            TEST_EXPORTS[name] = export_event_predictions(
                experiment,
                experiment.SUBMISSION_DIR / 'test' / f'{name}_predictions.csv',
                experiment.TEST_RESULTS[name]['events'],
                TEST_DURATIONS
            )
            print(name, '| Held-out events:', len(experiment.TEST_RESULTS[name]['events']))
        if test_ground_truth is not None:
            heldout_table = pd.DataFrame([
                summary_row(experiment, name, experiment.TEST_RESULTS[name]['report'])
                for name in experiment.SUBMISSION_MODELS
            ]).set_index('Model')
            save_table(experiment, heldout_table, 'test_validation_metrics.csv', index=True)
    submission_manifest = pd.DataFrame([{
        'Model': name,
        'Validation CSV': str(experiment.VALIDATION_EXPORTS[name]),
        'Test CSV': str(TEST_EXPORTS[name]) if name in TEST_EXPORTS else 'Not available'
    } for name in experiment.SUBMISSION_MODELS])
    submission_manifest.to_csv(experiment.SUBMISSION_DIR / 'submission_manifest.csv', index=False)
    print(f"  [TABLE] submission_manifest.csv | folder: {experiment.SUBMISSION_DIR.name}")
    if experiment.TEST_RESULTS:
        visible_stream = next(iter(TEST_DURATIONS))
        fig, axes = plt.subplots(
            len(experiment.SUBMISSION_MODELS),
            1,
            figsize=(13, 2.3 * len(experiment.SUBMISSION_MODELS)),
            sharex=True,
            constrained_layout=True
        )
        for axis, name in zip(np.atleast_1d(axes), experiment.SUBMISSION_MODELS):
            scores = experiment.TEST_RESULTS[name]['probabilities'][visible_stream]
            axis.plot((np.arange(len(scores)) + 0.5) * experiment.BIN_S, scores, linewidth=0.9)
            for event in experiment.TEST_RESULTS[name]['events']:
                if event['stream_id'] == visible_stream:
                    axis.hlines(0.98, event['t_start'], event['t_end'], linewidth=2)
            axis.set(title=name, ylabel='P(fall)', ylim=(-0.05, 1.08))
        axes[-1].set_xlabel('Test recording time (s)')
        fig.savefig(experiment.REPORT_DIR / 'test_event_timeline.png', dpi=180, bbox_inches='tight')
        # chart_file = experiment.REPORT_DIR / 'test_event_timeline.png'
        # print(f'  [CHART] {chart_file.name} | folder: {chart_file.parent.name}')
        plt.close(fig)


def plot_test_event_previews(experiment: ExperimentState, model_name, selection='first'):
    """Render five-panel views of predicted falls from every available test stream."""
    if model_name is None:
        print('Test event plots are unavailable without held-out test recordings.')
        return
    if selection not in {'first', 'last'}:
        raise ValueError("selection must be 'first' or 'last'")
    predicted_events = experiment.TEST_RESULTS[model_name]['events']
    predicted_probabilities = experiment.TEST_RESULTS[model_name]['probabilities']
    preview_decoder, _ = model_decoder(experiment, model_name)
    for stream_id, stream_path in experiment.TEST_PATHS.items():
        stream_events = sorted((event for event in predicted_events if event['stream_id'] == stream_id), key=lambda event: float(event['t_start']))
        stream_events = stream_events[:experiment.PREVIEW_MAX_EVENTS] if selection == 'first' else stream_events[-experiment.PREVIEW_MAX_EVENTS:]
        if not stream_events:
            print(f'{stream_id}: No predicted falls for {model_name}.')
            continue
        probabilities = np.asarray(predicted_probabilities[stream_id], dtype=float).reshape(-1)
        smoothed = uniform_filter1d(probabilities, size=preview_decoder.smooth_bins, mode='nearest')
        probability_times = (np.arange(len(probabilities)) + 0.5) * experiment.BIN_S
        with h5py.File(stream_path, 'r') as handle:
            timestamps = handle['t'][:]
            cir = handle['cir']
            serials = np.asarray(handle['radar_serials'][:])
            for event_index, event in enumerate(stream_events, start=1):
                start, end = (float(event['t_start']), float(event['t_end']))
                view_start = max(0.0, start - experiment.PREVIEW_MARGIN)
                view_end = min(float(timestamps[-1]), end + experiment.PREVIEW_MARGIN)
                frame_start = int(np.searchsorted(timestamps, view_start))
                frame_end = int(np.searchsorted(timestamps, view_end, side='right'))
                if frame_end - frame_start < 2:
                    print(f'{stream_id}: Insufficient frames around {start:.3f}s')
                    continue
                radar_times = timestamps[frame_start:frame_end]
                radar_data = np.asarray(cir[:, frame_start:frame_end, :])
                background = np.median(radar_data, axis=1, keepdims=True)
                radar_energy = np.mean((radar_data - background) ** 2, axis=2)
                inside = (probability_times >= view_start) & (probability_times <= view_end)
                fig, axes = plt.subplots(5, 1, figsize=(16, 13), constrained_layout=True)
                for radar_index, axis in enumerate(axes[:3]):
                    image = axis.imshow(
                        radar_data[radar_index].T,
                        origin='lower',
                        aspect='auto',
                        extent=[radar_times[0], radar_times[-1], 0, radar_data.shape[2] - 1],
                        interpolation='nearest'
                    )
                    axis.set(ylabel='Range bin', title=f'Radar {radar_index + 1} | Serial {serials[radar_index]}')
                    fig.colorbar(image, ax=axis, pad=0.01, label='CIR amplitude')
                for radar_index in range(experiment.REQUIRED_RADARS):
                    axes[3].plot(
                        radar_times,
                        radar_energy[radar_index],
                        linewidth=1.2,
                        label=f'Radar {radar_index + 1}'
                    )
                axes[3].set(ylabel='Residual energy', title='Background-subtracted radar activity energy')
                axes[3].legend(loc='upper right', fontsize=8)
                axes[4].plot(
                    probability_times[inside],
                    smoothed[inside],
                    color='tab:blue',
                    linewidth=1.8,
                    label=f'{model_name} fall probability'
                )
                axes[4].axhline(
                    preview_decoder.threshold,
                    color='black',
                    linestyle='--',
                    label=f'Threshold = {preview_decoder.threshold:g}'
                )
                axes[4].set(
                    ylabel='Fall probability',
                    xlabel='Time in original recording (seconds)',
                    ylim=(0, 1.05),
                    title=f'{model_name} prediction'
                )
                axes[4].legend(loc='upper right', fontsize=8)
                for axis in axes:
                    axis.axvspan(start, end, color='limegreen', alpha=0.15)
                    axis.axvline(start, color='green', linestyle='--', linewidth=1.3)
                    axis.axvline(end, color='red', linestyle='--', linewidth=1.3)
                    axis.set_xlim(view_start, view_end)
                fig.suptitle(f"{stream_id} | {selection.title()} fall {event_index} | Start: {start:.2f}s | End: {end:.2f}s | Score: {float(event['score']):.4f}", fontsize=14)
                output_path = experiment.PREVIEW_DIR / f'{stream_id}_{model_name}_{selection}_fall_{event_index:02d}_radar_energy_probability.png'
                fig.savefig(output_path, dpi=150, bbox_inches='tight')
                # chart_file = output_path
                # print(f'  [CHART] {chart_file.name} | folder: {chart_file.parent.name}')
                plt.close(fig)


def plot_neural_learning_curves(experiment: ExperimentState):
    """Plot available training and calibration metrics without assuming AP or F1."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4), constrained_layout=True)
    for name, curve in experiment.NN_LEARNING_CURVES.items():
        if curve is None or curve.empty:
            continue
        if 'train_bce' in curve:
            axes[0].plot(curve['epoch'], curve['train_bce'], label=name)
        if 'calibration_F1' in curve:
            axes[1].plot(curve['epoch'], curve['calibration_F1'], label=name)
        if 'calibration_AP' in curve:
            axes[2].plot(curve['epoch'], curve['calibration_AP'], label=name)
    for ax, title, ylabel in zip(
        axes,
        ('Training loss', 'Held-out calibration F1', 'Held-out calibration AP'),
        ('Binary cross-entropy', 'F1-score', 'Average precision'),
    ):
        ax.set(title=title, xlabel='Epoch', ylabel=ylabel)
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend(ncol=2, fontsize=7)
        else:
            ax.text(0.5, 0.5, 'Not recorded', ha='center', va='center', transform=ax.transAxes)
    fig.savefig(experiment.REPORT_DIR / 'neural_learning_curves.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_validation_results(experiment: ExperimentState):
    """Validation F1, false alarms and temporal-overlap plots were generated."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
    experiment.VALIDATION_TABLE['Ranking F1'].plot.bar(ax=axes[0])
    experiment.VALIDATION_TABLE['False alarms/h'].plot.bar(ax=axes[1])
    axes[0].set(ylabel='Ranking F1', title='Held-out validation')
    axes[1].set(ylabel='False alarms/hour', title='Held-out validation')
    for axis in axes:
        axis.tick_params(axis='x', rotation=60)
        axis.grid(axis='y', alpha=0.2)
    save_chart(experiment, fig, 'validation_model_comparison.png')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    heatmap = experiment.VALIDATION_TABLE[['F1 0.1', 'F1 0.3', 'F1 0.5', 'F1 0.7']].to_numpy(float)
    image = ax.imshow(heatmap, aspect='auto', vmin=0, vmax=1)
    ax.set_xticks(range(4), ['0.1', '0.3', '0.5', '0.7'])
    ax.set_yticks(range(len(experiment.VALIDATION_TABLE)), experiment.VALIDATION_TABLE.index)
    ax.set(xlabel='Temporal IoU', title='Event detection F1')
    fig.colorbar(image, ax=ax, label='F1')
    save_chart(experiment, fig, 'validation_temporal_iou_heatmap.png')
    plt.close(fig)


def plot_validation_timelines(experiment: ExperimentState):
    """The validation event timeline was compared with annotated falls."""
    TIMELINE_STREAM = experiment.VAL_IDS[0]
    TIMELINE_MODELS = [*experiment.MODEL_NAMES, 'CNN_MultiScale', 'TCN', experiment.FUSION_NAME]
    fig, axes = plt.subplots(
        len(TIMELINE_MODELS),
        1,
        figsize=(14, 2.3 * len(TIMELINE_MODELS)),
        sharex=True,
        constrained_layout=True
    )
    for axis, name in zip(np.atleast_1d(axes), TIMELINE_MODELS):
        scores = experiment.VALIDATION_RESULTS[name]['probabilities'][TIMELINE_STREAM]
        time_axis = (np.arange(len(scores)) + 0.5) * experiment.BIN_S
        axis.plot(time_axis, scores, linewidth=0.9)
        axis.axhline(model_decoder(experiment, name)[0].threshold, linestyle='--', linewidth=0.8)
        for event in experiment.truth:
            if event['stream_id'] == TIMELINE_STREAM and (not event['ignore']):
                axis.axvspan(event['t_start'], event['t_end'], alpha=0.15)
        for event in experiment.VALIDATION_RESULTS[name]['events']:
            if event['stream_id'] == TIMELINE_STREAM:
                axis.hlines(0.98, event['t_start'], event['t_end'], linewidth=2)
        axis.set(ylabel='P(fall)', title=name, ylim=(-0.05, 1.08))
    axes[-1].set_xlabel('Time within validation stream (s)')
    fig.savefig(experiment.REPORT_DIR / 'validation_event_timeline.png', dpi=180, bbox_inches='tight')
    # chart_file = experiment.REPORT_DIR / 'validation_event_timeline.png'
    # print(f'  [CHART] {chart_file.name} | folder: {chart_file.parent.name}')
    plt.close(fig)


def plot_test_predictions(experiment: ExperimentState):
    """Detected events were visualised around the first and last predictions in test recordings."""
    experiment.PREVIEW_DIR = experiment.WORK_ROOT / 'reports' / 'test_prediction_visualisations'
    experiment.PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    experiment.TEST_PATHS = {f"test_{int(path.stem.split('_')[-1]):02d}": path for path in experiment.test_paths}
    PREVIEW_MODEL = (
        experiment.FUSION_NAME
        if experiment.FUSION_NAME in experiment.TEST_RESULTS
        else experiment.SUBMISSION_MODELS[0]
        if experiment.TEST_RESULTS
        else None
    )
    experiment.PREVIEW_MAX_EVENTS = 4
    experiment.PREVIEW_MARGIN = 6.0
    plot_test_event_previews(experiment, PREVIEW_MODEL, selection='first')
    plot_test_event_previews(experiment, PREVIEW_MODEL, selection='last')


def sync_device(experiment: ExperimentState):
    if experiment.NN_DEVICE.type == 'cuda':
        torch.cuda.synchronize(experiment.NN_DEVICE)


def benchmark_predict(experiment: ExperimentState, name):
    sid = experiment.BENCHMARK_STREAM_ID
    if name in experiment.CLASSICAL_MODELS:
        probabilities = experiment.CLASSICAL_MODELS[name].predict_proba(experiment.benchmark_features)[:, 1]
    elif name in experiment.NN_TRAINED:
        normalized = normalise_features(experiment, experiment.benchmark_features)
        probabilities = predict_continuous(experiment, experiment.NN_TRAINED[name], normalized)
    elif name == experiment.FUSION_NAME:
        normalized = normalise_features(experiment, experiment.benchmark_features)
        member_predictions = {member: {sid: predict_continuous(
            experiment,
            experiment.NN_TRAINED[member],
            normalized
        )} for member in experiment.FUSION_MEMBERS}
        probabilities = blend_probabilities(
            experiment,
            member_predictions,
            experiment.FUSION_WEIGHTS
        )[sid]
    else:
        raise KeyError(name)
    selected_decoder, correction = model_decoder(experiment, name)
    return decode_streams(
        experiment,
        {sid: probabilities},
        selected_decoder,
        experiment.benchmark_ids,
        correction
    )


def benchmark_model_inference(experiment: ExperimentState):
    """The ten final models were benchmarked on an identical interval using their frozen decoders."""
    experiment.BENCHMARK_STREAM_ID = experiment.VAL_IDS[0]
    BENCHMARK_MAX_BINS = 1500
    BENCHMARK_REPEATS = 3
    BENCHMARK_WARMUPS = 1
    experiment.benchmark_features = experiment.X_all[experiment.BENCHMARK_STREAM_ID][:BENCHMARK_MAX_BINS]
    benchmark_duration = len(experiment.benchmark_features) * experiment.BIN_S
    experiment.benchmark_ids = {experiment.BENCHMARK_STREAM_ID: benchmark_duration}
    BENCHMARK_ROWS = []
    for name in experiment.ALL_MODEL_NAMES:
        for _ in range(BENCHMARK_WARMUPS):
            benchmark_predict(experiment, name)
        elapsed = []
        for _ in range(BENCHMARK_REPEATS):
            sync_device(experiment)
            start = time.perf_counter()
            predictions = benchmark_predict(experiment, name)
            sync_device(experiment)
            elapsed.append(time.perf_counter() - start)
        elapsed = np.asarray(elapsed)
        decoder = model_decoder(experiment, name)[0]

        BENCHMARK_ROWS.append({
            'Model': name,
            'Threshold': decoder.threshold,
            'Minimum duration (s)': decoder.min_duration,
            'Merge gap (s)': decoder.merge_gap,
            'Smooth bins': decoder.smooth_bins,
            'Window bins': experiment.NN_WINDOW_BINS if name in experiment.NN_MODEL_NAMES or name == experiment.FUSION_NAME else 1,
            'Frames': len(experiment.benchmark_features) * experiment.FRAMES_PER_BIN,
            'Duration (s)': round(benchmark_duration, 3),
            'Mean inference (ms)': round(elapsed.mean() * 1000, 3),
            'Std (ms)': round(elapsed.std(ddof=1) * 1000, 3) if len(elapsed) > 1 else 0.0,
            'ms/bin': round(elapsed.mean() * 1000 / len(experiment.benchmark_features), 3),
            'Real-time factor': round(benchmark_duration / elapsed.mean(), 3),
            'Detected events': len(predictions)
        })
    INFERENCE_TABLE = pd.DataFrame(BENCHMARK_ROWS).set_index('Model')
    INFERENCE_TABLE.to_csv(experiment.REPORT_DIR / 'model_inference_times.csv')
    pd.DataFrame([{
        'Benchmark stream': experiment.BENCHMARK_STREAM_ID,
        'Max bins': BENCHMARK_MAX_BINS,
        'Actual bins': len(experiment.benchmark_features),
        'Bin seconds': experiment.BIN_S,
        'Duration (s)': benchmark_duration,
        'Warmups': BENCHMARK_WARMUPS,
        'Repeats': BENCHMARK_REPEATS,
        'Device': str(experiment.NN_DEVICE),
        'Includes': 'feature-to-event prediction and decoder; excludes feature extraction and disk I/O',
    }]).to_csv(experiment.REPORT_DIR / 'model_benchmark_configuration.csv', index=False)
    INFERENCE_TABLE[['Mean inference (ms)', 'Std (ms)', 'ms/bin', 'Real-time factor']].to_csv(
        experiment.REPORT_DIR / 'model_benchmark_inference_time.csv')
    display(INFERENCE_TABLE.round(4).to_string())
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    INFERENCE_TABLE['Mean inference (ms)'].plot.bar(
        yerr=INFERENCE_TABLE['Std (ms)'],
        ax=ax,
        capsize=3
    )
    ax.set(
        title=f'Model inference time on {experiment.BENCHMARK_STREAM_ID} ({benchmark_duration:.0f} s)',
        xlabel='Model',
        ylabel='Inference time (ms)'
    )
    ax.tick_params(axis='x', rotation=60)
    ax.grid(axis='y', alpha=0.2)
    fig.savefig(experiment.REPORT_DIR / 'model_inference_times.png', dpi=180, bbox_inches='tight')
    # chart_file = experiment.REPORT_DIR / 'model_inference_times.png'
    # print(f'  [CHART] {chart_file.name} | folder: {chart_file.parent.name}')
    plt.close(fig)




def benchmark_test_inference(experiment: ExperimentState):
    """Repeat full prediction+decoding on each held-out test stream, excluding I/O."""
    if not getattr(experiment, 'TEST_FEATURES', None):
        print('No test recordings: test inference timing not available.')
        return
    rows = []
    old_sid = getattr(experiment, 'BENCHMARK_STREAM_ID', None)
    old_features = getattr(experiment, 'benchmark_features', None)
    old_ids = getattr(experiment, 'benchmark_ids', None)
    repeats = int(experiment.settings.get('test_inference_repeats', 3))
    if repeats < 1:
        raise ValueError('test_inference_repeats must be positive')
    try:
        for name in experiment.SUBMISSION_MODELS:
            for sid, features in experiment.TEST_FEATURES.items():
                experiment.BENCHMARK_STREAM_ID = sid
                experiment.benchmark_features = features
                experiment.benchmark_ids = {sid: len(features) * experiment.BIN_S}
                benchmark_predict(experiment, name)  # warm-up
                samples = []
                for _ in range(repeats):
                    sync_device(experiment)
                    begin = time.perf_counter()
                    benchmark_predict(experiment, name)
                    sync_device(experiment)
                    samples.append((time.perf_counter() - begin) * 1000)
                for elapsed in samples:
                    rows.append({'Model': name, 'Test stream': sid, 'Bins': len(features),
                                 'Duration (s)': len(features) * experiment.BIN_S,
                                 'Inference (ms)': elapsed})
    finally:
        experiment.BENCHMARK_STREAM_ID = old_sid
        experiment.benchmark_features = old_features
        experiment.benchmark_ids = old_ids
    raw = pd.DataFrame(rows)
    raw.to_csv(experiment.REPORT_DIR / 'test_inference_repeats.csv', index=False)
    per_stream = raw.groupby(['Model', 'Test stream'], as_index=False).agg(
        **{'Average inference (ms)': ('Inference (ms)', 'mean'),
           'Std inference (ms)': ('Inference (ms)', 'std'),
           'Bins': ('Bins', 'first'), 'Duration (s)': ('Duration (s)', 'first')})
    per_stream.to_csv(experiment.REPORT_DIR / 'test_inference_per_stream.csv', index=False)
    summary = per_stream.groupby('Model').agg(
        **{'Test streams': ('Test stream', 'nunique'),
           'Average inference per test stream (ms)': ('Average inference (ms)', 'mean'),
           'Std across test streams (ms)': ('Average inference (ms)', 'std'),
           'Total test duration (s)': ('Duration (s)', 'sum')})
    summary['Weighted average ms/bin'] = raw.groupby('Model').apply(
        lambda x: x['Inference (ms)'].sum() / x['Bins'].sum(), include_groups=False)
    summary.to_csv(experiment.REPORT_DIR / 'test_average_inference_times.csv')
    print(summary.round(4).to_string())
