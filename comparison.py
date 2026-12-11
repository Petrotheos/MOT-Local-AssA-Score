from __future__ import annotations
import typing
import dataclasses
import collections
import pathlib
import numpy

import dataset
import evaluation


def trackers_scores_by_reference(trackers_scores: typing.Collection[evaluation.score_by_reference]):
    """Aggregates scores from multiple trackers by reference, returning a dictionary mapping each reference to a list of scores from each tracker."""

    scores: collections.defaultdict[dataset.tracking_entry.entry_reference, list[float]] = collections.defaultdict(lambda: [0.0] * len(trackers_scores))

    for tracker_index, tracker_scores in enumerate(trackers_scores):
        for ref, score in tracker_scores.items():
            scores[ref][tracker_index] = score

    return scores


def trackers_scores_by_frame_mean(trackers_scores: typing.Collection[evaluation.score_by_reference]):
    """Aggregates scores from multiple trackers by frame, returning a dictionary mapping each frame to a list of mean scores from each tracker."""

    scores: collections.defaultdict[int, list[float]] = collections.defaultdict(lambda: [0.0] * len(trackers_scores))

    for tracker_index, tracker_scores in enumerate(trackers_scores):
        tracker_scores_by_frame = collections.defaultdict[int, list[float]](list)

        for ref, score in tracker_scores.items():
            tracker_scores_by_frame[ref.frameID].append(score)

        for frame_id, scores_by_frame in tracker_scores_by_frame.items():
            scores[frame_id][tracker_index] = float(numpy.mean(scores_by_frame))

    return scores


@dataclasses.dataclass
class disagreement_entry_by_reference:
    """Represents a single entry of disagreement between trackers for a specific reference."""

    reference: dataset.tracking_entry.entry_reference = dataset.tracking_entry.entry_reference()
    scores: list[float] = dataclasses.field(default_factory=list)
    max_difference: float = 0.0


def disagreement_entries_by_reference(trackers_scores_by_ref: typing.Mapping[dataset.tracking_entry.entry_reference, list[float]]):
    return [disagreement_entry_by_reference(ref, scores, max(scores) - min(scores)) for ref, scores in trackers_scores_by_ref.items()]


@dataclasses.dataclass
class disagreement_entry_by_frame:
    """Represents a single entry of disagreement between trackers for a specific frame."""

    frameID: int = 0
    scores: list[float] = dataclasses.field(default_factory=list)
    max_mean_difference: float = 0.0


def disagreement_entries_by_frame(trackers_scores_by_frame: typing.Mapping[int, list[float]]):
    return [disagreement_entry_by_frame(frame_id, scores, max(scores) - min(scores)) for frame_id, scores in trackers_scores_by_frame.items()]


def peak_intervals(values: typing.Iterable[float]):
    """Finds intervals of peaks in a signal based on a threshold defined as the mean plus one standard deviation of the signal.

    Returns
    -
    Array-based indexed intervals : [(Start, End)]"""

    array = numpy.array(values, dtype=float)
    intervals: list[tuple[int, int]] = []

    if len(array) > 0:
        if numpy.max(array) > 0:
            threshold = numpy.mean(array) + numpy.std(array)
            is_above = (array >= threshold).astype(int)
            diff = numpy.diff(numpy.concatenate(([0], is_above, [0])))
            starts = numpy.where(diff == 1)[0]
            ends = numpy.where(diff == -1)[0] - 1
            intervals = list(zip(starts, ends))

    return intervals


@dataclasses.dataclass
class peak_frame_interval:
    start: int = 0
    end: int = 0
    max: float = 0.0
    mean: float = 0.0


def peak_frame_intervals(signal: typing.Mapping[int, float]):
    """Anomalies in a signal.

    Parameters
    -
    Signal : {FrameID: Value}

    Returns
    -
    Frame-based indexed intervals : [(Start, End, Max, Mean)]
    """

    ids = sorted(signal.keys())
    values = numpy.array([signal[id] for id in ids], dtype=float)
    intervals: list[peak_frame_interval] = []

    for start, end in peak_intervals(values):
        interval_values = values[start : end + 1]
        intervals.append(peak_frame_interval(ids[start], ids[end], float(numpy.max(interval_values)), float(numpy.mean(interval_values))))

    return intervals


def disagreement_intervals_by_reference(trackers_scores_by_ref: typing.Mapping[dataset.tracking_entry.entry_reference, list[float]]):
    """Finds frame intervals for each track separately where trackers show extreme performance differences.

    Returns
    -
    Trackers' disagreement intervals : {TrackID: [(Start, End, Max disagreement, Mean disagreement)]}
    """

    signals = collections.defaultdict[int, collections.defaultdict[int, float]](lambda: collections.defaultdict(float))

    for ref, scores in trackers_scores_by_ref.items():
        signals[ref.trackID][ref.frameID] = max(scores) - min(scores)

    peaks_by_track: dict[int, list[peak_frame_interval]] = {}

    for track_id, frame_signal in signals.items():
        peaks = peak_frame_intervals(frame_signal)

        if len(peaks) > 0:
            peaks.sort(key=lambda item: item.max, reverse=True)
            peaks_by_track[track_id] = peaks

    return [(track_id, interval) for track_id, intervals in peaks_by_track.items() for interval in intervals]


def disagreement_intervals_by_frame(trackers_scores_by_frame: typing.Mapping[int, list[float]]):
    """Finds frame intervals where trackers show extreme performance differences.

    Returns
    -
    Trackers' disagreement intervals : [(Start, End, Max disagreement, Mean disagreement)]"""

    return peak_frame_intervals({frame_id: max(scores) - min(scores) for frame_id, scores in trackers_scores_by_frame.items()})


@dataclasses.dataclass
class agreement_interval_by_reference:
    """Represents a single entry of agreement between trackers for a specific reference."""

    trackID: int = 0
    interval: peak_frame_interval = dataclasses.field(default_factory=peak_frame_interval)
    mean_score: float = 0.0


def agreement_intervals_by_reference(intervals: list[tuple[int, peak_frame_interval]], trackers_scores_by_ref: typing.Mapping[dataset.tracking_entry.entry_reference, list[float]]):
    agreement_intervals: list[agreement_interval_by_reference] = []

    for track, interval in intervals:
        scores: list[float] = []

        for frame in range(interval.start, interval.end + 1):
            scores.extend(trackers_scores_by_ref[dataset.tracking_entry.entry_reference(frame, track)])

        agreement_intervals.append(agreement_interval_by_reference(track, interval, float(numpy.mean(scores))))

    return agreement_intervals


@dataclasses.dataclass
class agreement_interval_by_frame:
    interval: peak_frame_interval = dataclasses.field(default_factory=peak_frame_interval)
    mean_score: float = 0.0


def agreement_intervals_by_frame(intervals: list[peak_frame_interval], trackers_scores_by_frame: typing.Mapping[int, list[float]]):
    agreement_intervals: list[agreement_interval_by_frame] = []

    for interval in intervals:
        scores: list[float] = []

        for frame in range(interval.start, interval.end + 1):
            scores.extend(trackers_scores_by_frame[frame])

        agreement_intervals.append(agreement_interval_by_frame(interval, float(numpy.mean(scores))))

    return agreement_intervals


def agreement_to_text(sequence_folder_path: pathlib.Path, results_path: pathlib.Path, trackers: typing.Iterable[str], annotated_frames: set[int], exclude_first_frames_count: int, samples_limit: int):
    """Finds and visualises entries and intervals where trackers show extreme performance success or failure, based on local association accuracy scores, for ground truth and predicted tracks.

    Parameters
    -
    Exclude first frames : Number of frames to exclude from agreement evaluation to avoid initialization bias.

    Returns
    -
    Per track GT : {TrackID: [(Start, End, Max, Mean)]}
    Overall PR : [(Start, End, Max, Mean)]
    """

    info = dataset.sequence_info()
    info.read(sequence_folder_path)
    gt_data = dataset.tracking_results()
    gt_data.read_mot(sequence_folder_path / dataset.tracking_results.parsing.default_gt_path.value)
    valid_history_size = gt_data.correct_metrics(annotated_frames, info.fps)[0]
    trackers_scores: tuple[list[evaluation.score_by_reference], list[evaluation.score_by_reference]] = ([], [])

    for tracker in trackers:
        results = dataset.tracking_results()
        results.read_mot(results_path / tracker / (info.name + ".txt"))
        scores = evaluation.evaluate_local_assa_thresholds(gt_data, results.correct_entries(annotated_frames), annotated_frames, valid_history_size)
        trackers_scores[0].append(scores[0])
        trackers_scores[1].append(scores[1])

    if exclude_first_frames_count > 0:
        for trackers_side_scores in trackers_scores:
            for scores in trackers_side_scores:
                for ref in [ref for ref in scores.keys() if ref.frameID <= exclude_first_frames_count]:
                    del scores[ref]

    gt_scores = trackers_scores_by_reference(trackers_scores[0])
    gt_samples = sorted(disagreement_entries_by_reference(gt_scores), key=lambda sample: sample.max_difference)
    gt_samples_count = min(len(gt_samples), samples_limit)
    gt_samples_success = sorted(gt_samples[:gt_samples_count], key=lambda sample: sum(sample.scores) / len(sample.scores), reverse=True)
    gt_samples_failure = sorted(gt_samples[:gt_samples_count], key=lambda sample: sum(sample.scores) / len(sample.scores))
    gt_intervals = sorted(disagreement_intervals_by_reference(gt_scores), key=lambda item: item[1].max)
    gt_agreement_intervals = agreement_intervals_by_reference(gt_intervals, gt_scores)
    gt_intervals_success = sorted(gt_agreement_intervals, key=lambda x: x.mean_score, reverse=True)
    gt_intervals_failure = sorted(gt_agreement_intervals, key=lambda x: x.mean_score)

    gt_scores_by_frame = trackers_scores_by_frame_mean(trackers_scores[0])
    gt_samples_by_frame = sorted(disagreement_entries_by_frame(gt_scores_by_frame), key=lambda sample: sample.max_mean_difference, reverse=True)
    gt_samples_by_frame_count = min(len(gt_samples_by_frame), samples_limit)
    gt_samples_by_frame_success = sorted(gt_samples_by_frame[:gt_samples_by_frame_count], key=lambda sample: sum(sample.scores) / len(sample.scores), reverse=True)
    gt_samples_by_frame_failure = sorted(gt_samples_by_frame[:gt_samples_by_frame_count], key=lambda sample: sum(sample.scores) / len(sample.scores))
    gt_intervals_by_frame = sorted(disagreement_intervals_by_frame(gt_scores_by_frame), key=lambda sample: sample.max, reverse=True)
    gt_agreement_by_frame_intervals = agreement_intervals_by_frame(gt_intervals_by_frame, gt_scores_by_frame)
    gt_intervals_by_frame_success = sorted(gt_agreement_by_frame_intervals, key=lambda x: x.mean_score, reverse=True)
    gt_intervals_by_frame_failure = sorted(gt_agreement_by_frame_intervals, key=lambda x: x.mean_score)

    pr_scores = trackers_scores_by_frame_mean(trackers_scores[1])
    pr_samples = sorted(disagreement_entries_by_frame(pr_scores), key=lambda sample: sample.max_mean_difference, reverse=True)
    pr_samples_count = min(len(pr_samples), samples_limit)
    pr_samples_success = sorted(pr_samples[:pr_samples_count], key=lambda sample: sum(sample.scores) / len(sample.scores), reverse=True)
    pr_samples_failure = sorted(pr_samples[:pr_samples_count], key=lambda sample: sum(sample.scores) / len(sample.scores))
    pr_intervals = sorted(disagreement_intervals_by_frame(pr_scores), key=lambda sample: sample.max, reverse=True)
    pr_agreement_intervals = agreement_intervals_by_frame(pr_intervals, pr_scores)
    pr_intervals_success = sorted(pr_agreement_intervals, key=lambda x: x.mean_score, reverse=True)
    pr_intervals_failure = sorted(pr_agreement_intervals, key=lambda x: x.mean_score)

    print(f"\n(Track Frame Trackers'Scores MaxDifference) Ground-truth samples success ({gt_samples_count}):")
    for sample in gt_samples_success:
        print(f"({sample.reference.trackID} {sample.reference.frameID} {[round(score * 100, 2) for score in sample.scores]} {(sample.max_difference * 100):.2f})")

    print(f"\n(Track Frame Trackers'Scores MaxDifference) Ground-truth samples failure ({gt_samples_count}):")
    for sample in gt_samples_failure:
        print(f"({sample.reference.trackID} {sample.reference.frameID} {[round(score * 100, 2) for score in sample.scores]} {(sample.max_difference * 100):.2f})")

    print(f"\n(Track, [(Start-End Max Mean)], MeanScore) Ground-truth intervals success ({len(gt_intervals)}):")
    for interval in gt_intervals_success:
        print(f"({interval.trackID} {interval.interval.start}-{interval.interval.end} {(interval.interval.max * 100):.2f} {(interval.interval.mean * 100):.2f} {(interval.mean_score * 100):.2f})")

    print(f"\n(Track, [(Start-End Max Mean)], MeanScore) Ground-truth intervals failure ({len(gt_intervals)}):")
    for interval in gt_intervals_failure:
        print(f"({interval.trackID} {interval.interval.start}-{interval.interval.end} {(interval.interval.max * 100):.2f} {(interval.interval.mean * 100):.2f} {(interval.mean_score * 100):.2f})")

    print(f"\n(Frame Trackers'Scores MaxMeanDifference) Ground-truth by frame samples success ({gt_samples_by_frame_count}):")
    for sample in gt_samples_by_frame_success:
        print(f"({sample.frameID} {[round(score * 100, 2) for score in sample.scores]} {(sample.max_mean_difference * 100):.2f})")

    print(f"\n(Frame Trackers'Scores MaxMeanDifference) Ground-truth by frame samples failure ({gt_samples_by_frame_count}):")
    for sample in gt_samples_by_frame_failure:
        print(f"({sample.frameID} {[round(score * 100, 2) for score in sample.scores]} {(sample.max_mean_difference * 100):.2f})")

    print(f"\n(Start-End Max Mean, MeanScore) Ground-truth by frame intervals success ({len(gt_intervals_by_frame)}):")
    for peak in gt_intervals_by_frame_success:
        print(f"({peak.interval.start}-{peak.interval.end} {(peak.interval.max * 100):.2f} {(peak.interval.mean * 100):.2f} {(peak.mean_score * 100):.2f})")

    print(f"\n(Start-End Max Mean, MeanScore) Ground-truth by frame intervals failure ({len(gt_intervals_by_frame)}):")
    for peak in gt_intervals_by_frame_failure:
        print(f"({peak.interval.start}-{peak.interval.end} {(peak.interval.max * 100):.2f} {(peak.interval.mean * 100):.2f} {(peak.mean_score * 100):.2f})")

    print(f"\n(Frame Trackers'Scores MaxMeanDifference) Predicted samples success ({pr_samples_count}):")
    for sample in pr_samples_success:
        print(f"({sample.frameID} {[round(score * 100, 2) for score in sample.scores]} {(sample.max_mean_difference * 100):.2f})")

    print(f"\n(Frame Trackers'Scores MaxMeanDifference) Predicted samples failure ({pr_samples_count}):")
    for sample in pr_samples_failure:
        print(f"({sample.frameID} {[round(score * 100, 2) for score in sample.scores]} {(sample.max_mean_difference * 100):.2f})")

    print(f"\n(Start-End Max Mean) Predicted intervals success({len(pr_intervals)}):")
    for peak in pr_intervals_success:
        print(f"({peak.interval.start}-{peak.interval.end} {(peak.interval.max * 100):.2f} {(peak.interval.mean * 100):.2f} {(peak.mean_score * 100):.2f})")

    print(f"\n(Start-End Max Mean) Predicted intervals failure ({len(pr_intervals)}):")
    for peak in pr_intervals_failure:
        print(f"({peak.interval.start}-{peak.interval.end} {(peak.interval.max * 100):.2f} {(peak.interval.mean * 100):.2f} {(peak.mean_score * 100):.2f})")


def disagreement_to_text(sequence_folder_path: pathlib.Path, results_path: pathlib.Path, trackers: typing.Iterable[str], annotated_frames: set[int], exclude_first_frames_count: int, samples_limit: int):
    """Finds and visualises entries and intervals where trackers show extreme performance differences, based on local association accuracy scores, for ground truth and predicted tracks.

    Parameters
    -
    Exclude first frames : Number of frames to exclude from disagreement evaluation to avoid initialization bias.

    Returns
    -
    Per track GT : {TrackID: [(Start, End, Max, Mean)]}
    Overall PR : [(Start, End, Max, Mean)]
    """

    info = dataset.sequence_info()
    info.read(sequence_folder_path)
    gt_data = dataset.tracking_results()
    gt_data.read_mot(sequence_folder_path / dataset.tracking_results.parsing.default_gt_path.value)
    valid_history_size = gt_data.correct_metrics(annotated_frames, info.fps)[0]
    trackers_scores: tuple[list[evaluation.score_by_reference], list[evaluation.score_by_reference]] = ([], [])

    for tracker in trackers:
        results = dataset.tracking_results()
        results.read_mot(results_path / tracker / (info.name + ".txt"))
        scores = evaluation.evaluate_local_assa_thresholds(gt_data, results.correct_entries(annotated_frames), annotated_frames, valid_history_size)
        trackers_scores[0].append(scores[0])
        trackers_scores[1].append(scores[1])

    if exclude_first_frames_count > 0:
        for trackers_side_scores in trackers_scores:
            for scores in trackers_side_scores:
                for ref in [ref for ref in scores.keys() if ref.frameID <= exclude_first_frames_count]:
                    del scores[ref]

    gt_scores = trackers_scores_by_reference(trackers_scores[0])
    gt_samples = sorted(disagreement_entries_by_reference(gt_scores), key=lambda sample: sample.max_difference, reverse=True)
    gt_intervals = sorted(disagreement_intervals_by_reference(gt_scores), key=lambda item: item[1].max, reverse=True)
    gt_scores_by_frame = trackers_scores_by_frame_mean(trackers_scores[0])
    gt_samples_by_frame = sorted(disagreement_entries_by_frame(gt_scores_by_frame), key=lambda sample: sample.max_mean_difference, reverse=True)
    gt_intervals_by_frame = sorted(disagreement_intervals_by_frame(gt_scores_by_frame), key=lambda sample: sample.max, reverse=True)
    pr_scores = trackers_scores_by_frame_mean(trackers_scores[1])
    pr_samples = sorted(disagreement_entries_by_frame(pr_scores), key=lambda sample: sample.max_mean_difference, reverse=True)
    pr_intervals = sorted(disagreement_intervals_by_frame(pr_scores), key=lambda sample: sample.max, reverse=True)

    gt_samples_count = min(len(gt_samples), samples_limit)
    print(f"\n(Track Frame Trackers'Scores MaxDifference) Ground-truth samples ({gt_samples_count}):")
    for sample in gt_samples[:gt_samples_count]:
        print(f"({sample.reference.trackID} {sample.reference.frameID} {[round(score * 100, 2) for score in sample.scores]} {(sample.max_difference * 100):.2f})")

    print(f"\n(Track, [(Start-End Max Mean)]) Ground-truth intervals ({len(gt_intervals)}):")
    for track, interval in gt_intervals:
        print(f"({track} {interval.start}-{interval.end} {(interval.max * 100):.2f} {(interval.mean * 100):.2f})")

    gt_samples_by_frame_count = min(len(gt_samples_by_frame), samples_limit)
    print(f"\n(Frame Trackers'Scores MaxMeanDifference) Ground-truth by frame samples ({gt_samples_by_frame_count}):")
    for sample in gt_samples_by_frame[:gt_samples_by_frame_count]:
        print(f"({sample.frameID} {[round(score * 100, 2) for score in sample.scores]} {(sample.max_mean_difference * 100):.2f})")

    print(f"\n(Start-End Max Mean) Ground-truth by frame intervals ({len(gt_intervals_by_frame)}):")
    for peak in gt_intervals_by_frame:
        print(f"({peak.start}-{peak.end} {(peak.max * 100):.2f} {(peak.mean * 100):.2f})")

    pr_samples_count = min(len(pr_samples), samples_limit)
    print(f"\n(Frame Trackers'Scores MaxMeanDifference) Predicted samples ({pr_samples_count}):")
    for sample in pr_samples[:pr_samples_count]:
        print(f"({sample.frameID} {[round(score * 100, 2) for score in sample.scores]} {(sample.max_mean_difference * 100):.2f})")

    print(f"\n(Start-End Max Mean) Predicted intervals ({len(pr_intervals)}):")
    for peak in pr_intervals:
        print(f"({peak.start}-{peak.end} {(peak.max * 100):.2f} {(peak.mean * 100):.2f})")