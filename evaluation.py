from __future__ import annotations
import typing
import enum
import dataclasses
import collections
import numpy
import scipy.optimize

import dataset


@dataclasses.dataclass
class tracking_matches:
    """Represents matches between two sets of tracking results."""

    @dataclasses.dataclass
    class tracking_frame_matches:
        """Matches between two sets of tracking results for a single frame."""

        frame_match: typing.TypeAlias = tuple[int, int]
        entries: set[frame_match] = dataclasses.field(default_factory=set)

        def __init__(self, results_0: dataset.tracking_results | None = None, results_1: dataset.tracking_results | None = None, threshold: float = 0.5):
            """Computes matches between two sets of tracking results for a single frame based on the Intersection over Union (IoU) metric and a specified threshold."""

            results_0 = results_0 or dataset.tracking_results()
            results_1 = results_1 or dataset.tracking_results()

            iou = numpy.zeros((len(results_0.entries), len(results_1.entries)))

            for i in range(iou.shape[0]):
                b0 = results_0.entries[i].box
                x1g = b0.x
                y1g = b0.y
                x2g = b0.width
                y2g = b0.height

                for j in range(iou.shape[1]):
                    b1 = results_1.entries[j].box
                    x1p = b1.x
                    y1p = b1.y
                    x2p = b1.width
                    y2p = b1.height

                    intersection = max(0, min(x2g + x1g, x2p + x1p) - max(x1g, x1p)) * max(0, min(y2g + y1g, y2p + y1p) - max(y1g, y1p))
                    union = (x2g * y2g) + (x2p * y2p) - intersection

                    if union > 0:
                        iou[i, j] = intersection / union

            row_ind, col_ind = scipy.optimize.linear_sum_assignment(-iou)
            valid = iou[row_ind, col_ind] >= threshold

            self.entries = set((self.frame_match((results_0.entries[r0].reference.trackID, results_1.entries[r1].reference.trackID)) for r0, r1 in zip(row_ind[valid], col_ind[valid])))

        def dictionary(self, direction_0_1: bool):
            key, value = (0, 1) if direction_0_1 else (1, 0)

            return {match[key]: match[value] for match in self.entries}

    entries: dict[int, tracking_frame_matches] = dataclasses.field(default_factory=dict)

    def __init__(self, matches: typing.Iterable[tracking_frame_matches] | None = None):
        self.entries = {i + 1: frame_matches for i, frame_matches in enumerate(matches or ())}

    def match_results(self, results_0: dataset.tracking_results, results_1: dataset.tracking_results, annotated_frames: set[int], threshold: float):
        """Computes matches between two sets of tracking results for multiple frames based on the Intersection over Union (IoU) metric and a specified threshold."""

        r0 = results_0.results_by_frame()
        r1 = results_1.results_by_frame()
        self.entries = {frame: tracking_matches.tracking_frame_matches(r0.get(frame, dataset.tracking_results()), r1.get(frame, dataset.tracking_results()), threshold) for frame in annotated_frames}

    def by_reference(self, index_0: bool):
        index = 0 if index_0 else 1

        return {dataset.tracking_entry.entry_reference(frame_id, match[index]) for frame_id, frame_matches in self.entries.items() for match in frame_matches.entries}

    def dictionary(self, direction_0_1: bool):
        key, value = (0, 1) if direction_0_1 else (1, 0)

        return {dataset.tracking_entry.entry_reference(frame_id, match[key]): dataset.tracking_entry.entry_reference(frame_id, match[value]) for frame_id, frame_matches in self.entries.items() for match in frame_matches.entries}

    class trackID_missing_reason(enum.Enum):
        """Represents the state of a track ID in the matching process."""

        Unmatched = enum.auto()
        ObjectNotInFrame = enum.auto()

    trackID_state: typing.TypeAlias = int | trackID_missing_reason

    def local_track_history_by_frame(self, tracks_by_frame: typing.Mapping[int, set[int]], history_size: int, direction_0_1: bool):
        """Returns a dictionary mapping each frame to a dictionary of track IDs and their corresponding local match history."""

        all_ids = set[int]().union(*tracks_by_frame.values())
        local = collections.defaultdict[int, collections.deque[tracking_matches.trackID_state]](lambda: collections.deque(maxlen=history_size))
        local_by_frame: dict[int, dict[int, list[tracking_matches.trackID_state]]] = {}

        for frame_id, frame_matches in sorted(self.entries.items()):
            frame_matches_dict = frame_matches.dictionary(direction_0_1)
            frame_track_ids = tracks_by_frame.get(frame_id, set())

            for id in all_ids:
                local[id].append(frame_matches_dict.get(id, tracking_matches.trackID_missing_reason.Unmatched) if id in frame_track_ids else tracking_matches.trackID_missing_reason.ObjectNotInFrame)

            local_by_frame[frame_id] = {id: list(history) for id, history in local.items()}

        return local_by_frame

    def best_matches(self):
        """Finds the best matches for each object in both directions (0 -> 1 and 1 -> 0) based on the most common match in the history."""

        sums_0_1 = collections.defaultdict[int, collections.Counter[int]](collections.Counter)
        sums_1_0 = collections.defaultdict[int, collections.Counter[int]](collections.Counter)

        for frame_matches in self.entries.values():
            for match in frame_matches.entries:
                sums_0_1[match[0]][match[1]] += 1
                sums_1_0[match[1]][match[0]] += 1

        return (dict[int, int]({id: counts.most_common(1)[0][0] for id, counts in sums_0_1.items()}), dict[int, int]({id: counts.most_common(1)[0][0] for id, counts in sums_1_0.items()}))

    def best_matches_local_by_frame(self, history_size: int):
        """Finds the best matches for each object in both directions (0 -> 1 and 1 -> 0) based on the most common match in the local history for each frame."""

        local_history_matches = collections.deque[tracking_matches.tracking_frame_matches](maxlen=history_size)
        frame_best: dict[int, tuple[dict[int, int], dict[int, int]]] = {}

        for frame_id, frame_matches in sorted(self.entries.items()):
            local_history_matches.append(frame_matches)
            frame_best[frame_id] = tracking_matches(local_history_matches).best_matches()

        return frame_best


def match_assa_score(current_history: typing.Iterable[tracking_matches.trackID_state], opposite_history: typing.Iterable[tracking_matches.trackID_state], dominant_match_id: int, current_id: int):
    """Calculates the association accuracy score for a specific object in a specific frame based on its match history and the match history of the opposite set of tracks."""

    true = sum((id == dominant_match_id) for id in current_history if id is not tracking_matches.trackID_missing_reason.ObjectNotInFrame)
    false_0 = sum((id != dominant_match_id) for id in current_history if id is not tracking_matches.trackID_missing_reason.ObjectNotInFrame)
    false_1 = sum((id != current_id) for id in opposite_history if id is not tracking_matches.trackID_missing_reason.ObjectNotInFrame)
    denom = true + false_0 + false_1

    return (true / denom) if denom > 0 else 1.0


score_by_reference: typing.TypeAlias = dict[dataset.tracking_entry.entry_reference, float]


def evaluate_local_assa_threshold(matches: tracking_matches, tracks_by_frame: tuple[typing.Mapping[int, set[int]], typing.Mapping[int, set[int]]], annotated_frames: set[int], history_size: int):
    """Evaluate local association accuracy for each object in each frame, based on the provided matches and tracks.

    Parameters
    -
        Matches : Matches between ground truth and predicted tracks.
        Tracks by frame : A tuple of two dictionaries, mapping each frame to a set of tracks for ground truth and predicted tracks, respectively.
        Valid frames : Frames IDs to evaluate.
        History size : The number of previous frames to consider for local evaluation.
    Returns
    -
        ({GT}, {PR}) : A tuple of dictionaries containing the AssA scores for ground truth and predicted tracks, respectively.
    """

    matches_by_frame = (matches.local_track_history_by_frame(tracks_by_frame[0], history_size, True), matches.local_track_history_by_frame(tracks_by_frame[1], history_size, False))
    best_matches_by_frame = matches.best_matches_local_by_frame(history_size)
    scores: tuple[score_by_reference, score_by_reference] = ({}, {})

    for frame_id in sorted(annotated_frames):
        frame_matches = (matches_by_frame[0][frame_id], matches_by_frame[1][frame_id])
        best_frame_matches = best_matches_by_frame[frame_id]

        for src, dst in ((0, 1), (1, 0)):
            for id in tracks_by_frame[src].get(frame_id, set()):
                best = best_frame_matches[src].get(id)
                scores[src][dataset.tracking_entry.entry_reference(frame_id, id)] = match_assa_score(frame_matches[src].get(id, []), frame_matches[dst].get(best, []), best, id) if best != None else 0.0

    return scores


def evaluate_local_assa(results0: dataset.tracking_results, results1: dataset.tracking_results, annotated_frames: set[int], history_size: int):
    """Evaluates local association accuracy across multiple IoU thresholds and computes the mean score for each object.

    Returns
    -
        ({GT}, {PR}) : A tuple of dictionaries containing the mean AssA scores for ground truth and predicted tracks, respectively.
    """

    tracks = results0.tracks_by_frame(), results1.tracks_by_frame()
    thresholds = numpy.arange(0.05, 1.0, 0.05)
    num_thresholds = len(thresholds)

    scores: tuple[score_by_reference, score_by_reference] = (collections.defaultdict(float), collections.defaultdict(float))
    for threshold in thresholds:
        matches = tracking_matches()
        matches.match_results(results0, results1, annotated_frames, threshold)

        for side, side_scores in enumerate(evaluate_local_assa_threshold(matches, tracks, annotated_frames, history_size)):
            for ref, score in side_scores.items():
                scores[side][ref] += score

    for side_scores in scores:
        for ref in side_scores.keys():
            side_scores[ref] /= num_thresholds

    return scores