from __future__ import annotations
import collections
import typing
import numpy
import cv2

import dataset
import evaluation


def draw_bounding_box(frame: cv2.typing.MatLike, box: dataset.tracking_entry.bounding_box, color: cv2.typing.Scalar, thickness: int):
    x, y, width, height = int(box.x), int(box.y), int(box.width), int(box.height)
    cv2.rectangle(frame, (x, y), (x + width, y + height), color, thickness, cv2.LINE_AA)


def draw_corners_lines(frame: cv2.typing.MatLike, box: dataset.tracking_entry.bounding_box, color: cv2.typing.Scalar, thickness: int):
    x, y, width, height = int(box.x), int(box.y), int(box.width), int(box.height)

    for p1, p2 in [[(x, y), (int(x + width * 0.25), y)], [(x, y), (x, int(y + height * 0.25))], [(x + width, y), (int(x + width * 0.75), y)], [(x + width, y), (x + width, int(y + height * 0.25))], [(x + width, y + height), (x + width, int(y + height * 0.75))], [(x + width, y + height), (int(x + width * 0.75), y + height)], [(x, y + height), (int(x + width * 0.25), y + height)], [(x, y + height), (x, int(y + height * 0.75))]]:
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)


def draw_corners_dots(frame: cv2.typing.MatLike, box: dataset.tracking_entry.bounding_box, color: cv2.typing.Scalar, radius: int):
    x, y, width, height = int(box.x), int(box.y), int(box.width), int(box.height)

    for circle in [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]:
        cv2.circle(frame, circle, radius, color, -1, cv2.LINE_AA)


def draw_X(frame: cv2.typing.MatLike, box: dataset.tracking_entry.bounding_box, color: cv2.typing.Scalar, thickness: int):
    x, y, width, height = int(box.x), int(box.y), int(box.width), int(box.height)
    for p1, p2 in [[(x, y), (x + width, y + height)], [(x + width, y), (x, y + height)]]:
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)


def draw_cross(frame: cv2.typing.MatLike, box: dataset.tracking_entry.bounding_box, color: cv2.typing.Scalar, thickness: int):
    x, y, width, height = int(box.x), int(box.y), int(box.width), int(box.height)
    for p1, p2 in [[(x + int(width / 2), y), (x + int(width / 2), y + height)], [(x, y + int(height / 2)), (x + width, y + int(height / 2))]]:
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)


def draw_text_above(frame: cv2.typing.MatLike, box: dataset.tracking_entry.bounding_box, text: str, text_scale: float, color: cv2.typing.Scalar, thickness: int):
    x, y, width = int(box.x), int(box.y), int(box.width)
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, text_scale, thickness)
    cv2.putText(frame, text, (int(x + (width - text_width) / 2.0), int(y - baseline)), cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, thickness, cv2.LINE_AA)


def draw_textlines_center(frame: cv2.typing.MatLike, box: dataset.tracking_entry.bounding_box, text_lines: typing.Iterable[str], scale: float, color: cv2.typing.Scalar, thickness: int):
    x, y, width, height = int(box.x), int(box.y), int(box.width), int(box.height)
    sizes = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness) for line in text_lines]
    positions_x = [(x + (width - size[0][0]) // 2) for size in sizes]
    heights = [size[0][1] for size in sizes]
    baselines = [size[1] for size in sizes]
    current_y = y + (height - sum(heights) - sum(baselines)) // 2

    for i, line in enumerate(text_lines):
        current_y += heights[i]
        cv2.putText(frame, line, (positions_x[i], current_y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
        current_y += baselines[i]


def draw_text_center_X(frame: cv2.typing.MatLike, box: dataset.tracking_entry.bounding_box, text: str, text_scale: float, color: cv2.typing.Scalar, thickness: int):
    x, y, width, height = int(box.x), int(box.y), int(box.width), int(box.height)
    (text_width, text_height), text_baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, text_scale, thickness)
    right = x + width
    bottom = y + height
    center_x = int(x + width / 2.0)
    center_y = int(y + height / 2.0)
    gap = (text_height + text_baseline) / 2.0
    text_top = int(center_y - gap)
    text_bottom = int(center_y + gap)

    for (cx, cy), start, end in [((x, y), y, text_top), ((right, y), y, text_top), ((right, bottom), bottom, text_bottom), ((x, bottom), bottom, text_bottom)]:
        cv2.line(frame, (cx, cy), (int(dataset.linear_interpolation(cx, center_x, start, center_y, end)), end), color, thickness, cv2.LINE_AA)
    cv2.putText(frame, text, (int(center_x - text_width / 2.0), int(center_y + text_height / 2.0)), cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, thickness, cv2.LINE_AA)


def draw_text_center_cross(frame: cv2.typing.MatLike, box: dataset.tracking_entry.bounding_box, text: str, text_scale: float, color: cv2.typing.Scalar, thickness: int):
    x, y, width, height = int(box.x), int(box.y), int(box.width), int(box.height)
    (text_width, text_height), text_baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, text_scale, thickness)
    center_x = int(x + width / 2.0)
    center_y = int(y + height / 2.0)

    for p1, p2 in [[(center_x, y), (center_x, int(center_y - (text_height + text_baseline) / 2.0))], [(center_x, y + height), (center_x, int(center_y + (text_height + text_baseline) / 2.0))], [(x, center_y), (int(center_x - (text_width + text_baseline) / 2.0), center_y)], [(x + width, center_y), (int(center_x + (text_width + text_baseline) / 2.0), center_y)]]:
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)
    cv2.putText(frame, text, (int(center_x - text_width / 2.0), int(center_y + text_height / 2.0)), cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, thickness, cv2.LINE_AA)


score_outline_colour: cv2.typing.Scalar = (0.0, 0.0, 0.0)
score_thickness = int(2)
score_outline_thickness = score_thickness * 2
score_text_scale = 1.0


def score_to_bgr(score: float) -> cv2.typing.Scalar:
    """Gradient [0.0 - 1.0] Red-Orange-Yellow-Green"""

    score = max(0.0, min(1.0, score))
    return (0.0, round(510.0 * score), 255.0) if score < 0.5 else (0.0, 255.0, round(510.0 * (1.0 - score)))


def visualise_tracking_results(results: dataset.tracking_results, reader: dataset.sequence_reader, writer: dataset.sequence_writer, gt_sparsity_fill: bool = False):
    """Parameters
    -
    gt_sparsity_fill : Assumes gaps are non annotated frames, not disappearances."""

    entries_to_draw = dataset.tracking_results(list(results.entries))

    if gt_sparsity_fill:
        entries = entries_to_draw.entry_by_reference()
        previous_references, next_references = entries_to_draw.full_frame_mapping()

        for ref, prev_ref in previous_references.items():
            next_ref = next_references.get(ref)
            if (next_ref is not None) and (ref not in entries):
                entries_to_draw.entries.append(dataset.tracking_entry(ref, entries[prev_ref].box.linear_interpolation(entries[next_ref].box, prev_ref.frameID, next_ref.frameID, ref.frameID)))

    entries=entries_to_draw.results_by_frame()
    for frame_id in range(1,reader.seq_info.frames_cnt + 1):
        frame=reader.read()
        if frame is None:
            raise RuntimeError(f"Read failed at frame: {frame_id}")

        for entry in entries.get(frame_id,dataset.tracking_results()).entries:
            text = [str(entry.reference.trackID)]
            draw_bounding_box(frame, entry.box, score_outline_colour, score_outline_thickness)
            draw_bounding_box(frame, entry.box, score_to_bgr(1.0), score_thickness)
            draw_textlines_center(frame, entry.box, text, score_text_scale, score_outline_colour, score_outline_thickness)
            draw_textlines_center(frame, entry.box, text, score_text_scale, score_to_bgr(1.0), score_thickness)

        if writer.write(frame, False) is False:
            raise RuntimeError(f"Write failed at frame: {frame_id}")


def evaluate_local_assa_and_visualise(gt_data:dataset.tracking_results,pr_data:dataset.tracking_results, reader: dataset.sequence_reader,
writer: dataset.sequence_writer,annotated_frames: set[int], history_size:int,threshold: float):
    """Visualise local association accuracy for each object in each frame."""

    pr_data_eval = pr_data.correct_entries(annotated_frames)
    matches = evaluation.tracking_matches()
    matches.match_results(gt_data, pr_data_eval, annotated_frames, threshold)
    scores_GT, scores_PR = evaluation.evaluate_local_assa(gt_data, pr_data_eval, annotated_frames, gt_data.correct_metrics(annotated_frames, history_size)[0])

    pr_entries = pr_data.entry_by_reference()
    gt_entries = gt_data.entry_by_reference()
    matched_gt_to_pr = matches.dictionary(True)
    matched_pr = matches.by_reference(False)
    previous_gt_references, next_gt_references = gt_data.full_frame_mapping()
    previous_pr_references, next_pr_references = pr_data_eval.full_frame_mapping()

    drawing_info: typing.TypeAlias = tuple[dataset.tracking_entry.bounding_box,typing.Iterable[str],cv2.typing.Scalar]
    drawings_tp = collections.defaultdict[int,list[drawing_info]](list)
    drawings_fn = collections.defaultdict[int,list[drawing_info]](list)
    drawings_fp = collections.defaultdict[int,list[drawing_info]](list)

    for gt_ref in previous_gt_references:
        prev_gt_ref = previous_gt_references.get(gt_ref)
        next_gt_ref = next_gt_references.get(gt_ref)

        if (prev_gt_ref is not None) and (next_gt_ref is not None):
            true_positive = False
            prev_gt_to_pr = matched_gt_to_pr.get(prev_gt_ref)
            next_gt_to_pr = matched_gt_to_pr.get(next_gt_ref)

            if (prev_gt_to_pr is not None) and (next_gt_to_pr is not None):
                prev_pr_entry = pr_entries[prev_gt_to_pr]
                next_pr_entry = pr_entries[next_gt_to_pr]

                if prev_pr_entry.reference.trackID == next_pr_entry.reference.trackID:
                    pr_ref = dataset.tracking_entry.entry_reference(gt_ref.frameID, prev_pr_entry.reference.trackID)
                    pr_entry = pr_entries.get(pr_ref)

                    if pr_entry is not None:
                        prev_pr_ref = previous_pr_references.get(pr_ref)
                        next_pr_ref = next_pr_references.get(pr_ref)

                        if (prev_pr_ref is not None) and (next_pr_ref is not None) and (prev_pr_ref.trackID == next_pr_ref.trackID):
                            box = pr_entry.box
                            color = score_to_bgr(dataset.linear_interpolation(float(numpy.mean([scores_GT[prev_gt_ref], scores_PR[prev_pr_ref]])), float(numpy.mean([scores_GT[next_gt_ref], scores_PR[next_pr_ref]])), prev_gt_ref.frameID, next_gt_ref.frameID, gt_ref.frameID))
                            text = (str(gt_ref.trackID), str(pr_ref.trackID))

                            drawings_tp[gt_ref.frameID].append((box, text, color))

                            draw_bounding_box(frame_index, box, score_outline_colour, score_outline_thickness)
                            draw_bounding_box(frame_index, box, color, score_thickness)
                            draw_textlines_center(frame_index, box, text, score_text_scale, score_outline_colour, score_outline_thickness)
                            draw_textlines_center(frame_index, box, text, score_text_scale, color, score_thickness)

                            true_positive = True

            if not true_positive:
                prev_entry = gt_entries[prev_gt_ref]
                next_entry = gt_entries[next_gt_ref]

                box = prev_entry.box.linear_interpolation(next_entry.box, prev_gt_ref.frameID, next_gt_ref.frameID, gt_ref.frameID)

                color = score_to_bgr(dataset.linear_interpolation(
                                    scores_GT[prev_gt_ref],
                                    scores_GT[next_gt_ref],
                                    prev_gt_ref.frameID,
                                    next_gt_ref.frameID,
                                    gt_ref.frameID))

                drawings_fn[gt_ref.frameID].append((box, str(gt_ref.trackID), color))

                text = str(gt_ref.trackID)
                draw_text_center_cross(frame_index, box, text, score_text_scale, score_outline_colour, score_outline_thickness)
                draw_text_center_cross(frame_index, box, text, score_text_scale, score_to_bgr(dataset.linear_interpolation(scores_GT[prev_gt_ref], scores_GT[next_gt_ref], prev_gt_ref.frameID, next_gt_ref.frameID, gt_ref.frameID)), score_thickness)

    for pr_ref, pr_entry in pr_entries.items():
        prev_ref = previous_pr_references.get(pr_ref)
        next_ref = next_pr_references.get(pr_ref)
        is_false_positive = False
        score = 0.0

        if (prev_ref is not None) and (next_ref is not None):
            if (prev_ref not in matched_pr) and (next_ref not in matched_pr):
                is_false_positive = True
                score = dataset.linear_interpolation(scores_PR[prev_ref], scores_PR[next_ref], prev_ref.frameID, next_ref.frameID, pr_ref.frameID)
        elif (next_ref is not None) and (next_ref not in matched_pr):
            is_false_positive = True
            score = scores_PR[next_ref]
        elif (prev_ref is not None) and (prev_ref not in matched_pr):
            is_false_positive = True
            score = scores_PR[prev_ref]
        elif (prev_ref is None) and (next_ref is None):
            is_false_positive = True
            score = 0.0

        if is_false_positive:
            drawings_fp[pr_ref.frameID].append((pr_entry.box, str(pr_ref.trackID), score_to_bgr(score)))

            frame_index = frames.frames[pr_entry.reference.frameID - 1]
            box = pr_entry.box
            text = str(pr_ref.trackID)
            draw_text_center_X(frame_index, box, text, score_text_scale, score_outline_colour, score_outline_thickness)
            draw_text_center_X(frame_index, box, text, score_text_scale, score_to_bgr(score), score_thickness)

    for frame_id in range(1, int(reader.seq_info.frames_cnt) + 1):
        frame = reader.read()

        if frame is None:
            raise RuntimeError(f"Read failed frame: {frame_id}")

        for box, text, color in drawings_tp.get(frame_id, ()):
            draw_bounding_box(frame, box, score_outline_colour, score_outline_thickness)
            draw_bounding_box(frame,box,color, score_thickness)
            draw_textlines_center(frame,box,text,score_text_scale, score_outline_colour,score_outline_thickness)
            draw_textlines_center(frame, box,text,score_text_scale, color, score_thickness)

        for box, text, color in drawings_fn.get(frame_id, ()):
            draw_text_center_cross( frame,box, text,score_text_scale, score_outline_colour,score_outline_thickness )
            draw_text_center_cross(frame,box, text, score_text_scale, color,  score_thickness)

        for box, text, color in drawings_fp.get(frame_id, ()):
            draw_text_center_X( frame, box, text, score_text_scale,score_outline_colour, score_outline_thickness )
            draw_text_center_X(frame, box, text, score_text_scale,color,score_thickness)

        if writer.write(frame, False) is False:
            raise RuntimeError(f"Failed writing frame: {frame_id}")