from __future__ import annotations
import pathlib

import dataset
import comparison
import draw

if __name__ == "__main__":
    datasets_path = pathlib.Path("datasets")
    dataset_name = "PersonPath22"
    split = "train"
    sequences_path = datasets_path / dataset_name / split
    sequence_id = "00023"
    sequence = "PersonPath22-" + sequence_id
    sequence_path = sequences_path / sequence
    seq_map = f"seqmap_{sequence_id}.txt"
    image_filename_digits_count = 6
    results_path = pathlib.Path(sequence)
    trackers = [tracker.name for tracker in results_path.iterdir() if tracker.is_dir()]
    visual_evaluation_threshold=0.5

    # annotations_MOT_to_COCO(datasets_path, dataset, [split], f"seqmap_{sequence_id}.txt", image_filename_format, True, True, True, True)
    # PersonPath22 annotations, video frames, ground truth symbolic link, and video with gt drawn on it.
    results=dataset.tracking_results()
    results.read_person_path_22(datasets_path / f"PersonPath22_Full/dataset/personpath22/annotation/anno_amodal_2022/uid_vid_{sequence_id}.mp4.json")
    results.write_mot(sequence_path / "gt"/"gt_New.txt",True)
    frames=dataset.sequence_frames()
    frames.read(datasets_path / f"PersonPath22_Full/dataset/personpath22/raw_data/uid_vid_{sequence_id}.mp4")
    print("Images written:",frames.write_imgs(sequence_path/"img1",image_filename_digits_count,".jpg"))
    print("Ground truth symbolic link:",dataset.gt_file_link(results_path, sequence_path).returncode == 0)
    info = dataset.sequence_info()
    info.read(sequence_path)
    frames_seq = dataset.sequence_frames()
    frames_seq.read(sequence_path / info.imgs_folder)
    pr_data = dataset.tracking_results()
    pr_data.read_mot(sequence_path/dataset.tracking_results.parsing.default_gt_path.value)
    print(f"{sequence} Ground Truth", draw.results_to_frames(pr_data,frames_seq,True).write_vid(results_path,info),dataset.vid_to_x265(pathlib.Path("C:/Users/user/Desktop/ffmpeg"), results_path / f"{sequence}_x265.mp4").returncode == 0)

    print(dataset.vids_to_2x2(pathlib.Path("C:/Users/user/Desktop/ffmpeg"), [results_path / tracker / f"{sequence}.mp4" for tracker in trackers], results_path/f"{sequence}_2x2.mp4").returncode == 0)

    for tracker in trackers:
        info = dataset.sequence_info()
        info.read(sequence_path)
        frames_seq = dataset.sequence_frames()
        frames_seq.read(sequence_path / info.imgs_folder)
        gt_data = dataset.tracking_results()
        gt_data.read_mot(sequence_path / dataset.tracking_results.parsing.default_gt_path.value)
        pr_data = dataset.tracking_results()
        pr_data.read_mot(results_path / tracker / (info.name + ".txt"))
        frames_results=draw.results_to_frames(pr_data,frames_seq,False)
        frames_eval=draw.local_assa_evaluation_to_frames(gt_data, pr_data, frames_seq,gt_data.frame_IDs(),info.fps,visual_evaluation_threshold)
        print(tracker, frames_eval.write_imgs(results_path / tracker / "Frames", image_filename_digits_count, info.imgs_ext), frames_results.write_vid(results_path / tracker, info))

    info = dataset.sequence_info()
    info.read(sequence_path)
    comparison.disagreement_to_text(sequence_path, results_path, trackers,gt_data.frame_IDs(), int(info.fps), 40)
    comparison.agreement_to_text(sequence_path, results_path, trackers,gt_data.frame_IDs(), int(info.fps), 40)