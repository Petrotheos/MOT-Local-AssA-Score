from __future__ import annotations
import pathlib
import cv2

import dataset
import comparison
import draw

if __name__ == "__main__":
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)

    datasets_path = pathlib.Path("datasets")
    dataset_name = "PersonPath22"
    split = "train"
    sequences_path = datasets_path / dataset_name / split
    sequence_id = "00023"
    sequence = "PersonPath22-" + sequence_id
    sequence_path = sequences_path / sequence
    seq_map = f"seqmap_{sequence_id}.txt"
    image_filename_digits_count = 6
    results_path = pathlib.Path("experiment")/dataset_name
    trackers = [tracker.name for tracker in results_path.iterdir() if tracker.is_dir()]
    visual_evaluation_threshold=0.5

    """# annotations_MOT_to_COCO(datasets_path, dataset, [split], f"seqmap_{sequence_id}.txt", image_filename_format, True, True, True, True)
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
    print(f"{sequence} Ground Truth", draw.visualise_tracking_results(pr_data,frames_seq,True).write_vid(results_path,info),dataset.vid_to_x265(pathlib.Path("C:/Users/user/Desktop/ffmpeg"), results_path / f"{sequence}_x265.mp4").returncode == 0)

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
        frames_results=draw.visualise_tracking_results(pr_data,frames_seq,False)
        frames_eval=draw.evaluate_local_assa_and_visualise(gt_data, pr_data, frames_seq,gt_data.frame_IDs(),info.fps,visual_evaluation_threshold)
        print(tracker, frames_eval.write_imgs(results_path / tracker / "Frames", image_filename_digits_count, info.imgs_ext), frames_results.write_vid(results_path / tracker, info))

    info = dataset.sequence_info()
    info.read(sequence_path)
    comparison.disagreement_to_text(sequence_path, results_path, trackers,gt_data.frame_IDs(), int(info.fps), 40)
    comparison.agreement_to_text(sequence_path, results_path, trackers,gt_data.frame_IDs(), int(info.fps), 40)"""

    seqmap=dataset.sequence_map()
    seqmap.read(sequences_path)
    seqinfo:list[dataset.sequence_info]=[]
    for seq in seqmap.seqs:
        info = dataset.sequence_info()
        info.read(sequences_path/seq)
        seqinfo.append(info)
    for tracker in trackers:
        print(tracker,end=" ... ", flush=True)
        for index,seq in enumerate(seqmap.seqs):
            info = seqinfo[index]
            pr_data = dataset.tracking_results()
            pr_data.read_mot(results_path / tracker / (info.name + ".txt"))
            reader = dataset.sequence_reader(sequences_path /seq/ info.imgs_folder)
            writer = dataset.sequence_writer(results_path / tracker/"Visualisation", info,image_filename_digits_count)
            draw.visualise_tracking_results(pr_data,reader,writer,False)
            writer.close()
            reader.close()
        print("Completed", flush=True)

        frames_seq = dataset.sequence_frames()
        frames_seq.read(sequence_path / info.imgs_folder)
        gt_data = dataset.tracking_results()
        gt_data.read_mot(sequence_path / dataset.tracking_results.parsing.default_gt_path.value)
        frames_eval=draw.evaluate_local_assa_and_visualise(gt_data, pr_data, frames_seq,gt_data.frame_IDs(),info.fps,visual_evaluation_threshold)
        print(tracker, frames_eval.write_imgs(results_path / tracker / "Frames", image_filename_digits_count, info.imgs_ext), frames_results.write_vid(results_path / tracker, info))