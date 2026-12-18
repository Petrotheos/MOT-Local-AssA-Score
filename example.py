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
    image_filename_digits_count = 6

    sequence_id = "00023"
    sequence = dataset_name + "-" + sequence_id
    sequence_path = sequences_path / sequence
    sequence_map = f"seqmap_{sequence_id}.txt"

    results_path = pathlib.Path("experiment") / dataset_name
    trackers = [tracker.name for tracker in results_path.iterdir() if tracker.is_dir()]
    visual_evaluation_threshold = 0.5


    dataset.annotations_MOT_to_COCO(datasets_path, dataset, [split], sequence_map, image_filename_digits_count, True, True, True, True)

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
            writer = dataset.sequence_writer(results_path / tracker, info,image_filename_digits_count)
            draw.visualise_tracking_results(pr_data, reader,writer,False)
            writer.close()
            reader.close()

            gt_data = dataset.tracking_results()
            gt_data.read_mot(sequences_path /seq / dataset.tracking_results.parsing.default_gt_path.value)

            reader = dataset.sequence_reader(sequences_path /seq/ info.imgs_folder)
            writer = dataset.sequence_writer(results_path / tracker/"Local_AssA_Visualisation", info,image_filename_digits_count)
            draw.evaluate_local_assa_and_visualise(gt_data, pr_data, reader,writer,range(1, info.frames_cnt+1),info.fps,visual_evaluation_threshold)
            writer.close()
            reader.close()
        print("Completed", flush=True)

    print(dataset.vids_to_2x2(pathlib.Path("ffmpeg-master-latest"), [results_path / tracker / f"{sequence}.mp4" for tracker in trackers], results_path/f"{sequence}_2x2.mp4").returncode == 0)

    info = dataset.sequence_info()
    info.read(sequence_path)
    comparison.disagreement_to_text(sequence_path, results_path, trackers,range(1, info.frames_cnt+1), int(info.fps), 40)
    comparison.agreement_to_text(sequence_path, results_path, trackers,range(1, info.frames_cnt+1), int(info.fps), 40)