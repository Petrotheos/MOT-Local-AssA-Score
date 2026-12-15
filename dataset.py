from __future__ import annotations
import enum
import dataclasses
import typing
import collections
import os
import subprocess
import re
import pathlib
import configparser
import json
import numpy
import cv2


@dataclasses.dataclass
class sequence_map:
    """List of sequences names inside a dataset split."""

    seqs:list[str] = dataclasses.field(default_factory=list)

    class parsing(enum.Enum):
        default = "seqmap.txt"
        header = "name"

    def read(self, folder_path: pathlib.Path, file_name=parsing.default.value):
        with (folder_path / file_name).open() as file:
            self.seqs = [line.strip() for line in file.readlines()]

            if len(self.seqs) > 0:
                if self.seqs[0] == self.parsing.header.value:
                    self.seqs.pop(0)

            return True

        return False

    def write(self, folder_path: pathlib.Path, file_name=parsing.default.value):
        os.makedirs(folder_path, exist_ok=True)

        with (folder_path / file_name).open("w") as file:
            file.write(f"{self.parsing.header.value}\n")
            file.writelines([seq + "\n" for seq in self.seqs])

            return True

        return False


@dataclasses.dataclass
class sequence_info:
    """Information about a single sequence in the dataset."""

    name:str = ""
    imgs_folder:str = ""
    imgs_ext:str = ""
    frames_cnt:int = 0
    fps:float = 0.0
    width:int = 0
    height:int = 0

    class parsing(enum.Enum):
        default = "seqinfo.ini"
        section = "Sequence"
        seq_name = "name"
        imgs_folder = "imDir"
        imgs_ext = "imExt"
        frames_cnt = "seqLength"
        fps = "frameRate"
        width = "imWidth"
        height = "imHeight"

    def write(self, folder_path: pathlib.Path, file_name=parsing.default.value):
        os.makedirs(folder_path, exist_ok=True)

        with (folder_path / file_name).open("w") as file:
            info = configparser.ConfigParser()
            info.optionxform = lambda optionstr: optionstr
            info.add_section(self.parsing.section.value)
            info.set(self.parsing.section.value, self.parsing.seq_name.value, self.name)
            info.set(self.parsing.section.value, self.parsing.imgs_folder.value, self.imgs_folder)
            info.set(self.parsing.section.value, self.parsing.imgs_ext.value, self.imgs_ext)
            info.set(self.parsing.section.value, self.parsing.frames_cnt.value, str(self.frames_cnt))
            info.set(self.parsing.section.value, self.parsing.fps.value, str(self.fps))
            info.set(self.parsing.section.value, self.parsing.width.value, str(self.width))
            info.set(self.parsing.section.value, self.parsing.height.value, str(self.height))
            info.write(file)

            return True

        return False

    def read(self, folder_path: pathlib.Path, file_name=parsing.default.value):
        info = configparser.ConfigParser()

        if len(info.read(folder_path / file_name)) > 0:
            section = info[self.parsing.section.value]

            self.name = section[self.parsing.seq_name.value]
            self.imgs_folder = section[self.parsing.imgs_folder.value]
            self.imgs_ext = section[self.parsing.imgs_ext.value]
            self.frames_cnt = int(float(section[self.parsing.frames_cnt.value]))
            self.fps = float(section[self.parsing.fps.value])
            self.width = int(float(section[self.parsing.width.value]))
            self.height = int(float(section[self.parsing.height.value]))

            return True

        return False


def video_capture_format(sample_filepath: pathlib.Path):
    """Returns a format string for video capture based on the sample file path."""

    name = sample_filepath.stem
    match = re.search(r"(\d+)(?!.*\d)", name)

    if match:
        digits = match.group(1)
        start, end = match.span(1)

        return pathlib.Path(sample_filepath.parent) / (name[:start] + f"%0{len(digits)}d" + name[end:] + sample_filepath.suffix)

    return pathlib.Path()


@dataclasses.dataclass
class sequence_reader:
    capture:cv2.VideoCapture | None=None
    seq_info:sequence_info=dataclasses.field(default_factory=sequence_info)

    def __init__(self, file_or_folder_path: pathlib.Path):
        formatted = video_capture_format(next(file_or_folder_path.iterdir())) if file_or_folder_path.is_dir() else file_or_folder_path
        self.capture = cv2.VideoCapture(formatted)
        
        if self.capture.isOpened():
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.seq_info = sequence_info()
            self.seq_info.name = file_or_folder_path.name
            self.seq_info.imgs_folder = file_or_folder_path.parent.name
            self.seq_info.imgs_ext = formatted.suffix
            self.seq_info.frames_cnt = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
            self.seq_info.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
            self.seq_info.width = int(float(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
            self.seq_info.height = int(float(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        else:
            raise RuntimeError(f"Video capture failed: {file_or_folder_path}")

    def read(self, frame_id=0):
        if frame_id > 0:
            frame_id -= 1

            if frame_id != int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)):
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)

        ret, frame = self.capture.read()
        return frame if ret else None

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __del__(self):
        self.close()


@dataclasses.dataclass
class sequence_writer:
    path_images:pathlib.Path=dataclasses.field(default_factory=pathlib.Path)
    digits:int=dataclasses.field(default_factory=int)
    extension:str=dataclasses.field(default_factory=str)
    frame_id:int = dataclasses.field(default_factory=int)
    writer:cv2.VideoWriter| None =None

    def __init__(self, folder_path: pathlib.Path, seq_info: sequence_info,digits_count=6, extension=".jpg"):
        self.path_images = folder_path /f"{seq_info.name}_images"
        os.makedirs(self.path_images, exist_ok=True)

        self.digits=digits_count
        self.extension=extension
        self.frame_id = 0

        os.makedirs(folder_path, exist_ok=True)
        self.writer = cv2.VideoWriter(folder_path/ f"{seq_info.name}.mp4", cv2.VideoWriter.fourcc(*"mp4v"), seq_info.fps, (seq_info.width, seq_info.height))

        if not self.writer.isOpened():
            raise RuntimeError(f"Cannot create video: {folder_path}")

    def write(self, frame:cv2.typing.MatLike, image=False):
        self.writer.write(frame)
        self.frame_id += 1
        return cv2.imwrite(self.path_images/ f"{self.frame_id:0{self.digits}d}{self.extension}", frame) if image else True

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def __del__(self):
        self.close()


@dataclasses.dataclass
class sequence_frames:
    """Represents a sequence of frames."""

    frames:list[cv2.typing.MatLike]= dataclasses.field(default_factory=list)

    def read(self, path: pathlib.Path):
        """
        Parameters
        ----------
        Path : Video file or folder with images

        Returns
        -------
        Loaded video information : SequenceInformation
        """

        file = video_capture_format(next(path.iterdir())) if path.is_dir() else path
        extension = file.suffix
        capture = cv2.VideoCapture(file)
        seq_info = sequence_info()

        if capture.isOpened():
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret = True

            while ret == True:
                ret, frame = capture.read()

                if ret == True:
                    self.frames.append(frame)
                    seq_info.frames_cnt += 1

            seq_info.name = path.name
            seq_info.imgs_folder = path.parent.name
            seq_info.imgs_ext = extension
            seq_info.fps = float(capture.get(cv2.CAP_PROP_FPS))
            seq_info.width = int(float(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
            seq_info.height = int(float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))

            capture.release()

        return seq_info

    def write_vid(self, folder_path: pathlib.Path, info: sequence_info):
        count = 0

        if len(self.frames) == info.frames_cnt:
            os.makedirs(folder_path, exist_ok=True)
            video = cv2.VideoWriter(folder_path / f"{info.name}.mp4", cv2.VideoWriter.fourcc(*"mp4v"), info.fps, (info.width, info.height))

            if video.isOpened():
                for frame in self.frames:
                    video.write(frame)
                    count += 1

                video.release()

        return count

    def write_imgs(self, folder_path: pathlib.Path, digits_count: int, extension: str):
        os.makedirs(folder_path, exist_ok=True)
        i = 0
        ret = True

        while (i < len(self.frames)) and (ret == True):
            ret = cv2.imwrite(folder_path / f"{(i+1):{digits_count:02d}d}{extension}", self.frames[i])

            if ret == True:
                i += 1

        return i


def vids_to_2x2(ffmpeg_path: pathlib.Path, file_paths: list[pathlib.Path], output_path: pathlib.Path):
    return subprocess.run(((ffmpeg_path / "bin/ffmpeg.exe").as_posix(), "-i", file_paths[0].as_posix(), "-i", file_paths[1].as_posix(), "-i", file_paths[2].as_posix(), "-i", file_paths[3].as_posix(), "-filter_complex", "[0:v][1:v]hstack=inputs=2[top]; [2:v][3:v]hstack=inputs=2[bottom]; [top][bottom]vstack=inputs=2", "-c:v", "libx264", "-crf", "18", "-preset" "slow", output_path.as_posix()), capture_output=True, text=True)


def vid_to_x265(ffmpeg_path: pathlib.Path, file_path: pathlib.Path):
    return subprocess.run(((ffmpeg_path / "bin/ffmpeg.exe").as_posix(), "-i", file_path.as_posix(), "-vf", "pad=width='ceil(iw/2)*2':height='ceil(ih/2)*2':x='(ow-iw)/2':y='(oh-ih)/2':color=black", "-c:v", "libx265", "-crf", "28", "-c:a", "copy", file_path.with_name(f"{file_path.stem}_x265.mp4").as_posix()), capture_output=True, text=True)


def linear_interpolation(x1: float, x2: float, t1: int, t2: int, t: int):
    return (x1 + (((t - t1) / (t2 - t1)) * (x2 - x1))) if t1 != t2 else x1


@dataclasses.dataclass
class tracking_entry:
    """Represents a single tracking entry."""

    @dataclasses.dataclass(frozen=True)
    class entry_reference:
        frameID:int = 0
        trackID:int = 0

    @dataclasses.dataclass
    class bounding_box:
        x:float = 0.0
        y:float = 0.0
        width:float = 0.0
        height:float = 0.0

        def linear_interpolation(self, box: tracking_entry.bounding_box, t1: int, t2: int, t: int):
            return tracking_entry.bounding_box(linear_interpolation(self.x, box.x, t1, t2, t), linear_interpolation(self.y, box.y, t1, t2, t), linear_interpolation(self.width, box.width, t1, t2, t), linear_interpolation(self.height, box.height, t1, t2, t))

    reference:entry_reference=dataclasses.field(default_factory=entry_reference)
    box:bounding_box = dataclasses.field(default_factory=bounding_box)
    confidence:float = 0.0

    def mot_format(self, is_gt: bool):
        s: int = 1 if is_gt else -1

        return f"{self.reference.frameID}, {self.reference.trackID}, {self.box.x:.4f}, {self.box.y:.4f}, {self.box.width:.4f}, {self.box.height:.4f}, {self.confidence:.4f}, {s}, {s}, {s}"


@dataclasses.dataclass
class tracking_results:
    """Represents a set of tracking results."""

    entries: list[tracking_entry] = dataclasses.field(default_factory=list)

    class parsing(enum.Enum):
        default_gt_path = pathlib.Path("gt/gt.txt")

    def read_mot(self, file_path: pathlib.Path):
        with file_path.open() as file:
            self.entries = [tracking_entry(tracking_entry.entry_reference(int(float(values[0])), int(float(values[1]))), tracking_entry.bounding_box(float(values[2]), float(values[3]), float(values[4]), float(values[5])), float(values[6])) for values in [line.strip().split(",") for line in file.readlines()]]

            return True

        return False

    def read_person_path_22(self, file_path: pathlib.Path):
        with file_path.open() as file:
            self.entries = [tracking_entry(tracking_entry.entry_reference(entity["blob"]["frame_idx"] + 1, entity["id"]), tracking_entry.bounding_box(float(entity["bb"][0]), float(entity["bb"][1]), float(entity["bb"][2]), float(entity["bb"][3])), entity["confidence"] if "confidence" in entity else 1.0) for entity in json.load(file)["entities"]]

            return True

        return False

    def write_mot(self, file_path: pathlib.Path, is_gt: bool):
        os.makedirs(file_path.parent, exist_ok=True)

        with (file_path).open("w") as file:
            file.writelines(entry.mot_format(is_gt) + "\n" for entry in self.entries)

            return True

        return False

    def sort(self, frame_track: bool):
        self.entries.sort(key=lambda entry: ((entry.reference.frameID, entry.reference.trackID) if frame_track else (entry.reference.trackID, entry.reference.frameID)))

    def frame_IDs(self):
        return {entry.reference.frameID for entry in self.entries}

    def track_IDs(self):
        return {entry.reference.trackID for entry in self.entries}

    def frames_by_track(self):
        ret = collections.defaultdict[int, set[int]](set)

        for entry in self.entries:
            ret[entry.reference.trackID].add(entry.reference.frameID)

        return dict(ret)

    def tracks_by_frame(self):
        ret = collections.defaultdict[int, set[int]](set)

        for entry in self.entries:
            ret[entry.reference.frameID].add(entry.reference.trackID)

        return dict(ret)

    def entry_by_reference(self):
        return {tracking_entry.entry_reference(entry.reference.frameID, entry.reference.trackID): entry for entry in self.entries}

    def results_by_frame(self):
        results = collections.defaultdict[int, tracking_results](tracking_results)

        for entry in self.entries:
            results[entry.reference.frameID].entries.append(entry)

        return dict(results)

    def results_by_track(self):
        results = collections.defaultdict[int, tracking_results](tracking_results)

        for entry in self.entries:
            results[entry.reference.trackID].entries.append(entry)

        return dict(results)

    def correct_entries(self, annotated_frames: set[int]):
        """Returns entries that correspond to the specified valid frames. This is useful for quantitative evaluation to avoid false positives."""

        return tracking_results([entry for entry in self.entries if entry.reference.frameID in annotated_frames])

    def correct_metrics(self, annotated_frames: set[int], history_size: float):
        """Returns corrected metrics, accounting for missing annotated frames.

        Parameters
        ----------
        Input : Desired history size for local association accuracy evaluation.

        Returns
        -------
        History size : int
        Mean frame spacing : float
        Mean density : float
        """

        frames = sorted(annotated_frames)
        spacing = float(numpy.mean([frames[i] - frames[i - 1] for i in range(1, len(frames))])) if len(frames) > 1 else 0.0
        density = (len(self.entries) * spacing) / max(frames) if len(frames) > 1 else 0.0
        corrected_history_size=max(1, round(history_size / (spacing if spacing > 0 else 1)))

        return corrected_history_size,spacing,density

    def full_frame_mapping(self):
        """Maps all frames for each track, returning previous and next frame references. This is useful for qualitative evaluation to avoid flickering visual artifacts in case of missing annotated frames."""

        references: list[dict[tracking_entry.entry_reference, tracking_entry.entry_reference]] = [{}, {}]

        for track_id, track_frames in self.frames_by_track().items():
            for i, frame_range in enumerate([range(min(track_frames), max(track_frames) + 1), range(max(track_frames), min(track_frames) - 1, -1)]):
                reference_frame: int | None = None

                for frame_id in frame_range:
                    if frame_id in track_frames:
                        reference_frame = frame_id

                    if reference_frame is not None:
                        references[i][tracking_entry.entry_reference(frame_id, track_id)] = tracking_entry.entry_reference(reference_frame, track_id)

        return references[0], references[1]


def annotations_mot_to_coco(datasets_dir: pathlib.Path, dataset: str, splits: typing.Iterable[str] = ["train", "test", "train_half", "val_half"], sequences_map: str = "seqmap.txt", image_filename_format: str = "06d", half_video=True, create_splitted_ann=True, create_splitted_det=True, prepend_dataset_and_split=False):
    out_path = datasets_dir / dataset / "annotations"
    os.makedirs(out_path, exist_ok=True)

    for split in splits:
        data_path = datasets_dir / dataset / ("test" if split == "test" else "train")
        out = {"images": [], "annotations": [], "videos": [], "categories": [{"id": 1, "name": "pedestrian"}]}
        image_cnt = 0
        ann_cnt = 0
        video_cnt = 0
        tid_curr = 0
        tid_last = -1
        seqmap = sequence_map()
        seqmap.read(data_path, sequences_map)
        for seq in sorted(seqmap.seqs):
            video_cnt += 1  # video sequence number.
            out["videos"].append({"id": video_cnt, "file_name": seq})
            seq_path = data_path / seq
            num_images = len([f.name for f in (seq_path / "img1").iterdir() if f.is_file() and (f.suffix == ".jpg")])  # half and half

            if half_video and ("half" in split):
                image_range = [0, num_images // 2] if "train" in split else [num_images // 2 + 1, num_images - 1]
            else:
                image_range = [0, num_images - 1]

            for i in range(num_images):
                if i < image_range[0] or i > image_range[1]:
                    continue
                img = cv2.imread((data_path / f"{seq}/img1/{( i + 1):{image_filename_format}}.jpg").as_posix())
                height, width = img.shape[:2] if img is not None else (0, 0)
                image_info = {
                    "file_name": (f"{dataset}/{'test' if split == 'test' else 'train'}/{seq}/img1/{(i + 1):{image_filename_format}}.jpg" if prepend_dataset_and_split else f"{seq}/img1/{( i + 1):{image_filename_format}}.jpg"),  # image name.
                    # image number in the entire training set.
                    "id": image_cnt + i + 1,
                    "frame_id": i + 1 - image_range[0],
                    # image number in the video sequence, starting from 1.
                    "prev_image_id": (image_cnt + i if i > 0 else -1),  # image number in the entire training set.
                    "next_image_id": image_cnt + i + 2 if i < num_images - 1 else -1,
                    "video_id": video_cnt,
                    "height": height,
                    "width": width,
                }
                out["images"].append(image_info)
            print(f"{seq}: {num_images} images")
            if split != "test":
                anns = numpy.loadtxt((seq_path / tracking_results.parsing.default_gt_path.value).as_posix(), dtype=numpy.float32, delimiter=",")
                if create_splitted_ann and ("half" in split):
                    anns_out = numpy.array((anns[i] for i in range(anns.shape[0]) if int(anns[i][0]) - 1 >= image_range[0] and int(anns[i][0]) - 1 <= image_range[1]), numpy.float32)
                    anns_out[:, 0] -= image_range[0]
                    fout = (seq_path / "gt" / f"gt_{split}.txt").open("w")
                    for o in anns_out:
                        fout.write("{:d},{:d},{:d},{:d},{:d},{:d},{:d},{:d},{:.6f}\n".format(int(o[0]), int(o[1]), int(o[2]), int(o[3]), int(o[4]), int(o[5]), int(o[6]), int(o[7]), o[8]))
                    fout.close()
                if create_splitted_det and ("half" in split):
                    dets = numpy.loadtxt((seq_path / "det" / "det.txt").as_posix(), dtype=numpy.float32, delimiter=",")
                    dets_out = numpy.array((dets[i] for i in range(dets.shape[0]) if int(dets[i][0]) - 1 >= image_range[0] and int(dets[i][0]) - 1 <= image_range[1]), numpy.float32)
                    dets_out[:, 0] -= image_range[0]
                    dout = (seq_path / "det" / f"det_{split}.txt").open("w")
                    for o in dets_out:
                        dout.write("{:d},{:d},{:.1f},{:.1f},{:.1f},{:.1f},{:.6f}\n".format(int(o[0]), int(o[1]), float(o[2]), float(o[3]), float(o[4]), float(o[5]), float(o[6])))
                    dout.close()

                print(f"{int(anns[:, 0].max())} ann images")
                for i in range(anns.shape[0]):
                    frame_id = int(anns[i][0])
                    if frame_id - 1 < image_range[0] or frame_id - 1 > image_range[1]:
                        continue
                    track_id = int(anns[i][1])
                    ann_cnt += 1
                    if not ("15" in (datasets_dir / dataset).as_posix()):
                        # if not (float(anns[i][8]) >= 0.25):  # visibility.
                        # continue
                        if not (int(anns[i][6]) == 1):  # whether ignore.
                            continue
                        if int(anns[i][7]) in [3, 4, 5, 6, 9, 10, 11]:  # Non-person
                            continue
                        if int(anns[i][7]) in [2, 7, 8, 12]:  # Ignored person
                            # category_id = -1
                            continue
                        else:
                            category_id = 1  # pedestrian(non-static)
                            if not track_id == tid_last:
                                tid_curr += 1
                                tid_last = track_id
                    else:
                        category_id = 1
                    ann = {"id": ann_cnt, "category_id": category_id, "image_id": image_cnt + frame_id, "track_id": tid_curr, "bbox": anns[i][2:6].tolist(), "conf": float(anns[i][6]), "iscrowd": 0, "area": float(anns[i][4] * anns[i][5])}
                    out["annotations"].append(ann)
            image_cnt += num_images
            print(tid_curr, tid_last)
        print(f"loaded {split} for {len(out['images'])} images and {len(out['annotations'])} samples")
        json.dump(out, (out_path / f"{split}.json").open("w"))


def gt_file_link(results_path: pathlib.Path, sequence_folder_path: pathlib.Path):
    os.makedirs(results_path, exist_ok=True)
    return subprocess.run(("cmd.exe", "/c", "mklink", (results_path / (sequence_folder_path.name + ".txt")).absolute().as_posix().replace("/", "\\"), (sequence_folder_path / tracking_results.parsing.default_ground_truth_folder_path.value).absolute().as_posix().replace("/", "\\")), capture_output=True, text=True)