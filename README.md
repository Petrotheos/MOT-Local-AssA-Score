# MOT Local AssA Score

> [![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
This is research software accompanying a **BSc thesis** ([Direct](http://ir.lib.uth.gr/xmlui/handle/11615/89861), [Persistent](http://hdl.handle.net/11615/89861)).

***
<a href="experiment/PersonPath22/PersonPath22-00023_2x2_x265 (H.265_AMD Q35).mp4">
  <img src="experiment/PersonPath22/PersonPath22-00023_2x2_x265_019.jpg"
       alt="Local AssA evaluation comparison"
       align="right"
       style="margin-left: 20px;"
       width="45%">
</a>

Object-level and time-local association analysis for **multi-object tracking (MOT)**. This repository implements a local variant of association accuracy inspired by the association component of HOTA. Instead of reducing an entire sequence to one score, it assigns scores to individual ground-truth and predicted tracks at each annotated frame over a configurable history window.

## Repository contents
| File | Purpose |
|---|---|
| `dataset.py` | converts selected MOT data to COCO-style JSON and exports annotated images/videos. reads MOTChallenge-format results and PersonPath22 annotations. handles sparse annotations.
Annotations sparsity handling routines, assuming gaps are missing annotated frames and not object disappearances.
MOT/PersonPath22 I/O, sequence metadata, sparse-annotation handling, conversion and video utilities |
| `evaluation.py` | matches ground truth and predictions with IoU and Hungarian assignment. averages local association scores over IoU thresholds `0.05, 0.10, ..., 0.95`. IoU matching and local AssA computation |
| `draw.py` | visualizes true positives, false negatives, false positives, IDs, and score values. Color-coded visualization of tracking results and local scores |
| `comparison.py` | finds frames, tracks, and intervals where multiple trackers agree or disagree. Multi-tracker agreement/disagreement analysis and peak-interval detection |
| `example.py` | End-to-end PersonPath22 example |

## Diagram
**MOT ground truth + tracker results**
→ Rolling history window
→ Local GT/PR association scores
→ Visualization and tracker comparison

## Method overview
For each annotated frame and object, detections are matched by IoU using one-to-one Hungarian assignment. Within a rolling history window, the dominant local correspondence is identified and an association IoU-style score is calculated from locally correct and incorrect identity associations. Scores are computed independently for ground-truth and predicted tracks, then averaged over 19 IoU thresholds from 0.05 to 0.95.

The history window can be specified in frames. In the thesis experiments it was set to approximately one second of video. The visualization example uses an IoU threshold of `0.5` for displaying matches.

## Requirements
- Python 3.10 or newer
- NumPy
- SciPy
- OpenCV
- FFmpeg, optional, for video composition/transcoding

Install the Python dependencies:
```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data layout
The example expects an MOTChallenge-style sequence:
```text
datasets/
└── PersonPath22/
    └── train/
        └── PersonPath22-00023/
            ├── img1/
            ├── gt/gt.txt
            └── seqinfo.ini
```

Tracker outputs are MOT text files with one row per detection:
```text
frame_id, track_id, x, y, width, height, confidence, ...
```
Datasets, model weights, and tracker outputs are **not included**. Obtain them from their original providers and follow their licenses and terms.

## Quick start
1. Place the five Python modules in the repository root.
2. Install `requirements.txt`.
3. Edit the paths, sequence ID, tracker folders, and FFmpeg path in `example.py`.
4. Run:

```bash
python example.py
```

The example prepares the PersonPath22 sequence, draws results, creates local-score visualizations, and prints agreement/disagreement samples and intervals.

## Minimal evaluation example
```python
import dataset
import evaluation

truth = dataset.tracking_results()
truth.read_mot("path/to/sequence/gt/gt.txt")

prediction = dataset.tracking_results()
prediction.read_mot("path/to/tracker/sequence.txt")

annotated_frames = truth.frame_IDs()
history_frames = 24  # about one second for a 24 FPS sequence

scores_gt, scores_pr = evaluation.evaluate_local_assa_thresholds(
    truth,
    prediction.correct_entries(annotated_frames),
    annotated_frames,
    history_frames,
)
```

`pathlib.Path` objects may be required by some I/O methods in the current implementation.

## Visualization legend
- Outlined box with two IDs: matched ground-truth/predicted pair;
- `+`: False negative ground-truth object;
- `X`: False positive prediction;
- Red → Yellow → Green: Local association score from 0 to 1.

Add one or two short, compressed GIFs or MP4 clips under `docs/media/` and embed them here. Use only footage and annotations you are permitted to redistribute. Avoid committing full datasets, long videos, or model weights.

## Important implementation notes
- `example.py` currently contains Windows-specific FFmpeg paths.
- `dataset.gt_file_link()` and the FFmpeg helpers are currently Windows-specific.
- Dataset preparation is not automatic. Paths in `example.py` must be adapted locally.
- The current codebase does not yet include automated tests or continuous integration.

## Reproducibility
For a reproducible release, record:
- exact Python and dependency versions;
- dataset version/split and annotation type;
- tracker commit hashes and configuration files;
- sequence FPS and history-window size;
- IoU thresholds and visualization threshold;
- FFmpeg version, if videos are produced.

## Citation
If you use this software, cite it using the metadata in [`CITATION.cff`](CITATION.cff). GitHub will expose this through **Cite this repository**. For an archival citation, create a versioned GitHub release and archive it with Zenodo, then add the DOI to `CITATION.cff`.

## License
Source code is licensed under the [Apache License 2.0](LICENSE). Dataset files, model weights, thesis content, videos, and third-party material remain subject to their own licenses.

The source code in this repository is licensed under the
[Apache License 2.0](LICENSE).

The accompanying thesis is hosted and distributed separately by the
University of Thessaly Institutional Repository. Its inclusion by reference does not place the thesis under the Apache License 2.0.

The thesis remains subject to the rights and access terms stated by the
University of Thessaly Institutional Repository.

Datasets, benchmark annotations, tracker outputs, pretrained weights, and
third-party images or videos are subject to their respective owners' terms
and are not covered by this repository's Apache License 2.0.

Demonstration media are provided for documentation purposes. Underlying
dataset frames remain subject to the original dataset license and terms.

## Contributing
Bug reports and focused pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).
