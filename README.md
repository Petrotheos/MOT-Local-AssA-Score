# Local association accuracy score for multi-object tracking (MOT)
This software was developed as part of an undergraduate thesis ([University](http://ir.lib.uth.gr/xmlui/handle/11615/89861) | [Handle.net](http://hdl.handle.net/11615/89861)). It introduces an **object-level**, **temporally localised** measure inspired by [HOTA](https://doi.org/10.1007/s11263-020-01375-2)'s AssA, enabling the **analysis of association consistency as it evolves over time**.

## [`Evaluation`](evaluation.py)
Computes **Local AssA** scores for individual ground-truth and predicted tracks within a **causal**, configurable **trailing history window** ending at the current frame. Unlike HOTA's AssA, which considers associations across the evaluated sequence, Local AssA restricts their temporal scope to recent observations.

This formulation captures how association quality evolves over time, highlighting identity inconsistencies, deterioration, and subsequent recovery. For a history window of \(H\) frames, the score at frame \(t\) considers: $$ W_t = [t - H + 1, \ t] $$

### Interpretation and limitations
- Local AssA complements rather than replaces HOTA's AssA. Because older observations eventually leave the trailing window, local association scores may recover even when a sequence-wide identity inconsistency persists. The history-window size determines the temporal scale of analysis.
- Its causal formulation makes it potentially suitable for incremental **online** evaluation when ground-truth annotations are available. However, the current implementation computes scores offline and does not yet support incremental evaluation.

## [`Visualisation`](draw.py)
<a href="experiment/PersonPath22/PersonPath22-00023_2x2_H.265_AMD_Q35.mp4">
  <img src="experiment/PersonPath22/PersonPath22-00023_2x2_x265_019.jpg"
       alt="Local AssA tracker comparison"
       align="right" width="25%" style="margin-left: 20px;margin-bottom: 20px;">
</a>

- Displays matched identities, false negatives, false positives, and color-coded Local AssA scores.
- For sparse annotations, bounding-box positions, dimensions, and displayed scores may be interpolated between surrounding annotations. Consequently, the visualisation is not strictly causal, and interpolated scores are estimates rather than independently evaluated Local AssA values.

<table align="center">
<tr>

<td valign="top">
<table>
<tr>    <th align="center">Frame evaluation</th>   <th align="center">Shape</th>  <th align="center"><div align="center">Identities</div></th>                  </tr>
<tr>    <td align="center">True positive</td>      <td align="center">□</td>      <td align="center">Ground-truth & Predicted</td>    </tr>
<tr>    <td align="center">False negative</td>     <td align="center">+</td>      <td align="center">Ground-truth</td>                </tr>
<tr>    <td align="center">False positive</td>     <td align="center">X</td>      <td align="center">Predicted</td>                   </tr>
</table>
</td>

<td valign="top">
<table>
<tr>    <th align="center">Temporal evaluation</th>    <th align="center"><div align="center">Color</div></th>  </tr>
<tr>    <td align="center">Low</td>                    <td align="center">🔴</td>                               </tr>
<tr>    <td align="center">Medium</td>                 <td align="center">🟡</td>                               </tr>
<tr>    <td align="center">High</td>                   <td align="center">🟢</td>                               </tr>
</table>
</td>

</tr>
</table>

## [`Multi-tracker comparison`](comparison.py)
Analyses agreement and disagreement across trackers at the object and frame levels, identifying significant tracks, frames, associated temporal intervals, and peaks of agreement or disagreement to support qualitative analysis.

## [`Data I/O and handling`](dataset.py)
Supports [MOTChallenge](https://www.codabench.org/competitions/10050/) and [PersonPath22](https://github.com/amazon-science/tracking-dataset) data formats, including ground-truth annotations, tracker predictions, sequence I/O, sparse annotations handling, and format conversion.

<table>
<tr>

<td valign="center"><pre>
<b>MOTChallenge format</b>
● Dataset structure
● Tracker output
</pre></td>

<td valign="top"><pre>
datasets/PersonPath22/train/PersonPath22-00023/
                            ├── img1/
                            ├── gt/gt.txt
                            └── seqinfo.ini
</pre></td>

<td valign="top"><pre>
[PersonPath22-00023.txt]
frame_id, track_id,
x, y, width, height,
confidence, ...
</pre></td>

</tr>
</table>

## Sparse annotations assumption
Temporal continuity is assumed between consecutive annotations of the same object, with intermediate gaps treated as unannotated frames rather than object disappearances.

## [`Example: Quick Start`](example.py)
- The script does not have a command-line interface. Before running it, prepare the dataset and tracker results, then adjust the dataset paths, split, and sequence selection.
- It performs annotation conversion, generates tracking and Local AssA visualizations, creates a comparison video, and produces agreement/disagreement reports.
- Tracker directories are discovered automatically under the configured results path.

```bash
python example.py
```

## [`Requirements`](requirements.txt)
- [**Python 3.11+**](https://www.python.org/downloads/release/python-31118/), NumPy, SciPy, and OpenCV.
- [**FFmpeg**](https://www.ffmpeg.org/) for optional video conversion and composition. Codec availability, including H.265 support, depends on the installed FFmpeg build.

### Python dependencies
```bash
pip install -r requirements.txt
```

## [`Thesis experimental results`](experiment/)
Comparison of four trackers: **ByteTrack, Hybrid-SORT, Hybrid-SORT-Re-ID, and TrackTrack**
- [**TrackEval**](https://github.com/JonathonLuiten/TrackEval): MOT20 test set and PersonPath22 sequence 00023.
- **Local AssA**: Visualisations and multi-tracker agreement/disagreement analysis on the latter sequence.

## Reproducibility and limitations
- For reproducibility, document the dataset version and split, tracker configurations, annotation sparsity, frame rate, history-window size, IoU thresholds, and dependency versions.
- The repository provides research-oriented software rather than a fully packaged application.
- Automated testing and fully automated workflows are not currently provided.

***
**[Citation](CITATION.cff) | [License](LICENSE) | [Notice](NOTICE) | [Contributing](CONTRIBUTING.md)**