# Local association accuracy score for multi-object tracking (MOT)
This software was developed as part of an undergraduate thesis ([University](http://ir.lib.uth.gr/xmlui/handle/11615/89861) | [Handle.net](http://hdl.handle.net/11615/89861)). It introduces an **object-level**, **temporally localised** measure inspired by [HOTA](https://doi.org/10.1007/s11263-020-01375-2)'s AssA, enabling the **analysis of association consistency as it evolves over time**.

## [`Evaluation`](evaluation.py)
Computes **Local AssA** scores for individual ground-truth and predicted tracks within a **causal**, configurable **trailing history-window** ending at the current frame. Unlike HOTA's AssA, which considers associations across the evaluated sequence, Local AssA restricts their temporal scope to recent observations.

This formulation captures how association quality evolves over time, highlighting identity inconsistencies, deterioration, and subsequent recovery. For a history window of $ H $ frames, the score at frame $ t $ considers:

$$ W_t = [t - H + 1, \ t] $$

### Interpretation and limitations
- Local AssA complements rather than replaces HOTA's AssA. Because older observations eventually leave the trailing window, local association scores may recover even when a sequence-wide identity inconsistency persists. The **history-window size** determines the temporal scale of analysis.
- Its causal formulation makes it potentially suitable for incremental **online** evaluation when ground-truth annotations are available. However, the current implementation computes scores offline and does not yet support incremental evaluation.

## [`Visualisation`](draw.py)
<p align="center">
<a href="experiment/PersonPath22/PersonPath22-00023_x265_AMD_Q37.mp4">
  <img src="experiment/PersonPath22/PersonPath22-00023_x265_AMD_Q37.webp" alt="Local AssA tracker comparison">
</a>
</p>

<table align="center" border="0">
<tr>

<td valign="top">
<table>
<tr> <th align="center"><div align="center">Frame</div></th> <th align="center">Shape</th> <th align="center"><div align="center">Identities</div></th> </tr>
<tr> <td align="center">True positive</td>   <td align="center">□</td>      <td align="center">Ground-truth & Predicted</td>   </tr>
<tr> <td align="center">False negative</td>  <td align="center">+</td>      <td align="center">Ground-truth</td>               </tr>
<tr> <td align="center">False positive</td>  <td align="center">X</td>      <td align="center">Predicted</td>                  </tr>
</table>
</td>

<td valign="top">
<table>
<tr>    <th align="center">Local AssA</th>     <th align="center"><div align="center">Color</div></th>  </tr>
<tr>    <td align="center">Low</td>            <td align="center">🔴</td>                               </tr>
<tr>    <td align="center">Medium</td>         <td align="center">🟡</td>                               </tr>
<tr>    <td align="center">High</td>           <td align="center">🟢</td>                               </tr>
</table>
</td>

</tr>
</table>

For **sparse annotations**, bounding-box positions, dimensions, and displayed scores may be interpolated between surrounding annotations. This may incorporate future observations, making the visualisation not strictly causal, while interpolated values represent estimates rather than independently evaluated measurements.

## [`Multi-tracker comparison`](comparison.py)
Analyses agreement and disagreement across trackers at the object and frame levels, identifying significant tracks, frames, associated temporal intervals, and peaks of agreement or disagreement to support qualitative analysis.

The comparison functions print ranked samples and temporal intervals based on Local AssA scores. Reports include tracker scores, frame or track identifiers, and relevant difference statistics. Interval reports additionally provide start/end frames and maximum and mean disagreement.

- **Ground-truth objects:** Individual track/frame references and intervals exhibiting the greatest differences between trackers.
- **Ground-truth frames:** Frame-level comparisons based on the mean association scores of ground-truth objects.
- **Predicted frames:** Frame-level comparisons based on the mean association scores of predicted objects.
- **Disagreement peaks:** Temporal intervals where score differences exceed the mean plus one standard deviation.
- **Agreement analysis:** Samples and intervals with relatively consistent tracker scores, distinguished by high or low average association quality.

## [`Data I/O and handling`](dataset.py)
Supports [MOTChallenge](https://www.codabench.org/competitions/10050/) and [PersonPath22](https://github.com/amazon-science/tracking-dataset) data formats, including ground-truth annotations, tracker predictions, sequence I/O, sparse annotations handling, and format conversion.

<table align="center" border="0">
<tr align="center">

<td valign="top"><pre>
MOT_Dataset/split/MOT_Dataset-Sequence/
[img1/*.jpg] [gt/gt.txt] [seqinfo.ini]
</pre></td>

<td valign="top"><pre>
[MOT_Dataset-Sequence.txt]
frame_id, track_id, x, y, width, height, confidence, -1, -1, -1
</pre></td>

</tr>
</table>

## Sparse annotations used
**Temporal continuity** is assumed between consecutive annotations of the same object, with intermediate gaps treated as unannotated frames rather than object disappearances.

## [`Example: Quick Start`](example.py)
- The script does not have a command-line interface. Before running it, prepare the dataset and tracker results, then adjust the dataset paths, split, and sequence selection.
- It performs annotation conversion, generates tracking and Local AssA visualisations, creates a comparison video, and produces agreement/disagreement reports.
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
- **Comparison** of ByteTrack, Hybrid-SORT, Hybrid-SORT-Re-ID, and TrackTrack on sequence PersonPath22-00023.
- **Evaluation** with [TrackEval](https://github.com/JonathonLuiten/TrackEval), Local AssA visualisations and multi-tracker agreement/disagreement analysis.

## Reproducibility and limitations
- For reproducibility, document the dataset version and split, tracker configurations, annotation sparsity, frame rate, history-window size, IoU thresholds, and dependency versions.
- The repository provides research-oriented software rather than a fully packaged application.
- Automated testing and fully automated workflows are not currently provided.

***
**[Citation](CITATION.cff) | [License](LICENSE) | [Notice](NOTICE) | [Contributing](CONTRIBUTING.md)**
