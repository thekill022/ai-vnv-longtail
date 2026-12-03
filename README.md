# AI-VNV Longtail

Experiment report and rendering code for the **KITScenes LongTail World Modeling Challenge 2026**, associated with the World Models in Physical AI workshop at NeurIPS 2026. This is a challenge project, not an accepted NeurIPS paper.

Project page: [docs/index.html](docs/index.html). Enable GitHub Pages through **Settings > Pages > Deploy from a branch > main > /docs**.

## Reported evaluation results

These are the organizer results supplied by the team on December 3, 2026, not local score estimates or a live leaderboard. V1 ranking was reported as 24; V2 ranking was not recorded. Product scores use the evaluator's unrounded values.

| Method | PQ ? | EMC ? MMS ? | EMC ? | MMS ? | L2 mean ? | L2 median ? |
|---|---:|---:|---:|---:|---:|---:|
| Flat-Ground Reprojection + Trajectory Planner | 87.14 | 3.330 | 0.70 | 4.79 | 2.45 m | 1.78 m |
| Multi-View Yaw Reprojection + Trajectory Planner | **88.90** | **3.619** | **0.76** | 4.79 | 2.45 m | 1.78 m |

| Category PQ | V1 | V2 |
|---|---:|---:|
| Sel. (leaderboard label) | 92.99 | 94.26 |
| Rain | 84.69 | 84.99 |
| Construction | 85.27 | 86.29 |
| Overtaking | 85.75 | 87.84 |
| Intersections | 87.29 | 87.81 |
| Night | 85.06 | 98.22 |
| Snow | 82.70 | 84.63 |

V2 improved PQ by **1.76 points**, EMC by **0.06**, and EMC ? MMS by **0.289**. Both submissions used the same trajectory file, so MMS and L2 remained unchanged. Several renderer components changed together; this is not an isolated ablation. Machine-readable results: [docs/results.json](docs/results.json).

## Method

Both versions use the final observed frame of each camera and a supplied predicted trajectory. Each of 400 scenarios produces six videos, each containing 25 future frames at 5 fps, 876?568 pixels.

- **V1:** road assumed 1.6 m below the camera; distant background at 1000 m. Uses translation from trajectory and camera intrinsics/rotation. Calibration translation and yaw are omitted. Missing pixels replicate the source image border.
- **V2:** uses calibrated camera rotation/translation, trajectory-derived yaw, a ground plane at z=-1.5 m following the official visualization example, and neighboring-camera filling. Camera selection favors source pixels farther from image borders. Fixed exposure gains are clipped to 0.8?1.25; seams blend over 8 pixels.

This is geometric reprojection, not diffusion or physical simulation. Upright objects can stretch because the geometry is flat. There is no independent object-motion model or depth-aware occlusion. Exposure differences, parallax, duplication, and seams remain possible. Heading at stops and during reverse motion uses a heuristic. Image coverage is not PQ or EMC.

The prediction file came from an earlier planner experiment. **A verified implementation of the original planner is not included.** This release reproduces rendering given predictions, not the complete submission from raw data alone. The portable CLI is adapted from the production scripts rather than a byte-identical historical environment.

## Reproduction

Python 3.10+ recommended. Recorded hardware: **Mac mini M4, 24 GB unified memory**. Rendering is CPU-based; no Wan/Cosmos weights are required.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
```

Obtain the [KITScenes LongTail dataset](https://huggingface.co/datasets/KIT-MRT/KITScenes-LongTail) separately under its access/licensing terms. Also obtain its README containing the camera_parameters dictionary, and provide the team's predicted trajectory JSONL. Dataset media, prediction files, submission ZIPs, and credentials are not distributed here.

```bash
python check.py --calibration-readme data/README.md
python extract.py --parquet data/test-00000-of-00001.parquet --output outputs/inputs

# Smoke test first; use a fresh directory for the full run:
python render.py --inputs outputs/inputs --trajectories data/trajectories.jsonl --calibration-readme data/README.md --output outputs/v2-smoke --method v2 --scenario 0000000
python render.py --inputs outputs/inputs --trajectories data/trajectories.jsonl --calibration-readme data/README.md --output outputs/v2 --method v2
python package.py --videos outputs/v2 --trajectories data/trajectories.jsonl --output outputs/videos-v2.zip
```

Use --method v1 and a separate output folder for the earlier baseline. Final files are not overwritten; use fresh directories for reruns. Incomplete .partial.mp4 files may be replaced. Source images must be **3504?2272**, matching the calibration used here.

The JSONL must contain exactly 400 unique scenario IDs, 0000000?0000399, each with 25 finite XY pairs in future_trajectory, covering t=0.2?5.0 s. The renderer does not read test future references.

OpenCV must support the **H.264 / avc1** encoder. Some platform wheels omit it; use a compatible build if unavailable. MPEG-4 Part 2 is not a valid substitute for challenge submission.

Packaging verifies all 2400 videos: names, H.264, all 25 decoded frames, 5 fps, resolution, file-size limits, and ZIP CRC. Scripts do not upload anything. Submit video ZIP and trajectory JSONL as **two separate files** in the [official Space](https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge).

```text
videos.zip
??? 0000000/front.mp4
??? 0000000/front_left.mp4
??? ...
??? 0000399/rear_right.mp4
```

Dependency ranges are not a frozen historical environment. Bit-identical encoding and identical organizer scores are not guaranteed. Run the supplied geometry checks and validate full output on the chosen platform.

Release check: the portable V2 renderer was smoke-tested on scenario `0000000` on the original Mac. All six videos had 25 frames at 5 fps; all decoded frames matched the original V2 production output with maximum pixel difference **0**. This single-scenario check is not a full-production rerun.

## Recorded production

| Version | Videos | Render wall time | ZIP bytes |
|---|---:|---:|---:|
| V1 | 2400 | 1075.98 s (~18 min) | 803,049,023 |
| V2 | 2400 | 6114.9 s (~102 min) | 1,070,369,266 |

Times exclude full extraction, copying, upload, and evaluation. Reading the 34 GB Parquet from external storage stalled during the session; copying it to internal storage allowed extraction to complete. The underlying storage issue was not conclusively diagnosed.

## Recommendations

1. **Measure EMC locally on validation.** Compare front/rear yaw, side-camera speed, and official temporal segments directly against V2 before another submission.
2. **Improve depth and occlusion.** Separate road, sky, upright surfaces, and vehicles. Validate metric depth at short horizons first; early uncalibrated dense-depth experiments produced empty frames.
3. **Improve instruction-aware planning.** Evaluate turns, lane changes, and stopping on a fixed split against the submitted planner. Report MMS, ADE/FDE, jerk, and failures. Do not select test predictions using future references.
4. **Stabilize seams over time.** Test global exposure calibration and consistent camera selection. Inspect ghosting, parallax, and flicker rather than coverage alone.
5. **Run controlled ablations.** Change one component at a time; record configurations, file hashes, splits, runtime, and failures. Preserve the best submission. PQ determines ranking; EMC ? MMS breaks ties.

These are proposals, not demonstrated improvements. No claim is made to PQ 99.91 or product 4.700. With MMS fixed at 4.79, product 4.700 requires EMC about 0.981; this is a target constraint, not a forecast.

## Team and references

**AI-VNV Longtail:** Gibran Fathoni Belva, Nur Ahmad Khatim, Grisdy Mahardikana, Yan Akhra Pratama, Nur Ahmad Wahid, Mansur Arief. Names follow the first supplied submission record. Lab affiliation is not specified.

- [Official rules and submission tutorial](https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge/blob/main/src/about.py)
- [KITScenes benchmark](https://www.kitscenes.com/benchmarks/longtail-world-modeling/)
- [Dataset and citation information](https://huggingface.co/datasets/KIT-MRT/KITScenes-LongTail)

No dataset redistribution rights are implied. A code license has not yet been selected by the owner. The project page is a report, not an official evaluator.
