# Evaluation of the two models

This folder evaluates the two models the exam site relies on:

1. The phone detector (YOLO11n, version v6, `web/models/best.onnx`), compared with v3, v5, YOLO26n and YOLO26s.
2. The face check at the door: the DSP model in `project_DSP` alone, and the DSP model followed by SFace (what the site uses).

The full write-up is `results/report.html`. It opens in any browser and has the figures built in.

## Running it

From the `Online exam browser` folder:

```
cd research_analysis
python3.14 run_all.py
```

`--quick` skips the slow parts. Each script can also be run alone:

| Script | What it does | Needs |
|---|---|---|
| `face_eval.py all` | trains the DSP model on ORL + Yale, tests it on unseen photos and strangers, then SFace on top; robustness and 5 extra splits | `project_DSP` |
| `phone_from_scores.py` | all metrics, intervals and tests from the saved per-photo scores in `results/scores` | nothing else |
| `phone_eval.py all` | scores every photo again, box-level AP, photo statistics, leakage by image hash, robustness, occlusion maps | the labelled photos in `project_monitor/labeling` |
| `build_report.py` | writes `results/report.html` from the tables and figures | the steps above |

`common.py` holds the metric code (confusion matrix metrics, bootstrap, McNemar, DeLong, Clopper-Pearson, calibration error) and is shared by all scripts.

Python packages: numpy, scipy, scikit-learn, matplotlib, opencv-python (below 5).

## Output

- `results/tables`: every number in the report, as CSV and JSON
- `results/figures`: every figure, as PNG (150 dpi)
- `results/report.html`: the report
- `results/cache`: saved intermediate results, so a stopped run continues where it was

## Things to know before reading the numbers

- The phone photos were split into training and validation in alternating blocks of 10 consecutive frames. Most validation photos were taken within a few seconds of a training photo, so the photo results are optimistic. The live camera test and the session-level intervals are the safer numbers.
- The face results use only the public ORL and Yale photos, never the private camera photos.
- Training loss curves of v6 are not here because the Kaggle `results.csv` was not saved. Put it in `training_logs/` and run `phone_eval.py analyze`.
