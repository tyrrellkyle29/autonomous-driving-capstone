# Source-code walkthrough

**Tyrrell Kyle | Simplilearn AIML Capstone 1 — Autonomous Driving**

The project contains 18 Python source files that carry out the complete capstone pipeline. Open any file below to inspect its implementation. The detailed [reproducibility runbook](REPRODUCIBILITY.md) contains exact commands. The original datasets and local model checkpoints are generated or supplied separately and are excluded from the public repository.

## Sequential source-code map

| Stage | Python source | What it does |
|---|---|---|
| 1. Data audit | [`audit_datasets.py`](../src/audit_datasets.py) | Inventories the image archive, checks source hashes, validates labels and inspects the Tesla CSV. |
| 2. Data reconciliation | [`reconcile_datasets.py`](../src/reconcile_datasets.py) | Matches image IDs to annotations, identifies missing IDs and near duplicates, and classifies Tesla records. |
| 2. Cleaning decisions | [`resolve_conflicts.py`](../src/resolve_conflicts.py) | Compares duplicate annotations, quarantines conflicting pairs, and normalizes accident dates and nullable numeric fields. |
| 3. Split | [`split_datasets.py`](../src/split_datasets.py) | Groups related images and allocates the grouped data to training, validation and test partitions. |
| 3. Split verification | [`verify_split.py`](../src/verify_split.py) | Independently verifies image and annotation membership, overlap checks and split file fingerprints. |
| 4. Processing verification | [`verify_stages.py`](../src/verify_stages.py) | Validates source hashes, reconciles stage totals and checks frozen dataset partitions. |
| 4. Architecture pilot | [`benchmark_detectors.py`](../src/benchmark_detectors.py) | Loads original images and boxes, constructs four CNN architectures, trains the pilot, and calculates COCO detection metrics. |
| 4. Architecture evaluation | [`evaluate_pilot.py`](../src/evaluate_pilot.py) | Evaluates each pilot checkpoint against all 840 validation images and ranks candidate models. |
| 5. Full-data training | [`train_selected_detector.py`](../src/train_selected_detector.py) | Fine-tunes SSDLite on the complete training split, with aligned image/box augmentation, per-epoch coverage checks, checkpointing and validation. |
| 5. Targeted optimization | [`optimize_detector.py`](../src/optimize_detector.py) | Creates small-object and rare-class training crops, fine-tunes at 320 and 512 input resolutions, and measures validation performance. |
| 5. Inference tuning | [`tune_inference.py`](../src/tune_inference.py) | Reprojects tiled predictions, compares overlap suppression configurations and confidence thresholds, and measures precision, recall and F1. |
| 5. Qualitative validation | [`review_validation_predictions.py`](../src/review_validation_predictions.py) | Renders selected validation images with ground-truth and predicted bounding boxes. |
| 5. Model freeze | [`freeze_final_model.py`](../src/freeze_final_model.py) | Verifies all seven epoch checkpoints and records the strongest validation-selected checkpoint and inference settings. |
| 6. Final test | [`evaluate_final_test.py`](../src/evaluate_final_test.py) | Scores the frozen model on the held-out test once, calculates detection and class metrics and generates fixed sample inference comparisons. |
| 7. Tesla analysis | [`analyze_tesla_safety.py`](../src/analyze_tesla_safety.py) | Reconciles fatality records, aggregates temporal/geographic/model/casualty distributions and reports Autopilot indicators and limitations. |
| 8. Final verification | [`verify_submission.py`](../src/verify_submission.py) | Runs 32 final integrity checks on source files, splits, checkpoints, results and reconciled Tesla cases. |
| 8. Portfolio figures | [`build_portfolio_figure.py`](../src/build_portfolio_figure.py) | Creates the public aggregate training and held-out performance chart. |
| 8. Academic submission | [`build_final_report.py`](../src/build_final_report.py) | Compiles the completed object detection and accident-analysis components into Tyrrell Kyle's final eight-page PDF. |

## Open the source code in PyCharm

1. Open PyCharm and choose **File → Open**.
2. Select the `autonomous-driving-capstone` project directory that contains `README.md`, `src/`, `docs/`, and `requirements.txt`.
3. In Settings → Python Interpreter, select your project-local `.venv/bin/python` interpreter on macOS, or create a virtual environment and install the pinned requirements with `python -m pip install -r requirements.txt`.
4. Open the `src` directory in the Project pane. Use the sequential table above to follow the source files from stage 1 to stage 8.
5. The [runbook](REPRODUCIBILITY.md) shows how to run each script through PyCharm's Terminal from the repository root. The original course datasets must be available at the source paths passed to the commands.

For a fresh reproduction, run the data audit and cleaning first, followed by the split, training and validation. The existing project's seven epochs and one-time test evaluation are already completed. Inspect the recorded results without rerunning the held-out test or adjusting the model from its outcomes.

## Key files to present during a capstone review

- [Reconciliation and preprocessing](../src/resolve_conflicts.py) — explains how data conflicts were resolved and why duplicate pairs were excluded.
- [Leakage-controlled splitting](../src/split_datasets.py) — shows how related images are grouped before assignment.
- [Training code](../src/train_selected_detector.py) and [optimization](../src/optimize_detector.py) — explain learning, augmentation and checkpoint selection.
- [Frozen-model test evaluation](../src/evaluate_final_test.py) — shows the exact matching logic for TP, FP and FN and produces precision, recall and F1.
- [Tesla safety analysis](../src/analyze_tesla_safety.py) — provides the complete deterministic analysis for the second capstone component.
- [Final integrity checks](../src/verify_submission.py) — establishes reproducibility and result traceability.

All original stage reports, measured metrics and chart evidence remain in [`reports/`](../reports/). The code was developed with Codex assistance and is openly available for inspection in this portfolio.
