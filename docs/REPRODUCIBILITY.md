# Reproducibility runbook — Autonomous Driving AIML Capstone 1

This project develops a vehicle object detector and separately analyzes the provided Tesla fatal-accident records as specified by the course problem statement.

## Milestones

| Stage | Deliverable | Status |
| --- | --- | --- |
| 1 | Reproducible setup and raw data audit | Audit completed; dataset mismatches require resolution |
| 2 | Image-label reconciliation, duplicate grouping, label visualization | Verified; exact conflicts quarantined, date-derived analysis years added |
| 3 | Reproducible group-aware train/validation/test split | Verified and frozen |
| 4 | Baseline object detector | Four-model pilot complete; SSDLite provisionally selected, accuracy gate pending full training |
| 5 | Model tuning and validation | Seven epochs completed; 320×320 Epoch 5 checkpoint selected and frozen from validation comparison |
| 6 | Held-out evaluation and inference examples | Complete; 841 held-out images evaluated once with frozen configuration |
| 7 | Accident record cleaning and exploratory analysis | Complete; 294 identified fatal cases and 353 reported deaths reconciled |
| 8 | Final report, demonstration and portfolio release | Complete; see the repository portfolio README and final integrity audit |

## Run in PyCharm

Open this repository as a Python project. Use a Python 3.13 interpreter for the audited environment, or a compatible interpreter with the pinned package installed. Select a virtual environment associated with the project and install dependencies:

```shell
python -m pip install -r requirements.txt
```

Run the audit from the project root with a directory containing the original course datasets:

```shell
python src/audit_datasets.py --data-dir "/path/to/Capstone 1" --output reports/stage-01-audit.json
```

Expected source layout:

```text
Capstone 1/
  Part 1/Images.zip
  Part 1/labels.csv
  Part 2/Tesla - Deaths.csv
```

The audit opens images directly from the ZIP and records source checksums, decoded image dimensions, annotation integrity, duplicate counts, and accident file structure. It writes aggregate results only to the chosen report path.

## Stage 1 review

See [the audit results](../reports/stage-01-audit.json) and [verification notes](../reports/stage-01-verification.md). Training requires resolution of the image-label coverage discrepancy and duplicate handling. Accident analysis requires review of non-case rows and coding of missing values.

## Stage 2 reconciliation

```shell
python src/reconcile_datasets.py --data-dir "/path/to/Capstone 1" --work-dir data/stage-02 --report reports/stage-02-reconciliation.json
```

The command produces a complete ID disposition table, matched-image and annotation manifests, duplicate candidates, image overlays, and Tesla record dispositions. See [the Stage 2 verification notes](../reports/stage-02-verification.md) for recorded checks and unresolved issues. Local data outputs are excluded from Git.

### Resolve exact-image annotation conflicts and normalize accident dates

```shell
python src/resolve_conflicts.py --stage2 data/stage-02 --output data/cleaned --images "/path/to/Capstone 1/Part 1/Images.zip" --report reports/stage-02-cleaning.json
```

The command writes the training-candidate image and annotation manifests, a quarantine manifest, review images, and 294 Tesla case rows with ISO dates and a date-derived analysis year. See [cleaning decisions](../reports/stage-02-cleaning-decisions.md). Raw year, date, annotation, and missing-value information remains available for audit.

## Stage 3 leakage-controlled split

```shell
python src/split_datasets.py --cleaned data/cleaned --stage2 data/stage-02 --images "/path/to/Capstone 1/Part 1/Images.zip" --output data/stage-03 --report reports/stage-03-split.json --seed 42
python src/verify_split.py --cleaned data/cleaned --splits data/stage-03 --report reports/stage-03-verification.json
```

The split uses 70% training, 15% validation and 15% test targets with connected similarity groups kept intact. The independent verifier checks all row memberships, annotations, duplicate groups, file hashes, decoded pixel hashes and recorded similarity links. See [Stage 3 verification](../reports/stage-03-verification.md). Use the recorded checksums to verify the frozen files before model training and final evaluation.

## Stage 4 architecture screening and baseline pilot

Install the pinned packages in a project-local Python environment. The benchmark downloads official ImageNet backbone weights into the ignored model directory when they are unavailable locally. Run the data-lineage checks first, then compare candidates on a deterministic, class-covered pilot. Checkpoints are evaluated against the full validation set with common confidence and detection-count settings.

```shell
python src/verify_stages.py --source "/path/to/Capstone 1" --reports reports --splits data/stage-03 --output reports/stage-04-preflight.json
python src/benchmark_detectors.py --split-dir data/stage-03 --verification reports/stage-03-verification.json --images "/path/to/Capstone 1/Part 1/Images.zip" --output models/stage-04 --report reports/stage-04-pilot.json --train-limit 96 --validation-limit 96 --epochs 2
python src/evaluate_pilot.py --split-dir data/stage-03 --verification reports/stage-03-verification.json --images "/path/to/Capstone 1/Part 1/Images.zip" --pilot reports/stage-04-pilot.json --models models/stage-04 --report reports/stage-04-full-validation.json
```

The initial pilot is intended to demonstrate learnability and compare early baselines. The held-out test partition is reserved for final evaluation of a fully trained selected model.

See [architecture review](../reports/stage-04-architecture-review.md) and [baseline results](../reports/stage-04-results.md) for the measured decision. The pilot checkpoint is a development artifact and cannot support a claim of final detector accuracy.

## Stage 5 full-data training

The selected SSDLite pilot checkpoint was fine-tuned on all 3,909 training images. Each epoch checks complete unique image coverage and evaluates the entire frozen validation partition. The following command uses the Metal GPU when available; replace `--device mps` with `--device cpu` on other machines. For unsupported Metal operators, set the environment variable `PYTORCH_ENABLE_MPS_FALLBACK=1` in the shell or PyCharm run configuration.

```shell
python src/train_selected_detector.py --split-dir data/stage-03 --verification reports/stage-03-verification.json --images "/path/to/Capstone 1/Part 1/Images.zip" --pilot-results reports/stage-04-full-validation.json --pilot-checkpoint models/stage-04/ssdlite320.pt --output models/stage-05 --report reports/stage-05-training.json --epochs 3 --batch-size 8 --device mps
```

See [Stage 5 execution and verification](../reports/stage-05-training-summary.md). All three checkpoints are stored locally under `models/stage-05/`; the selected initial checkpoint is `epoch-03.pt`. To continue the same configuration, add `--resume` and set `--epochs` to the desired cumulative epoch count. Do not use the test split during tuning.

### Stage 5 targeted optimization

```shell
python src/optimize_detector.py --split-dir data/stage-03 --verification reports/stage-03-verification.json --images "/path/to/Capstone 1/Part 1/Images.zip" --initial-report reports/stage-05-training.json --initial-models models/stage-05 --weights-cache models/stage-04/weights_cache --output models/stage-05-optimized --report reports/stage-05-optimization.json --epochs 2 --extras 1200 --batch-size 8 --device mps
python src/tune_inference.py --split-dir data/stage-03 --verification reports/stage-03-verification.json --images "/path/to/Capstone 1/Part 1/Images.zip" --initial-report reports/stage-05-training.json --initial-models models/stage-05 --optimization-report reports/stage-05-optimization.json --optimized-models models/stage-05-optimized --weights-cache models/stage-04/weights_cache --report reports/stage-05-inference-tuning.json --device mps
```

See [targeted optimization results](../reports/stage-05-optimization-summary.md). The epoch-05 checkpoint and both the highest-AP and balanced inference configurations are documented.

### Stage 5 final resolution experiment and selection

Two additional high-resolution epochs (6 and 7) used a 512×512 network input, all 3,909 original training images, and 1,200 targeted training-only crops each. The 320×320 and 512×512 checkpoints were compared on the same validation images, seven suppression configurations, and eight confidence thresholds. Training stops at epoch 7. The frozen selection uses the 320×320 epoch-05 checkpoint with tiled inference, same-class NMS IoU 0.35, cross-class NMS IoU 0.80, and score threshold 0.35. See [final training and selection report](../reports/stage-05-final-training-summary.md) and [frozen model specification](../reports/stage-05-final-selection.json). No test predictions were generated during Stage 5.

```shell
python src/optimize_detector.py --split-dir data/stage-03 --verification reports/stage-03-verification.json --images "/path/to/Capstone 1/Part 1/Images.zip" --initial-report reports/stage-05-optimization.json --initial-models models/stage-05-optimized --weights-cache models/stage-04/weights_cache --output models/stage-05-highres --report reports/stage-05-highres-training.json --epochs 2 --extras 1200 --batch-size 5 --head-lr 0.0025 --backbone-lr 0.0005 --input-size 512 --resolution-control --device mps
python src/tune_inference.py --split-dir data/stage-03 --verification reports/stage-03-verification.json --images "/path/to/Capstone 1/Part 1/Images.zip" --initial-report reports/stage-05-optimization.json --initial-models models/stage-05-optimized --optimization-report reports/stage-05-highres-training.json --optimized-models models/stage-05-highres --weights-cache models/stage-04/weights_cache --report reports/stage-05-highres-inference.json --prefer-optimized --device mps
python src/tune_inference.py --split-dir data/stage-03 --verification reports/stage-03-verification.json --images "/path/to/Capstone 1/Part 1/Images.zip" --initial-report reports/stage-05-training.json --initial-models models/stage-05 --optimization-report reports/stage-05-optimization.json --optimized-models models/stage-05-optimized --weights-cache models/stage-04/weights_cache --report reports/stage-05-320-threshold-sweep.json --device mps
python src/verify_stages.py --source "/path/to/Capstone 1" --reports reports --splits data/stage-03 --output reports/stage-05-final-postflight.json
python src/freeze_final_model.py
```

## Stage 6 final test evaluation

The frozen checkpoint was evaluated once on all 841 held-out images and 2,688 annotations. See [final test evaluation](../reports/stage-06-evaluation-summary.md) and [machine-readable test results](../reports/stage-06-test-results.json). The evaluation records micro-averaged precision, recall, F1, COCO AP, per-class support, and a reproducible six-image qualitative review. Further model selection based on this test partition would compromise its independent evaluation status.

The Python entry point is `src/evaluate_final_test.py`. It requires the original vehicle-image ZIP and refuses to run again if the final test report exists. The resulting local visual evidence is `data/stage-06/test-inference-review.jpg`.

## Stage 7 Tesla accident and Autopilot analysis

```shell
python src/analyze_tesla_safety.py --source "/path/to/Capstone 1/Part 2/Tesla - Deaths.csv" --cleaned data/cleaned/tesla_clean_cases.csv --stage1 reports/stage-01-audit.json --output data/stage-07 --report reports/stage-07-tesla-analysis.json --figure reports/figures/stage-07-tesla-analysis.png
```

See [Stage 7 analysis and sequential methodology](../reports/stage-07-tesla-safety-summary.md), [machine-readable calculations](../reports/stage-07-tesla-analysis.json), and [summary figure](../reports/figures/stage-07-tesla-analysis.png). The accident analysis is descriptive, separate from the vehicle detector, and treats missing Autopilot indicators as unknown. All source records and derived aggregates reconcile. Detailed exact-date and country/state breakdowns are generated locally under `data/stage-07/`.

## Stage 8 final integrity audit and submission

```shell
python src/verify_submission.py --source "/path/to/Capstone 1"
python src/build_portfolio_figure.py
python src/build_final_report.py
```

The final PDF is generated in `output/pdf/Autonomous-Driving-Capstone-Final-Submission.pdf`. It includes course-image inference examples for academic submission and is kept local. The portfolio README provides a public-facing summary with aggregate figures and links to all original stage reports. Final evidence: [32 verified checks](../reports/stage-08-verification.json).

Raw course data, generated model weights, and local IDE settings are excluded from version control. The repository captures code, reproducibility requirements, aggregate evidence, and completed stage reports for the final portfolio.
