# Autonomous Driving | AIML Capstone 1

**Tyrrell Kyle** · [GitHub portfolio](https://github.com/tyrrellkyle29)

> End-to-end vehicle object detection and historical Tesla fatal-accident analysis, with reproducible data validation, leakage-controlled model training, held-out evaluation, and documented limitations.

![Python](https://img.shields.io/badge/Python-3.13-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C) ![Status](https://img.shields.io/badge/Capstone-completed-168877)

## Project overview

The Simplilearn AIML Capstone 1 problem statement has two independent components. Part 1 uses a CNN detector to classify and localize 11 road-object classes. Part 2 analyzes historical fatal-accident cases involving Tesla vehicles and the dataset's Autopilot-related indicators.

| Part 1 · Computer vision | Part 2 · Descriptive analytics |
|---|---|
| 5,590 cleaned images, 17,862 bounding boxes | 294 identified fatal-accident cases and 353 reported deaths |
| 7 verified training epochs, four CNN architecture pilots | Daily, annual, geographic, casualty and vehicle-model analysis |
| SSDLite MobileNetV3, 320×320 checkpoint selected by validation | 16 verified-field-positive cases, 19 dataset-coded verified deaths |
| 841 unseen images evaluated once | Missing indicators preserved and overlapping fields reconciled |

## Results

### Part 1 — Vehicle detection

![Seven-epoch training history and final validation versus held-out test metrics](reports/figures/stage-08-model-performance.png)

| Frozen operating metric | Validation | Held-out test |
|---|---:|---:|
| Precision | 60.83% | 57.71% |
| Recall | 39.01% | 31.62% |
| F1 | 47.53% | 40.86% |
| mAP50–95 | 11.40% | 9.87% |
| mAP50 | 25.00% | 20.94% |

The detector uses 320×320 inputs, tiled inference, fixed confidence 0.35, and validated overlap suppression. The held-out test produced 850 true positives, 623 false positives, and 1,838 false negatives. Results demonstrate learning and reproducibility, but rare-class and small-object detection remain weak. This educational model is unsuitable for safety-critical use.

### Part 2 — Tesla accident and Autopilot analysis

![Historical fatal-accident case distribution and Autopilot indicators](reports/figures/stage-07-tesla-analysis.png)

The historical file covers April 2013 through January 2023, with 307 physical rows reconciled to 294 unique cases. The 2022 grouping has the highest recorded count at 93 cases. The USA accounts for 215 cases. The verified Autopilot-deaths field is positive in 16 cases and sums to 19 deaths; the broader verified-plus-SGO field is positive in 24 cases and sums to 27. These are overlapping source indicators. Missing fields do not demonstrate non-involvement, and exposure-normalized Autopilot risk cannot be estimated from fatality records alone.

## Sequential project stages

| Stage | Deliverable and evidence |
|---|---|
| 1 | [Source inventory and initial audit](reports/stage-01-verification.md) — 351,549 annotation rows and 307 Tesla source records verified |
| 2 | [Data reconciliation and cleaning](reports/stage-02-cleaning-decisions.md) — missing images identified, 36 conflicting duplicate IDs quarantined, five date discrepancies flagged |
| 3 | [Leakage-aware split](reports/stage-03-verification.md) — 3,909 train / 840 validation / 841 test images, zero detected cross-partition overlaps |
| 4 | [Architecture comparison](reports/stage-04-results.md) — four CNN pilot models trained and evaluated |
| 5 | [Final training and model freeze](reports/stage-05-final-training-summary.md) — seven epochs, 32,163 exposures, targeted rare/small-object crops and resolution comparison |
| 6 | [Independent test results](reports/stage-06-evaluation-summary.md) — precision, recall, F1, per-class AP and qualitative review |
| 7 | [Tesla safety analysis](reports/stage-07-tesla-safety-summary.md) — all descriptive analytics tasks and data limitations |
| 8 | [Final integrity audit](reports/stage-08-verification.json) — 32 checks passed, both components compiled |

## Reproduce the project

Use the [source-code walkthrough](docs/SOURCE_CODE_GUIDE.md) to explore all 18 Python files in capstone order, and the [complete step-by-step PyCharm and Python runbook](docs/REPRODUCIBILITY.md) for source directories, package versions, training and evaluation commands, and the original seven-epoch configuration. The project can run on CPU or an available Metal GPU.

```text
autonomous-driving-capstone/
├── README.md               Portfolio overview
├── docs/                   Reproducibility and submission traceability
├── src/                    Audits, preprocessing, training, evaluation, analytics
├── reports/                Verified stage evidence, metrics, and aggregate figures
└── requirements.txt        Pinned dependencies
```

The provided course data, individual image review sheets, local checkpoints, and private academic submission PDF are excluded from this public repository. The versioned reports include aggregate results and limited non-personal audit evidence. Supply the original datasets to reproduce the local files and training checkpoints. The academic PDF can be generated locally with `src/build_final_report.py` after completing the evidence pipeline.

## Project limitations and sources

This capstone follows the supplied Simplilearn AIML problem statement. It uses course-provided image annotations and historic Tesla fatal-accident records. Model architecture references are documented in the [architecture review](reports/stage-04-architecture-review.md). NHTSA describes exposure and reporting limitations in its [Level 2 ADAS crash-reporting summary](https://www.nhtsa.gov/sites/nhtsa.gov/files/2022-06/ADAS-L2-SGO-Report-June-2022.pdf#page=4).

The code, data-quality checks, and documentation were developed with assistance from Codex. The results are measured on the supplied data and the holder's frozen evaluation partition. They are not a claim of road-safety suitability, causal Autopilot impact, or a complete census of accidents.
