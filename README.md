# Autonomous Driving — AIML Capstone 1

This project develops a vehicle object detector and separately analyzes the provided Tesla fatal-accident records as specified by the course problem statement.

## Milestones

| Stage | Deliverable | Status |
| --- | --- | --- |
| 1 | Reproducible setup and raw data audit | Audit completed; dataset mismatches require resolution |
| 2 | Image-label reconciliation, duplicate grouping, label visualization | Verified reconciliation; duplicate labels and date issues require review |
| 3 | Reproducible group-aware train/validation/test split | Pending |
| 4 | Baseline object detector | Pending |
| 5 | Model tuning and validation | Pending |
| 6 | Held-out evaluation and inference examples | Pending |
| 7 | Accident record cleaning and exploratory analysis | Pending |
| 8 | Final report, demonstration and portfolio release | Pending |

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

See [the audit results](reports/stage-01-audit.json) and [verification notes](reports/stage-01-verification.md). Training requires resolution of the image-label coverage discrepancy and duplicate handling. Accident analysis requires review of non-case rows and coding of missing values.

## Stage 2 reconciliation

```shell
python src/reconcile_datasets.py --data-dir "/path/to/Capstone 1" --work-dir data/stage-02 --report reports/stage-02-reconciliation.json
```

The command produces a complete ID disposition table, matched-image and annotation manifests, duplicate candidates, image overlays, and Tesla record dispositions. See [the Stage 2 verification notes](reports/stage-02-verification.md) for recorded checks and unresolved issues. Local data outputs are excluded from Git.

Raw course data, generated model weights, and local IDE settings are excluded from version control. The repository captures code, reproducibility requirements, aggregate evidence, and completed stage reports for the final portfolio.
