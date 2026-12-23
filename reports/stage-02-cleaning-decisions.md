# Stage 2 — Conflict resolution and cleaning decisions

## Identical images

All 18 exact pairs were reviewed side by side with class labels and boxes. Their image bytes match, so the difference is in the human annotations, not the images. The two label sets have no exactly identical annotations in any pair. A one-to-one spatial comparison at intersection-over-union (IoU) ≥ 0.50 distinguishes similar object locations from unmatched objects; the pairing is diagnostic and does not decide ground truth.

| Conflict type | Pairs | Explanation |
| --- | ---: | --- |
| Box placement only | 9 | Corresponding object classes and counts agree; coordinates differ |
| Object count / missing box | 6 | One annotation set marks an additional object or omits one |
| Different class on corresponding object | 4 | A spatially matching object has contradictory class names |

The last two categories overlap in one pair. There are 5 spatially matched objects with contradictory class names. For example, IDs `00000525` and `00005064` label the same two objects as car versus pickup truck and motorized versus non-motorized vehicle. IDs `00001131` and `00003855` have four common car objects, but the second includes two additional motorized objects. IDs `00000357` and `00000482` both contain two cars, with slightly different bounding boxes.

### Decision and reconciliation

Both copies of every conflicting pair are quarantined to avoid selecting or averaging unverified annotations. This is a conservative baseline decision; a later reviewed reannotation may recover one canonical image per pair. The source ZIP and CSV are untouched. The pair details, box coordinates, overlap scores and decisions are available in `stage-02-cleaning.json`; local contact sheets show all 18 pairs with labels.

| Data | Matched before cleaning | Quarantined | Training candidates after cleaning |
| --- | ---: | ---: | ---: |
| Image IDs | 5,626 | 36 | 5,590 |
| Annotation rows | 17,967 | 105 | 17,862 |

All 11 classes remain. All retained images have unique file hashes; every retained image ID has matched annotations. Near-duplicate groups remain a separate split-design concern. No training or test split was assigned.

## Tesla case dates and years

| Case ID | Source year | Source date | Derived analysis year |
| --- | --- | --- | --- |
| 294 | 2022 | 01/17/2023 | 2023 |
| 293 | 2022 | 01/07/2023 | 2023 |
| 292 | 2022 | 01/07/2023 | 2023 |
| 268 | 2020 | 09/16/2022 | 2022 |
| 132 | 202 | 09/17/2020 | 2020 |

The course brief defines Date as the accident occurrence date and Year as the accident year. For reproducible date-based grouping, the clean CSV derives `analysis_year` from the supplied Date field and adds `date_iso` and `year_status`. The original Year and Date fields are preserved, and every disagreement is flagged. This produces internally consistent date/year grouping without asserting independently verified accident dates. Case 132 likely has a truncated year; the other four may contain an incorrect Year or Date. For safety trend conclusions, compare results with flagged cases excluded and disclose any material changes.

All 294 identified case records are retained, with 353 recorded deaths. The 13 non-case rows are excluded from the case dataset and still accounted for in the Stage 2 row-disposition table. Numeric versions of relevant case fields are added; unreported or nonnumeric values become empty, nullable values rather than zero. Original blanks and dashes are retained for interpretation. For example, 278 of 294 values in the verified Autopilot deaths field are blank or dash. An absence of data is not evidence that Autopilot was inactive. The two unnamed source columns and unusual model values remain available for subsequent review.

## How cleaning works

`src/resolve_conflicts.py` compares exact image file hashes, matches spatial boxes, identifies class disagreements and unmatched annotations, and records the decision for every pair. It writes separate retained and quarantined manifests. It also parses source dates, derives analysis years, flags discrepancies and adds nullable numeric columns. The model itself is never asked to correct its own ground truth; these explicit, deterministic data-preparation rules run before model training.
