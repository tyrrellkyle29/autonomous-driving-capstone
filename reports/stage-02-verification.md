# Stage 2 — Reconciliation and verification

## Vehicle image and annotation coverage

The exact filename stem is the image ID. Leading zeros are preserved. Each label row describes one object; the image ID can appear several times legitimately.

| Check | Verified value |
| --- | ---: |
| Unique label image IDs | 110,000 |
| Matched image IDs | 5,626 |
| Missing image IDs | 104,374 |
| Images without annotations | 0 |
| Source annotation rows | 351,549 |
| Matched annotation rows | 17,967 |
| Annotation rows excluded because the image is absent | 333,582 |
| Invalid matched bounding boxes | 0 |

Both reconciliation equations balance. The archive has 5.11% of the labeled image IDs and 5.11% of the annotation rows. All 11 source classes are represented in the matched set, with 12,076 car instances and 95 motorcycle instances. This is an imbalanced, potentially non-representative subset. The provided archive may be intentional or incomplete; obtain confirmation before treating it as the entire dataset.

The eight-image bounding-box contact sheet covers all 11 matched labels and both source image resolutions. Visual inspection verifies the coordinate orientation and rough alignment for the displayed boxes. It is a limited spot check rather than a guarantee of the ground-truth class or completeness of every annotation.

### Duplicate and leakage verification

- 18 byte-identical image pairs have different annotation sets. Resolve each conflicting ground truth by visual review or source clarification, or exclude those images with documented counts.
- A 64-bit difference hash with a Hamming-distance threshold of four identifies 26,276 near-duplicate candidate pairs. The candidate links form 291 multi-image groups; the largest has 174 images. Similar camera views may be false positives. Candidate grouping is conservative and requires review before assigning splits.
- Keep duplicate groups and related camera scenes together; check split coverage by class and ensure a zero shared-group count after creating the split.
- Monitor rare classes, annotation correctness, missing boxes, and label definitions. An aggregate geometry pass does not establish semantic correctness.

## Tesla records

| Disposition | Records |
| --- | ---: |
| Physical source records | 307 |
| Identified cases | 294 |
| Cases with year/date issues | 5 |
| Cases without flagged year/date/death issues | 289 |
| Non-case rows containing content | 8 |
| Blank or dash-only non-case rows | 5 |

Case IDs 1 through 294 are present once each. The identified case records contain 353 reported deaths, matching the total in a non-case summary row. Excluding the 13 non-case rows prevents footer and summary figures from being counted as events. A local disposition CSV retains every source row number for verification.

Case IDs 294, 293, 292, and 268 have year/date disagreements. Case 132 lists `202` with a date in 2020. These values remain unchanged in the case export, and the report records both raw values and the year parsed from the date. Resolve the discrepancies and document the year definition before annual analysis.

Two columns have blank headers and are preserved with positional names. Model values `1` and `2` require review. Blank and dash values are recorded separately throughout the relevant fields; neither is automatically interpreted as zero, a negative status, or verified Autopilot involvement. The cleaned candidate file retains all original case columns and removes only the 13 clearly non-case rows.

## Stage gate

The reconciliation counts and manifest cross-checks pass. Before model training, review the intended dataset coverage, resolve or exclude conflicting exact duplicates, confirm candidate grouping, and validate a group-aware split. Before Tesla annual analysis, establish the year/date and missing-value rules. Both tracks remain traceable to the unmodified source files.
