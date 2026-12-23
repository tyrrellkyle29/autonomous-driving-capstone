# Stage 3 — Leakage-controlled dataset split

## Sequential workflow

1. Load the 5,590 cleaned image IDs and 17,862 matching boxes. The 36 quarantined image IDs and 105 conflicting annotation rows are excluded.
2. Preserve the previously identified difference-hash groups. Recheck file hashes and hash the decoded pixel content independently to detect equal pixels in differently encoded files.
3. Compute 63-bit perceptual hashes and compare all candidates at Hamming distance ≤ 6. Compute image-scene similarity from normalized luminance and gradients, excluding the bottom timestamp strip. Flag pairs with luminance correlation ≥ 0.975 and gradient correlation ≥ 0.93.
4. Merge all linked images transitively so images connected through a third image remain together. The final set comprises 1,545 groups; the largest contains 306 images.
5. Use seed 42 to allocate entire groups to a 70/15/15 target, balancing image counts, group counts and the 11 class annotation counts. Refine the initial allocation through whole-group moves that reduce the balance objective.
6. Write separate image and annotation manifests for training, validation and testing. Verify class coverage and complete membership against the cleaned data.
7. Independently check zero cross-partition group overlap, file hash overlap, decoded pixel hash overlap and identified similarity links. Save SHA-256 fingerprints for all split files, especially the held-out test dataset.

## Verified split

| Partition | Image IDs | Annotation rows | Independent similarity groups | Image proportion |
| --- | ---: | ---: | ---: | ---: |
| Training | 3,909 | 12,459 | 1,082 | 69.93% |
| Validation | 840 | 2,715 | 231 | 15.03% |
| Test | 841 | 2,688 | 232 | 15.04% |
| Total | 5,590 | 17,862 | 1,545 | 100% |

All 11 classes occur in all three partitions. Rare-class evaluation remains uncertain, especially motorcycle (64 training, 17 validation, 14 test) and non-motorized vehicle (73 training, 16 validation, 16 test). Report class-level metrics and support counts.

## Leakage findings

The grouping uses 25,980 previously identified retained dHash links, 26,341 pHash links and 5,462 scene similarity links. These counts include overlapping evidence across methods, so their sum is not a count of unique duplicate image pairs. Near-duplicate and scene links are conservative candidate relationships, not confirmed ground-truth duplicates.

| Check | Cross-partition count |
| --- | ---: |
| Exact original file hashes | 0 |
| Exact decoded pixel hashes | 0 |
| Connected similarity groups | 0 |
| Recorded similarity candidate links | 0 |

The independent verification additionally confirms every cleaned record and annotation is present exactly as expected, with the quarantine excluded. The recorded hash fingerprints make later changes to the manifest detectable.

The dataset has no explicit camera or recording-session identifiers. Visual fingerprints detect many related scenes, but changes in lighting, camera angle, or framing could hide related captures. Thus the checks demonstrate zero detected overlap under the documented rules, rather than absolute proof of scene independence. If camera/session metadata becomes available, incorporate it into grouping before training.

## Stage 4 requirements

Fit preprocessing, class rebalancing, augmentation and model weights using training data only. Perform model selection and parameter tuning using validation results. Keep the test manifest unchanged and reserve evaluation on it for the final selected model. Do not import any excluded annotation or test image through another file or pretrained project-specific cache. The Tesla analysis is a separate assignment track and does not feed into detector training.
