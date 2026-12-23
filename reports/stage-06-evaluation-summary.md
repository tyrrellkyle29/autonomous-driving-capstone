# Stage 6 — Frozen model final test evaluation

## Sequential process

1. Confirm seven full-data training epochs were completed and choose the preselected epoch-05 320×320 SSDLite MobileNetV3 model. Check the checkpoint SHA-256, frozen inference configuration, and held-out manifest fingerprints. All 18 preflight checks passed.
2. Load the 841 test images spanning 232 leakage-controlled groups and 2,688 annotations across the 11 classes. The test partition was reserved through all training, optimization and threshold selection. No training occurs during this stage.
3. For each image, run the fixed detector on the full frame and four overlapping tiles. Reproject the tile boxes into original-image coordinates and screen internal-boundary boxes. Use the frozen within-class NMS IoU threshold 0.35 and cross-class NMS IoU threshold 0.80. Retain at most 100 detections, with the fixed operating confidence cutoff 0.35.
4. Match predictions at IoU ≥ 0.50 to same-class ground-truth boxes in decreasing confidence order. Each reference object can match at most one prediction. Match = true positive; unmatched prediction = false positive; unmatched reference object = false negative. Micro-averaged precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = harmonic mean of precision and recall. Score the same raw ranked predictions with standard COCO mAP at IoU thresholds 0.50 through 0.95 and report size-specific AP.
5. Select six test image IDs by seed 42 from distinct leakage groups before inference. Generate side-by-side ground truth and predictions using the fixed operating cutoff. The visual review includes correct detections, missed distant objects, overlapping boxes and class confusion.
6. Reconcile all class counts and verify checkpoint, selection and dataset fingerprints post-evaluation. All 18 integrity checks passed, all 841 test images were evaluated, and all 2,688 reference objects are accounted for. No threshold or weight was adjusted after looking at test results.

## Final validation and test comparison

| Metric | Validation | Held-out test |
| --- | ---: | ---: |
| Images | 840 | 841 |
| Ground-truth annotations | 2,715 | 2,688 |
| True positives | 1,059 | 850 |
| False positives | 682 | 623 |
| False negatives | 1,656 | 1,838 |
| Precision | 60.83% | 57.71% |
| Recall | 39.01% | 31.62% |
| F1 | 47.53% | 40.86% |
| mAP50–95 | 11.40% | 9.87% |
| mAP50 | 25.00% | 20.94% |
| Small object AP | 1.73% | 2.11% |

The model detected 850 of 2,688 annotated test objects with the correct class and sufficient bounding-box overlap. It returned 1,473 operating-point predictions, 623 of which did not match ground truth. Recall indicates it missed roughly 68% of annotated objects. The lower test F1 is an independent assessment of generalization. Test mAP75 is 8.22%, medium-object AP 6.21%, large-object AP 19.27%, and average recall at 100 detections 17.59%. There were zero same-class and 44 cross-class highly overlapping prediction pairs at IoU ≥ 0.75 at the operating cutoff. Overlap pairs are a diagnostic and need not be incorrect duplicates.

## Class-level results at the fixed operating cutoff

| Class | Test objects | TP | FP | FN | Precision | Recall | F1 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Articulated truck | 69 | 10 | 19 | 59 | 34.48% | 14.49% | 20.41% | 6.26% |
| Bicycle | 21 | 10 | 5 | 11 | 66.67% | 47.62% | 55.56% | 17.60% |
| Bus | 84 | 52 | 63 | 32 | 45.22% | 61.90% | 52.26% | 33.07% |
| Car | 1,810 | 657 | 402 | 1,153 | 62.04% | 36.30% | 45.80% | 19.69% |
| Motorcycle | 14 | 0 | 0 | 14 | 0.00% | 0.00% | 0.00% | 3.17% |
| Motorized vehicle | 193 | 1 | 1 | 192 | 50.00% | 0.52% | 1.03% | 1.17% |
| Non-motorized vehicle | 16 | 0 | 5 | 16 | 0.00% | 0.00% | 0.00% | 0.00% |
| Pedestrian | 51 | 0 | 2 | 51 | 0.00% | 0.00% | 0.00% | 0.42% |
| Pickup truck | 316 | 109 | 104 | 207 | 51.17% | 34.49% | 41.21% | 17.81% |
| Single-unit truck | 45 | 3 | 13 | 42 | 18.75% | 6.67% | 9.84% | 2.25% |
| Work van | 69 | 8 | 9 | 61 | 47.06% | 11.59% | 18.60% | 7.08% |

Precision is reported as zero by convention when a class has no predicted positives. AP can be nonzero even if its operating-point precision or recall is zero because AP uses ranked predictions across confidence scores. Bus and bicycle performance is stronger than the rare-category average; motorcycle, pedestrian and non-motorized vehicle have no correct matches at the chosen operating threshold. These are material limitations for this educational object-detection model, especially for vulnerable road users. It is unsuitable for safety-critical deployment.

## Example inference observations

The fixed image review (`data/stage-06/test-inference-review.jpg`) includes a correctly classified bus in image `00002358` while a smaller car is missed; a pickup classified as a car and a false detection in `00002455`; and a correctly localized single-unit truck in `00003874`. These representative examples are drawn from a fixed sample of distinct groups rather than chosen for favorable results.

## Evidence and stage completion

`stage-06-test-results.json` contains the exact operating-point and COCO metrics, class supports, image sample IDs, frozen model hash, selection hash and test fingerprints. `stage-06-postflight.json` records 18 passed source and split integrity checks. `src/evaluate_final_test.py` is the reproducible entry point and refuses to rerun once a final report exists. The original datasets and frozen model specification remain unchanged. Stage 6 is complete. Part 2 Tesla exploratory safety analysis remains a separate capstone task.
