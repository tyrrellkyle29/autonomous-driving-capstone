# Stage 5 — Final seven-epoch training and resolution comparison

## Sequential execution

1. Verify the source datasets and frozen partitions against all 18 integrity checks. Verify the epoch-05 checkpoint hash.
2. Change the SSDLite network input from 320×320 to 512×512 while retaining learned parameters. Confirm finite training losses and valid inference output on a synthetic smoke input. Evaluate the unchanged epoch-05 weights at the new resolution on 840 validation images; mAP50–95 is 1.27%, showing that inference resizing alone did not transfer well.
3. Fine-tune epochs 6 and 7 at 512×512 with batch size five, SGD head learning rate 0.0025, backbone learning rate 0.0005, and seed 42. Each epoch processes 3,909 original training images plus 1,200 targeted crops (600 rare-class and 600 small-object crops). All 5,109 exposure indices are verified exactly once per epoch. Validate each checkpoint on the complete frozen validation partition.
4. Stop training after epoch 7, as requested. Compare the trained epoch-07 512×512 checkpoint against the epoch-05 320×320 checkpoint using seven identical inference and suppression configurations and eight score thresholds (0.10 to 0.50). All comparisons use the same 840 validation images and 2,715 annotations, with operating-point class-aware matching at IoU 0.50.
5. Select the best observed validation F1 across both completed checkpoints and tested operating points. Freeze the model hash and inference settings. Perform independent checkpoint hash and exposure reconciliation for epochs 1–7 and repeat the 18 source/split checks. Keep the 841-image test set unscored.

## Full training history

| Epoch | Input | Original images | Extra crops | Verified exposures | Full-frame mAP50–95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 320 | 3,909 | 0 | 3,909 | 2.38% |
| 2 | 320 | 3,909 | 0 | 3,909 | 5.16% |
| 3 | 320 | 3,909 | 0 | 3,909 | 7.77% |
| 4 | 320 | 3,909 | 1,200 | 5,109 | 11.00% |
| 5 | 320 | 3,909 | 1,200 | 5,109 | 11.75% |
| 6 | 512 | 3,909 | 1,200 | 5,109 | 10.62% |
| 7 | 512 | 3,909 | 1,200 | 5,109 | 10.64% |
| Total | — | 27,363 | 4,800 | 32,163 | — |

The separate Stage 4 pilot is excluded from these seven full-data epochs. The 5,109 exposures are training exposures rather than independent images or test records. The 841-image test partition was not used.

## Resolution and operating-point comparison

| Metric | Epoch 5, 320×320 | Epoch 7, 512×512 |
| --- | ---: | ---: |
| Highest overall mAP50–95 across tested inference configurations | 12.36% | 11.54% |
| Balanced configuration mAP50–95 | 11.40% | 11.11% |
| Balanced configuration mAP50 | 25.00% | 22.80% |
| Balanced configuration small-object AP | 1.73% | 1.56% |
| Balanced configuration rare-class macro AP | 5.02% | 4.72% |
| Best tested confidence threshold | 0.35 | 0.50 |
| Precision at best F1 | 60.83% | 60.03% |
| Recall at best F1 | 39.01% | 38.45% |
| F1 at best tested operating point | 47.53% | 46.88% |
| True positives | 1,059 | 1,044 |
| False positives | 682 | 695 |
| False negatives | 1,656 | 1,671 |

The 320×320 model is preferred because it ranks first on measured precision, recall, F1, strict AP, and small and rare class AP among this comparison. The higher-resolution model did not improve validation sufficiently within the two attempted fine-tuning epochs. Both model checkpoints remain available, and the selection is based on the tested configuration and confidence grid rather than a guarantee of optimality.

## Frozen configuration

- Checkpoint: `models/stage-05-optimized/epoch-05.pt` (320×320 SSDLite MobileNetV3).
- Inference: full frame plus four overlapping 60%-dimension tiles, class-aware NMS IoU 0.35 and cross-class NMS IoU 0.80.
- Score threshold: 0.35, maximum 100 detections per image, tile score weight 1.0.
- Validation precision/recall use one-to-one class-aware matching at IoU 0.50. COCO mAP uses the ranking across confidence scores.
- Selection report: `stage-05-final-selection.json` contains the checkpoint and held-out test manifest hashes, all seven verified epochs, and the two competing operating points.

Training is complete under the seven-epoch limit. The model's remaining missed objects and rare-class accuracy limitations must be stated in the final capstone evaluation. The frozen model can proceed to a one-time test evaluation when authorized. No further tuning should use its test results.
