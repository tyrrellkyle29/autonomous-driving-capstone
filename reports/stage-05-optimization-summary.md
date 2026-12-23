# Stage 5 extension — Small objects, rare classes and overlapping predictions

## Sequential verification

1. Recheck the 18 source and split integrity checks. Verify the original Stage 5 epoch-03 checkpoint hash. Retain the immutable test partition.
2. Identify rare training classes with fewer than 250 object instances: bicycle, motorcycle, non-motorized vehicle, pedestrian and single-unit truck. Identify small training objects by box area below 32² pixels after mapping to the 320×320 network input. This is a training sampling criterion, not the COCO original-image size definition used for validation.
3. Fine-tune for two additional epochs (4 and 5). Each uses all 3,909 training images plus 600 rare-class-focused crops and 600 small-object-focused crops. Focus classes are sampled uniformly within the relevant pool. Crops are drawn from training images only, with source ground-truth boxes translated and clipped to the crop. Keep all visible positive-area objects. Apply train-only horizontal flipping with box transformation. Fine-tune backbone and detection heads using Metal GPU, SGD, learning rates 0.0005 and 0.003 respectively, batch size eight, seed 42. Verify 5,109 unique exposure indices per epoch, including every original image exactly once and all planned augmentations. Extra crops are related to existing training images, not additional independent observations.
4. Evaluate both checkpoints on the same 840 validation images and 2,715 ground-truth annotations. Select the highest overall validation mAP50–95 checkpoint: epoch 5.
5. Run full-frame and four overlapping tiles for each validation image. Tiles cover 60% of each original image dimension, and coordinates are mapped back to the full frame. Exclude boxes touching internal tile boundaries. Evaluate seven prediction suppression variants on the same raw candidate pool, using within-class non-maximum suppression (NMS), optional high-overlap cross-class NMS, and one tile-score weighting variant. Keep a maximum of 100 detections per image.
6. Compare overall COCO AP, small-object AP, rare-class AP, and operating-point precision, recall and F1 at confidence 0.25 and matching IoU 0.50. Count predicted overlap pairs at IoU ≥ 0.75. Retain both the maximum-AP choice and the highest-F1 overlap-sensitive choice without using test metrics.
7. Verify both optimized checkpoints, all exposure counts, and seven full-validation configurations. Rerun the 18 source and split integrity checks; all passed. The frozen test set remains unscored.

## Training improvement

| Checkpoint | Original training images | Extra focused crops | mAP50–95 | mAP50 | Small-object AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Epoch 3 | 3,909 | 0 | 7.77% | 15.71% | 1.04% |
| Epoch 4 | 3,909 | 1,200 | 11.00% | 21.77% | 1.30% |
| Epoch 5 | 3,909 | 1,200 | 11.75% | 22.76% | 1.14% |

Across the additional two epochs, 7,818 original-image exposures and 2,400 planned crops were processed. This improves overall AP, but epoch 5 small-object AP declined relative to epoch 4; tiling is tested separately to address that weakness.

## Inference comparison

| Configuration | mAP50–95 | mAP50 | Small AP | Rare macro AP | Precision at .25 | Recall at .25 | F1 at .25 | Cross-class overlap pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full frame, NMS .45 | 11.59% | 23.15% | 1.14% | 4.18% | 56.67% | 30.83% | 39.93% | 276 |
| Full frame, NMS .35 | 11.68% | 23.59% | 1.14% | 4.51% | 57.63% | 30.61% | 39.98% | 276 |
| Full frame with cross-class .80 | 9.95% | 20.30% | 1.14% | 3.25% | 60.33% | 28.62% | 38.82% | 75 |
| Tiles, NMS .45 (highest AP) | 12.35% | 26.89% | 1.79% | 5.59% | 43.12% | 44.31% | 43.71% | 510 |
| Tiles, NMS .35 + cross-class .80 (balanced) | 11.40% | 25.00% | 1.73% | 5.02% | 50.31% | 41.84% | 45.69% | 151 |
| Tiles, NMS .45 + cross-class .80 | 11.45% | 25.08% | 1.73% | 5.14% | 46.40% | 42.43% | 44.32% | 155 |
| Tiles, NMS .45 + cross-class .80, scaled tile scores | 11.44% | 24.75% | 1.74% | 4.96% | 50.91% | 40.22% | 44.94% | 130 |

The highest-AP configuration is `tiled_nms_045`. The overlap-sensitive recommendation for continued development is `tiled_nms_035_cross_080`, selected by highest operating-point F1. It reduces high-overlap cross-class pairs from 510 to 151 relative to unrestricted tiling (70.4% fewer). It also improves recall and small-object AP relative to the ordinary full-frame configuration, at the cost of lower precision than the full-frame model and roughly 0.96 percentage points lower strict overall AP than the maximum-AP tiled choice. Overlap counts are diagnostic and may include genuinely overlapping objects; they are not verified duplicate-object counts.

## Rare-class performance

| Class | Epoch 3 AP | Balanced tiled epoch 5 AP |
| --- | ---: | ---: |
| Bicycle | 0.00% | 10.91% |
| Motorcycle | 0.00% | 7.12% |
| Non-motorized vehicle | 7.91% | 4.52% |
| Pedestrian | 0.00% | 1.23% |
| Single-unit truck | 0.59% | 1.32% |
| Rare-class macro AP | 1.70% | 5.02% |

Rare-class performance improved in aggregate, but non-motorized vehicle AP declined and pedestrian and single-unit truck detection remain weak. Small-object AP is still low at 1.73% even in the balanced tile configuration. At confidence 0.25 and IoU 0.50, the balanced model has 1,136 true positives, 1,122 false positives and 1,579 false negatives. These results are insufficient for accurate road-safety deployment or a final accuracy claim, and the test partition must remain reserved while the model is still being tuned. A higher input-resolution experiment and improved rare class/annotation coverage are defensible areas for further optimization.

## Reproducible evidence

- `stage-05-optimization.json`: all targeted training counts, validation metrics, crop focus distributions, checkpoint hashes.
- `stage-05-inference-tuning.json`: all seven full-validation configurations, per-class metrics and diagnostics, both selection decisions.
- `stage-05-optimization-postflight.json`: all 18 integrity checks passed.
- `src/optimize_detector.py` and `src/tune_inference.py`: executable training and inference comparison logic.
- `models/stage-05-optimized/epoch-05.pt`: selected local checkpoint, kept outside Git.
