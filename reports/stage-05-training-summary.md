# Stage 5 — Full-data training and validation

## Objective

Fine-tune the selected SSDLite320 MobileNetV3-Large detector on the complete 3,909-image frozen training partition and capture reproducible validation evidence. The initial full-data training run comprises three epochs with an identical validation protocol after each epoch.

## Sequential execution

1. Verify Stage 1–3 sources, record counts, quarantine, leakage results and all six split file hashes. All 18 checks passed.
2. Verify the Stage 4 selected SSDLite checkpoint SHA-256 and its 11-class label mapping. Load the trained pilot weights. Use 3,909 training images and 12,459 matching box annotations.
3. Configure PyTorch 2.9.1 and Torchvision 0.24.1 with the Mac Metal GPU and seed 42. Set batch size eight, SGD momentum 0.9, weight decay 0.0005, head learning rate 0.005, backbone learning rate 0.0005, and maximum gradient norm 10. Train-only random horizontal flips transform both images and box coordinates consistently. Validation receives no augmentation.
4. Epoch 1 trains the detection head with frozen backbone parameters. Every image is processed once; the final batch contains five images. Check the full 840-image validation partition, record the metrics, and save a hashed checkpoint.
5. Epochs 2 and 3 unfreeze the backbone and fine-tune feature extraction at one-tenth of the head learning rate. Observe exactly 3,909 unique image IDs each epoch and validate on all 840 held-out validation images. A checkpoint is saved for each completed epoch.
6. Select the checkpoint with the highest validation mAP50–95. Verify checkpoint SHA-256 values independently and rerun the 18 data integrity checks. All pass. No test image or label enters training or evaluation.
7. Draw six deterministic validation examples from six distinct image groups at a 0.25 prediction confidence cutoff. Compare the green ground-truth boxes with amber predictions. The examples show correct detections on some nearby vehicles, overlapping duplicate detections, missed small vehicles and vehicle-class disagreements. Their IDs and counts are recorded in `stage-05-visual-review.json`.

## Verified training results

Metrics are COCO validation percentages. The pilot was evaluated on the same 840-image validation partition under the same 0.001 score cutoff and 100 maximum detections per image.

| Checkpoint | Unique training images in epoch | Mean training loss | mAP50–95 | mAP50 | Average recall at 100 detections | Small-object AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 4 pilot | 96 | 10.6898 | 0.1579% | 0.6394% | 1.8791% | 0.0000% |
| Epoch 1 | 3,909 | 6.4507 | 2.3833% | 6.7543% | 7.7037% | 0.6473% |
| Epoch 2 | 3,909 | 4.6879 | 5.1570% | 11.3920% | 12.2471% | 0.9232% |
| Epoch 3 | 3,909 | 3.9640 | 7.7683% | 15.7139% | 15.7917% | 1.0350% |

The three complete epochs account for 11,727 training-image exposures and 37,377 annotation exposures. Each epoch has 489 batches. Mean training loss decreased 38.55% from epoch 1 to epoch 3. Validation mAP50–95 improved by 7.61 percentage points relative to the Stage 4 pilot. Best checkpoint: `models/stage-05/epoch-03.pt`.

## Class-level results at epoch 3

| Class | AP50–95 |
| --- | ---: |
| Articulated truck | 6.25% |
| Bicycle | 0.00% |
| Bus | 23.62% |
| Car | 15.36% |
| Motorcycle | 0.00% |
| Motorized vehicle | 0.15% |
| Non-motorized vehicle | 7.91% |
| Pedestrian | 0.00% |
| Pickup truck | 28.58% |
| Single-unit truck | 0.59% |
| Work van | 2.99% |

The model has learned vehicle localization and classification above its initial baseline. Absolute accuracy remains insufficient for a reliable autonomous driving detector. Smaller objects and rare classes require further attention; their poor AP is observable even though all classes were present in training. Additional tuning should evaluate class-aware sampling and input resolution, and compare results on validation. Reserve the final test set until the selected model is genuinely ready for evaluation.

## Evidence

- `stage-05-preflight.json`: the 18 preflight checks; the independent post-training run produced identical results.
- `stage-05-training.json`: training configuration, epoch coverage, loss components, full-validation metrics, per-class AP, timing and model checkpoint fingerprints.
- `stage-05-visual-review.json`: reproducible validation sample IDs and prediction counts.
- `src/train_selected_detector.py`: complete GPU/CPU-capable training and checkpoint-resume code.
- `src/review_validation_predictions.py`: validation visualization code.

Original course data, image and annotation manifests, model checkpoints, and the local validation contact sheet are kept locally and excluded from Git. The tracked source code and aggregate evidence document the work without publishing course images or accident records.
