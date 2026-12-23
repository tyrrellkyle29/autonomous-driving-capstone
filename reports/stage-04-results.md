# Stage 4 — Baseline comparison results

## Decision

Select MobileNetV3-Large SSDLite320 as the provisional starting architecture for further full-dataset training. On the common pilot budget, its checkpoint achieved the highest full-validation mAP50–95 and the shortest CPU inference time. None of the four pilot detectors meets a useful accuracy standard, and this result is not a final architecture ranking after convergence.

## Data verification before and after training

All 18 preflight checks passed both before and after the experiment. The original image ZIP, labels CSV, and Tesla CSV matched their Stage 1 SHA-256 fingerprints. Stage 2 reconciliation balances 351,549 annotation rows and 110,000 image IDs, including missing-image exclusions and 36 quarantined image records. The 5,590 retained images and 17,862 retained annotations match Stage 3. All six partition files matched their frozen fingerprints. The test images and labels did not enter training or validation metrics.

## Training budget and results

Each candidate used the same 96 training IDs, 96 pilot-validation IDs, two epochs, batch size two, SGD learning rate 0.001, seed 42 and pretrained ImageNet feature extractor. An independent full-validation pass then assessed every saved checkpoint on all 840 validation images and 2,715 annotations. Prediction score cutoff 0.001; detections per image capped at 100. mAP and recall below are percentages, not conventional image classification accuracy.

| Architecture | mAP50–95 | mAP50 | Average recall at 100 | CPU inference ms/image | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| SSDLite320 | 0.1579% | 0.6394% | 1.8791% | 63.29 | 3,876,080 |
| Faster R-CNN Mobile320 | 0.0245% | 0.1024% | 1.0639% | 86.16 | 18,981,479 |
| RetinaNet ResNet50 | 0.0121% | 0.0618% | 0.5368% | 159.21 | 32,376,144 |
| FCOS ResNet50 | 0.0000% | 0.0000% | 0.0000% | 168.08 | 32,087,505 |

Training losses decreased for all four models under the pilot budget, but losses have architecture-specific meanings. SSDLite decreased from 14.5417 to 10.6898; Faster R-CNN from 1.1836 to 0.7314; RetinaNet from 1.9016 to 1.8301; FCOS from 2.4910 to 2.2647. These improvements confirm finite optimizer updates but do not imply sufficient detection accuracy.

## Why accuracy remains low

Only 96 of 3,909 training images were used in the pilot, with very few instances of several rare classes. The detector-specific classification and localization heads began untrained. Frozen feature extractors and a two-epoch budget limit adaptation. SSDLite reported zero small-object AP and zero AP in several classes. Full dataset training, resolution and class-balance testing, and comparison against an appropriately tuned alternative are needed before committing to the final architecture. The frozen test partition remains reserved until model selection and tuning are finished.

## Evidence and reproducibility

- `stage-04-preflight.json`: verified data lineage and split hashes.
- `stage-04-pilot.json`: candidate configurations, exact IDs, class support, training loss, parameters, initial metrics and training duration.
- `stage-04-full-validation.json`: common full-validation metrics, per-class and per-size AP, checkpoint SHA-256 fingerprints and ranking.
- `stage-04-architecture-review.md`: candidate family screening, primary sources and selection criteria.
- `src/benchmark_detectors.py` and `src/evaluate_pilot.py`: runnable Python training and evaluation entry points. PyCharm can use the project-local `.venv` interpreter.
- Local model directory `models/stage-04/`: the four actual trained checkpoints and pretrained backbones, excluded from Git because of their size. The selected checkpoint is `ssdlite320.pt`.

Stage 4 completes the reproducible initial architecture and baseline experiment. A final architecture decision and useful model accuracy remain gated on the full training and tuning milestone.
