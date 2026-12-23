# Stage 4 — Architecture review and decision rules

## Objective

Predict the class and precise rectangular location of road objects across the 11 supplied classes. The priorities are localization accuracy, rare-class coverage, reproducibility, and practical training/inference on the available computer.

## Candidate screening

The course requires a CNN-based object detector. A practical architecture screen considers representative families; enumerating every published architecture, backbone and configuration is infeasible. The short list uses a common pinned PyTorch/Torchvision training and COCO evaluation stack.

| Family | Architecture | Screening decision |
| --- | --- | --- |
| SSD / SSDLite | MobileNetV3-Large SSDLite320 | Train and evaluate; lightweight single-stage baseline |
| Faster R-CNN | MobileNetV3-Large 320 FPN | Train and evaluate; two-stage proposal and classification baseline |
| RetinaNet | ResNet50 FPN | Train and evaluate; focal-loss single-stage detector for foreground/background imbalance |
| FCOS | ResNet50 FPN | Train and evaluate; anchor-free dense detector |
| YOLO | YOLO11 family | Relevant fast, multiscale alternative; reviewed, deferred from this common-stack pilot because its independent trainer requires a harmonized initialization, configuration and evaluation protocol |
| EfficientDet | EfficientNet/BiFPN | Relevant efficiency alternative; reviewed, deferred from the common-stack pilot |
| DETR | Transformer-based detection | Reviewed; deferred because the assignment specifies a CNN architecture and the pilot focuses on conventional CNN detectors |

Primary references: [Torchvision detector listings](https://docs.pytorch.org/vision/stable/models.html), [SSDLite](https://docs.pytorch.org/vision/stable/models/ssdlite.html), [Faster R-CNN](https://docs.pytorch.org/vision/master/models/faster_rcnn), [RetinaNet](https://docs.pytorch.org/vision/main/models/retinanet.html), [YOLO11](https://docs.ultralytics.com/models/yolo11), [EfficientDet paper](https://arxiv.org/abs/1911.09070), [DETR paper](https://arxiv.org/abs/2005.12872). Published COCO results are external benchmark evidence, not accuracy on this course dataset.

## Sequential comparison method

1. Check the Stage 1 source hashes, Stage 2 reconciliation totals, and Stage 3 leakage checks and file fingerprints. Require every check to pass before loading training data.
2. Use the frozen training and validation partitions. Choose fixed seed, class-covered subsets of 96 images each, prioritized by independent image groups. Preserve the exact IDs and class frequencies for reproducibility. No test image or label is used for model selection.
3. Initialize candidate CNN backbones using the official ImageNet weights, freeze their backbone feature extractors, and configure class heads for the course labels. Keep the same seed, two epochs, batch size two, SGD learning rate 0.001, and original bounding boxes for every pilot. Candidate-specific feature-pyramid and head parameters remain trainable; the torchvision architectures retain their necessary resizing and model-specific loss functions.
4. Train each model and record its finite per-epoch training loss, parameter count, training time and saved checkpoint. Training losses use different definitions and are not comparable accuracy measurements across architectures.
5. Evaluate pilot predictions on the common validation subset using standard COCO bounding-box metrics. Re-evaluate each saved checkpoint on the entire 840-image validation partition with a common 0.001 score cutoff and at most 100 detections per image. Report mAP50–95, mAP50, recall at 100 detections, and per-class/size AP. Measure elapsed CPU inference time for context.
6. Rank the baseline by full-validation mAP50–95, then mAP50 and recall. Review small-object and rare-class metrics before choosing a full-training candidate. If accuracy is poor, retain the highest-ranked model for further experimentation rather than presenting the pilot as a production-ready detector.

## Environment and limitations

The benchmark ran in a local virtual environment using Python 3.13, PyTorch 2.9.1, Torchvision 0.24.1, Pillow 12.0.0, NumPy 2.3.5 and pycocotools 2.0.10. The execution session exposes two CPU threads and no available MPS GPU. The pilot budget is intentionally bounded; it cannot establish the global best architecture or replace full training and tuning. Only 96 of 3,909 training images were used; some rare classes have a single labeled instance in the pilot. A later full-data comparison may change the ranking.
