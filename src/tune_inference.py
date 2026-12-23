"""Tune overlap suppression and tiled inference using only frozen validation data."""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from pycocotools.cocoeval import COCOeval
from torchvision.ops import batched_nms, box_iou, nms

from benchmark_detectors import DetectionDataset, coco_ground_truth, create_model, digest, read_rows, set_ssdlite_resolution, verify_partition


CONFIGS = (
    ('full_nms_045', False, 0.45, None, 1.0),
    ('full_nms_035', False, 0.35, None, 1.0),
    ('full_cross_class_080', False, 0.45, 0.80, 1.0),
    ('tiled_nms_045', True, 0.45, None, 1.0),
    ('tiled_nms_035_cross_080', True, 0.35, 0.80, 1.0),
    ('tiled_nms_045_cross_080', True, 0.45, 0.80, 1.0),
    ('tiled_nms_045_cross_080_weighted', True, 0.45, 0.80, 0.8),
)
OPERATING_THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)


def get_views(image):
    _, height, width = image.shape
    tile_width, tile_height = math.ceil(width * 0.60), math.ceil(height * 0.60)
    views = [image]
    offsets = [(0, 0, width, height)]
    for top in (0, height - tile_height):
        for left in (0, width - tile_width):
            views.append(image[:, top:top + tile_height, left:left + tile_width])
            offsets.append((left, top, tile_width, tile_height))
    return views, offsets


def predict_views(model, image, device):
    views, offsets = get_views(image)
    _, height, width = image.shape
    predictions = model([view.to(device) for view in views])
    parts = []
    for index, (prediction, (left, top, tile_width, tile_height)) in enumerate(zip(predictions, offsets)):
        part = {key: value.cpu() for key, value in prediction.items()}
        boxes = part['boxes']
        # Internal tile edges can truncate objects; full-frame predictions preserve those objects.
        good = torch.ones(len(boxes), dtype=torch.bool)
        if left > 0:
            good &= boxes[:, 0] > 2
        if top > 0:
            good &= boxes[:, 1] > 2
        if left + tile_width < width:
            good &= boxes[:, 2] < tile_width - 2
        if top + tile_height < height:
            good &= boxes[:, 3] < tile_height - 2
        part = {key: value[good] for key, value in part.items()}
        part['boxes'] = part['boxes'] + torch.tensor([left, top, left, top])
        part['boxes'][:, (0, 2)] = part['boxes'][:, (0, 2)].clamp(0, width)
        part['boxes'][:, (1, 3)] = part['boxes'][:, (1, 3)].clamp(0, height)
        part['is_tile'] = torch.full((len(part['boxes']),), index > 0, dtype=torch.bool)
        parts.append(part)
    return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}


def suppress(raw, config):
    _, tiled, threshold, cross_threshold, tile_weight = config
    use = torch.ones_like(raw['is_tile']) if tiled else ~raw['is_tile']
    boxes, labels = raw['boxes'][use], raw['labels'][use]
    scores = raw['scores'][use].clone()
    scores[raw['is_tile'][use]] *= tile_weight
    keep = batched_nms(boxes, scores, labels, threshold)
    if cross_threshold is not None:
        keep = keep[nms(boxes[keep], scores[keep], cross_threshold)]
    keep = keep[:100]
    return {'boxes': boxes[keep], 'labels': labels[keep], 'scores': scores[keep]}


def accumulate_diagnostics(prediction, target, totals):
    active = prediction['scores'] >= 0.25
    boxes, labels = prediction['boxes'][active], prediction['labels'][active]
    overlaps = box_iou(boxes, boxes).triu(diagonal=1)
    same = labels[:, None] == labels[None, :]
    totals['same_class_overlap_pairs_075'] += int(((overlaps >= 0.75) & same).sum())
    totals['cross_class_overlap_pairs_075'] += int(((overlaps >= 0.75) & ~same).sum())
    ious = box_iou(boxes, target['boxes'])
    assigned = set()
    tp = 0
    for i, label in enumerate(labels):
        candidates = [(float(ious[i, j]), j) for j, true_label in enumerate(target['labels'])
                      if j not in assigned and int(label) == int(true_label) and ious[i, j] >= 0.5]
        if candidates:
            _, index = max(candidates)
            assigned.add(index)
            tp += 1
    totals['true_positive'] += tp
    totals['false_positive'] += len(boxes) - tp
    totals['false_negative'] += len(target['boxes']) - tp


def accumulate_operating_points(prediction, target, totals):
    """Greedy score-ordered matching once; each confidence threshold selects a prefix."""
    active = prediction['scores'] >= min(OPERATING_THRESHOLDS)
    boxes, labels, scores = (prediction[key][active] for key in ('boxes', 'labels', 'scores'))
    order = scores.argsort(descending=True)
    boxes, labels, scores = boxes[order], labels[order], scores[order]
    matches = box_iou(boxes, target['boxes'])
    assigned = set()
    hits = []
    for i, label in enumerate(labels):
        candidates = [(float(matches[i, j]), j) for j, true_label in enumerate(target['labels'])
                      if j not in assigned and int(label) == int(true_label) and matches[i, j] >= 0.5]
        if candidates:
            assigned.add(max(candidates)[1])
        hits.append(bool(candidates))
    for threshold in OPERATING_THRESHOLDS:
        kept = int((scores >= threshold).sum())
        tp = sum(hits[:kept])
        totals[threshold]['true_positive'] += tp
        totals[threshold]['false_positive'] += kept - tp
        totals[threshold]['false_negative'] += len(target['boxes']) - tp


def operating_point_scores(totals):
    rows = []
    for threshold in OPERATING_THRESHOLDS:
        counts = totals[threshold]
        tp, fp, fn = (counts[name] for name in ('true_positive', 'false_positive', 'false_negative'))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({'score_threshold': threshold, **counts, 'precision': precision, 'recall': recall, 'f1': f1})
    return rows


def evaluate_results(coco, detections, totals, label_ids, rare_classes):
    evaluator = COCOeval(coco, coco.loadRes(detections), 'bbox')
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval['precision'][:, :, :, 0, 2]
    per_class = {}
    for index, label in enumerate(label_ids):
        values = precision[:, :, index]
        per_class[label] = float(values[values >= 0].mean()) if (values >= 0).any() else None
    tp, fp, fn = (totals[name] for name in ('true_positive', 'false_positive', 'false_negative'))
    return {'map_50_95': float(evaluator.stats[0]), 'map_50': float(evaluator.stats[1]),
            'small_map': float(evaluator.stats[3]), 'medium_map': float(evaluator.stats[4]), 'large_map': float(evaluator.stats[5]),
            'mean_recall_100': float(evaluator.stats[8]), 'per_class_ap': per_class,
            'rare_class_macro_ap': float(np.mean([per_class[label] for label in rare_classes])),
            'diagnostics_at_score_025_iou_050': {**totals, 'precision': tp / (tp + fp) if tp + fp else 0.0,
                                                'recall': tp / (tp + fn) if tp + fn else 0.0}}


def summarize_selection(report):
    """Keep the maximum-AP choice and a separate overlap-sensitive operating choice."""
    for row in report['configurations']:
        diagnostics = row['diagnostics_at_score_025_iou_050']
        precision, recall = diagnostics['precision'], diagnostics['recall']
        diagnostics['f1'] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    maximum_ap = max(report['configurations'], key=lambda row: (row['map_50_95'], row['small_map'], row['rare_class_macro_ap']))
    balanced = max(report['configurations'], key=lambda row: (row['diagnostics_at_score_025_iou_050']['f1'], row['map_50_95']))
    report['selected_configuration'] = maximum_ap['name']
    report['balanced_configuration'] = balanced['name']
    report['balanced_selection_rule'] = 'Highest validation F1 at score 0.25 and IoU 0.50; mAP50–95 breaks ties.'
    operating = [(row, point) for row in report['configurations'] for point in row.get('operating_points_iou_050', [])]
    if operating:
        row, point = max(operating, key=lambda pair: (pair[1]['f1'], pair[0]['map_50_95']))
        report['best_operating_point'] = {'configuration': row['name'], **point}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', required=True, type=Path)
    parser.add_argument('--verification', required=True, type=Path)
    parser.add_argument('--images', required=True, type=Path)
    parser.add_argument('--initial-report', required=True, type=Path)
    parser.add_argument('--initial-models', required=True, type=Path)
    parser.add_argument('--optimization-report', required=True, type=Path)
    parser.add_argument('--optimized-models', required=True, type=Path)
    parser.add_argument('--weights-cache', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--prefer-optimized', action='store_true', help='Evaluate the best experimental checkpoint even if its ordinary full-frame mAP is lower')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.hub.set_dir(str(args.weights_cache))
    verification = json.loads(args.verification.read_text())
    verify_partition(args.split_dir, verification, 'validation')
    prior = json.loads(args.initial_report.read_text())
    optimized = json.loads(args.optimization_report.read_text())
    candidates = [(args.initial_models / prior['best_checkpoint'], next(row for row in prior['epochs'] if row['epoch'] == prior['best_epoch']))]
    if optimized['best_epoch'] is not None:
        candidates.append((args.optimized_models / optimized['best_checkpoint'], next(row for row in optimized['epochs'] if row['epoch'] == optimized['best_epoch'])))
    if args.prefer_optimized:
        experimental = max(optimized['epochs'], key=lambda row: row['validation']['map_50_95'])
        checkpoint_path, record = args.optimized_models / experimental['checkpoint'], experimental
    else:
        checkpoint_path, record = max(candidates, key=lambda pair: pair[1]['validation']['map_50_95'])
    assert digest(checkpoint_path) == record['checkpoint_sha256']
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    label_ids = checkpoint['label_ids']
    rare_classes = optimized['epochs'][0]['rare_classes']
    model = create_model('ssdlite320', len(label_ids) + 1)
    model.load_state_dict(checkpoint['model_state'])
    resolution = checkpoint.get('input_resolution', 320)
    set_ssdlite_resolution(model, resolution)
    model.score_thresh = 0.001
    model.nms_thresh = 0.65  # Preserve candidates for the downstream suppression comparisons.
    model.detections_per_img = 200
    model.to(args.device).eval()
    images = read_rows(args.split_dir / 'validation_images.csv')
    annotations = read_rows(args.split_dir / 'validation_annotations.csv')
    results = {config[0]: [] for config in CONFIGS}
    diagnostics = {config[0]: Counter() for config in CONFIGS}
    operating_diagnostics = {config[0]: {threshold: Counter() for threshold in OPERATING_THRESHOLDS} for config in CONFIGS}
    start = time.monotonic()
    with ZipFile(args.images) as archive, torch.inference_mode():
        validation = DetectionDataset(archive, images, annotations, label_ids)
        coco = coco_ground_truth(validation, label_ids)
        for index, (image, target) in enumerate(validation, 1):
            raw = predict_views(model, image, args.device)
            for config in CONFIGS:
                name = config[0]
                prediction = suppress(raw, config)
                accumulate_diagnostics(prediction, target, diagnostics[name])
                accumulate_operating_points(prediction, target, operating_diagnostics[name])
                for box, label, score in zip(prediction['boxes'], prediction['labels'], prediction['scores']):
                    x1, y1, x2, y2 = box.tolist()
                    results[name].append({'image_id': index, 'category_id': int(label), 'score': float(score),
                                          'bbox': [x1, y1, x2 - x1, y2 - y1]})
            if index % 100 == 0 or index == len(validation):
                print(f'Tiled inference: {index}/{len(validation)} validation images', flush=True)
    report = {'checkpoint': str(checkpoint_path), 'checkpoint_sha256': record['checkpoint_sha256'], 'input_resolution': resolution,
              'validation_images': len(images), 'validation_annotations': len(annotations), 'rare_classes': rare_classes,
              'raw_prediction_seconds': time.monotonic() - start, 'configurations': []}
    for config in CONFIGS:
        name, tiled, same, cross, weight = config
        metrics = evaluate_results(coco, results[name], diagnostics[name], label_ids, rare_classes)
        report['configurations'].append({'name': name, 'tiled': tiled, 'same_class_nms_iou': same,
                                         'cross_class_nms_iou': cross, 'tile_score_weight': weight,
                                         'operating_points_iou_050': operating_point_scores(operating_diagnostics[name]), **metrics})
        args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    summarize_selection(report)
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Highest-AP configuration: {report["selected_configuration"]}; balanced configuration: {report["balanced_configuration"]}', flush=True)


if __name__ == '__main__':
    main()
