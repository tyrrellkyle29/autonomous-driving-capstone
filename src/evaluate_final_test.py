"""Evaluate the frozen detector once on the held-out test partition."""

import argparse
import io
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

from benchmark_detectors import DetectionDataset, coco_ground_truth, create_model, digest, read_rows, set_ssdlite_resolution, verify_partition
from review_validation_predictions import panel
from tune_inference import predict_views, suppress


def summarize_counts(counts):
    tp, fp, fn = (counts[key] for key in ('true_positive', 'false_positive', 'false_negative'))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'true_positive': tp, 'false_positive': fp, 'false_negative': fn,
            'precision': precision, 'recall': recall, 'f1': f1}


def match_image(prediction, target, threshold, counts, overlap_counts):
    """Score-ordered class-aware matching, with each truth object matched at most once."""
    active = prediction['scores'] >= threshold
    boxes, labels, scores = (prediction[key][active] for key in ('boxes', 'labels', 'scores'))
    order = scores.argsort(descending=True)
    boxes, labels, scores = boxes[order], labels[order], scores[order]
    overlaps = box_iou(boxes, boxes).triu(diagonal=1)
    same = labels[:, None] == labels[None, :]
    overlap_counts['same_class_overlap_pairs_iou_075'] += int(((overlaps >= 0.75) & same).sum())
    overlap_counts['cross_class_overlap_pairs_iou_075'] += int(((overlaps >= 0.75) & ~same).sum())
    ious = box_iou(boxes, target['boxes'])
    assigned = set()
    for index, label in enumerate(labels):
        category = int(label)
        candidates = [(float(ious[index, j]), j) for j, true_label in enumerate(target['labels'])
                      if j not in assigned and category == int(true_label) and ious[index, j] >= 0.5]
        if candidates:
            assigned.add(max(candidates)[1])
            counts[category]['true_positive'] += 1
        else:
            counts[category]['false_positive'] += 1
    for index, label in enumerate(target['labels']):
        if index not in assigned:
            counts[int(label)]['false_negative'] += 1


def sample_ids(images):
    ordered = sorted(images, key=lambda row: row['image_id'])
    random.Random(42).shuffle(ordered)
    selected, groups = [], set()
    for row in ordered:
        if row['leakage_group'] not in groups:
            selected.append(row['image_id'])
            groups.add(row['leakage_group'])
        if len(selected) == 6:
            break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    args = parser.parse_args()
    root = args.root
    reports, split_dir = root / 'reports', root / 'data' / 'stage-03'
    report_path = reports / 'stage-06-test-results.json'
    if report_path.exists():
        raise RuntimeError(f'Final test report already exists: {report_path}. Do not repeat model selection on test data.')
    selection_path = reports / 'stage-05-final-selection.json'
    frozen = json.loads(selection_path.read_text())
    verification = json.loads((reports / 'stage-03-verification.json').read_text())
    assert frozen['training_epochs_completed'] == 7 and not frozen['test_evaluated']
    assert frozen['test_fingerprints'] == verification['split_file_fingerprints']['test']
    verify_partition(split_dir, verification, 'test')
    checkpoint_path = root / frozen['selected_checkpoint']
    assert digest(checkpoint_path) == frozen['checkpoint_sha256']
    torch.set_num_threads(2)
    torch.hub.set_dir(str(root / 'models' / 'stage-04' / 'weights_cache'))
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    label_ids = checkpoint['label_ids']
    inverse = {value: key for key, value in label_ids.items()}
    model = create_model('ssdlite320', len(label_ids) + 1)
    model.load_state_dict(checkpoint['model_state'])
    set_ssdlite_resolution(model, frozen['input_resolution'])
    model.score_thresh = 0.001
    model.nms_thresh = 0.65
    model.detections_per_img = 200
    model.to(args.device).eval()
    config = (frozen['inference_configuration'], frozen['tiled'], frozen['same_class_nms_iou'],
              frozen['cross_class_nms_iou'], frozen['tile_score_weight'])
    threshold = frozen['score_threshold']
    images = read_rows(split_dir / 'test_images.csv')
    annotations = read_rows(split_dir / 'test_annotations.csv')
    assert len(images) == 841 and len(annotations) == 2688
    assert {row['label'] for row in annotations} == set(label_ids)
    selected = sample_ids(images)
    sample_positions = {key: index for index, key in enumerate(selected)}
    sheet = Image.new('RGB', (960, 342 * len(selected)), 'white')
    counts = defaultdict(Counter)
    overlaps = Counter()
    detections = []
    sample_results = []
    start = time.monotonic()
    with ZipFile(args.images) as archive, torch.inference_mode():
        test = DetectionDataset(archive, images, annotations, label_ids)
        coco = coco_ground_truth(test, label_ids)
        for index, (image, target) in enumerate(test, 1):
            prediction = suppress(predict_views(model, image, args.device), config)
            match_image(prediction, target, threshold, counts, overlaps)
            for box, label, score in zip(prediction['boxes'], prediction['labels'], prediction['scores']):
                x1, y1, x2, y2 = box.tolist()
                detections.append({'image_id': index, 'category_id': int(label), 'score': float(score),
                                   'bbox': [x1, y1, x2 - x1, y2 - y1]})
            row = images[index - 1]
            key = row['image_id']
            if key in sample_positions:
                with Image.open(io.BytesIO(archive.read(row['archive_member']))) as source:
                    rgb = source.convert('RGB')
                truth = [(box.tolist(), inverse[int(label)]) for box, label in zip(target['boxes'], target['labels'])]
                predicted = [(box.tolist(), f'{inverse[int(label)]} {float(score):.2f}') for box, label, score in
                             zip(prediction['boxes'], prediction['labels'], prediction['scores']) if float(score) >= threshold]
                y = sample_positions[key] * 342
                panel(sheet, rgb, truth, f'{key} | ground truth ({len(truth)})', 0, y, '#21f65d')
                panel(sheet, rgb, predicted, f'{key} | predictions ({len(predicted)})', 480, y, '#ffb429')
                sample_results.append({'image_id': key, 'ground_truth_count': len(truth), 'prediction_count': len(predicted)})
            if index % 100 == 0 or index == len(test):
                print(f'Final held-out inference: {index}/{len(test)} images', flush=True)
    elapsed = time.monotonic() - start
    evaluator = COCOeval(coco, coco.loadRes(detections), 'bbox')
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    class_precision = evaluator.eval['precision'][:, :, :, 0, 2]
    per_class = {}
    overall_counts = Counter()
    for index, label in enumerate(label_ids):
        category = label_ids[label]
        values = class_precision[:, :, index]
        per_class[label] = {**summarize_counts(counts[category]), 'ap_50_95': float(values[values >= 0].mean()),
                            'ground_truth_support': counts[category]['true_positive'] + counts[category]['false_negative']}
        overall_counts.update(counts[category])
    assert overall_counts['true_positive'] + overall_counts['false_negative'] == len(annotations)
    evidence = root / 'data' / 'stage-06'
    evidence.mkdir(parents=True, exist_ok=True)
    sheet.save(evidence / 'test-inference-review.jpg', quality=92)
    report = {'test_evaluated': True, 'selection_sha256': digest(selection_path), 'checkpoint': frozen['selected_checkpoint'],
              'checkpoint_sha256': frozen['checkpoint_sha256'], 'input_resolution': frozen['input_resolution'],
              'inference_configuration': frozen['inference_configuration'], 'score_threshold': threshold,
              'matching_iou': 0.5, 'test_images': len(images), 'test_annotations': len(annotations),
              'test_fingerprints': frozen['test_fingerprints'], 'device': args.device,
              'full_test_operating_point': {**summarize_counts(overall_counts), **overlaps},
              'coco_metrics': {'map_50_95': float(evaluator.stats[0]), 'map_50': float(evaluator.stats[1]),
                               'map_75': float(evaluator.stats[2]), 'small_ap': float(evaluator.stats[3]),
                               'medium_ap': float(evaluator.stats[4]), 'large_ap': float(evaluator.stats[5]),
                               'average_recall_100': float(evaluator.stats[8])},
              'per_class': per_class, 'inference_seconds': elapsed, 'fixed_sample_seed': 42, 'sample_results': sample_results,
              'validation_comparison': frozen['validation_operating_point']}
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Final test report saved: {report_path}', flush=True)


if __name__ == '__main__':
    main()
