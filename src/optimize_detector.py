"""Fine-tune using train-only rare-class and small-object crops plus every full image."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import torch

from benchmark_detectors import DetectionDataset, create_model, digest, evaluate, read_rows, set_ssdlite_resolution, verify_partition
from train_selected_detector import make_optimizer, save_checkpoint, train_epoch


def area_at_input(row, image):
    return ((float(row['xmax']) - float(row['xmin'])) * 320 / int(image['width'])
            * (float(row['ymax']) - float(row['ymin'])) * 320 / int(image['height']))


class TargetedTrainingDataset(DetectionDataset):
    def __init__(self, archive, images, annotations, labels, extras, seed):
        super().__init__(archive, images, annotations, labels)
        rng = random.Random(seed)
        by_id = {row['image_id']: index for index, row in enumerate(images)}
        frequencies = Counter(row['label'] for row in annotations)
        self.rare_classes = sorted(label for label, count in frequencies.items() if count < 250)
        rare = defaultdict(list)
        small = defaultdict(list)
        positions = Counter()
        for annotation in annotations:
            key = annotation['image_id']
            position = positions[key]
            positions[key] += 1
            index = by_id[key]
            candidate = (index, position)
            if annotation['label'] in self.rare_classes:
                rare[annotation['label']].append(candidate)
            if area_at_input(annotation, images[index]) < 32 ** 2:
                small[annotation['label']].append(candidate)
        self.extras = []
        self.focus_counts = Counter()
        for i in range(extras):
            kind, pool = ('rare_class', rare) if i % 2 == 0 else ('small_object', small)
            label = rng.choice(sorted(pool))
            candidate = rng.choice(pool[label])
            self.extras.append((kind, *candidate))
            self.focus_counts[f'{kind}:{label}'] += 1

    def __len__(self):
        return len(self.images) + len(self.extras)

    def __getitem__(self, index):
        if index < len(self.images):
            image, target = super().__getitem__(index)
        else:
            _, source_index, box_index = self.extras[index - len(self.images)]
            image, target = super().__getitem__(source_index)
            _, height, width = image.shape
            x1, y1, x2, y2 = target['boxes'][box_index].tolist()
            crop_width = min(width, max(int(width * 0.45), int((x2 - x1) * 1.5) + 2))
            crop_height = min(height, max(int(height * 0.45), int((y2 - y1) * 1.5) + 2))
            left = max(0, min(width - crop_width, int((x1 + x2 - crop_width) / 2)))
            top = max(0, min(height - crop_height, int((y1 + y2 - crop_height) / 2)))
            image = image[:, top:top + crop_height, left:left + crop_width]
            boxes = target['boxes'].clone()
            boxes[:, (0, 2)] = (boxes[:, (0, 2)] - left).clamp(0, crop_width)
            boxes[:, (1, 3)] = (boxes[:, (1, 3)] - top).clamp(0, crop_height)
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            assert bool(valid[box_index]), 'Focus object missing from crop'
            target['boxes'] = boxes[valid]
            target['labels'] = target['labels'][valid]
        if random.random() < 0.5:
            image = image.flip(-1)
            width = image.shape[-1]
            original = target['boxes'].clone()
            target['boxes'][:, 0] = width - original[:, 2]
            target['boxes'][:, 2] = width - original[:, 0]
        target['image_id'] = torch.tensor(index + 1)
        return image, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', required=True, type=Path)
    parser.add_argument('--verification', required=True, type=Path)
    parser.add_argument('--images', required=True, type=Path)
    parser.add_argument('--initial-report', required=True, type=Path)
    parser.add_argument('--initial-models', required=True, type=Path)
    parser.add_argument('--weights-cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--extras', type=int, default=1200)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--head-lr', type=float, default=0.003)
    parser.add_argument('--backbone-lr', type=float, default=0.0005)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('mps', 'cpu'), default='cpu')
    parser.add_argument('--input-size', type=int, default=320)
    parser.add_argument('--resolution-control', action='store_true', help='Evaluate the starting checkpoint at the new input size before updating weights')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.hub.set_dir(str(args.weights_cache))
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Metal device unavailable')
    args.output.mkdir(parents=True, exist_ok=True)
    verification = json.loads(args.verification.read_text())
    for split in ('train', 'validation'):
        verify_partition(args.split_dir, verification, split)
    prior = json.loads(args.initial_report.read_text())
    best_prior = next(row for row in prior['epochs'] if row['epoch'] == prior['best_epoch'])
    checkpoint_path = args.initial_models / prior['best_checkpoint']
    assert digest(checkpoint_path) == best_prior['checkpoint_sha256']
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    label_ids = checkpoint['label_ids']
    train_images = read_rows(args.split_dir / 'train_images.csv')
    train_annotations = read_rows(args.split_dir / 'train_annotations.csv')
    val_images = read_rows(args.split_dir / 'validation_images.csv')
    val_annotations = read_rows(args.split_dir / 'validation_annotations.csv')
    assert len(train_images) == 3909 and len(val_images) == 840
    assert {row['leakage_group'] for row in train_images}.isdisjoint(row['leakage_group'] for row in val_images)
    assert (len(train_images) + args.extras) % args.batch_size != 1
    model = create_model('ssdlite320', len(label_ids) + 1)
    model.load_state_dict(checkpoint['model_state'])
    set_ssdlite_resolution(model, args.input_size)
    model.score_thresh = 0.001
    model.detections_per_img = 100
    model.to(args.device)
    optimizer = make_optimizer(model, args)
    report = {'architecture': 'ssdlite320', 'source_checkpoint_sha256': best_prior['checkpoint_sha256'],
              'baseline_validation': best_prior['validation'], 'seed': args.seed, 'device': args.device,
              'head_lr': args.head_lr, 'backbone_lr': args.backbone_lr, 'batch_size': args.batch_size, 'input_resolution': args.input_size,
              'train_images': len(train_images), 'validation_images': len(val_images),
              'extra_train_crops_per_epoch': args.extras, 'rare_class_threshold': 250,
              'small_object_area_at_320_threshold': 1024, 'epochs': [], 'best_epoch': None}
    best_score = best_prior['validation']['map_50_95']
    experiment_score = -1.0
    start_epoch = max(row['epoch'] for row in prior['epochs']) + 1
    with ZipFile(args.images) as archive:
        validation = DetectionDataset(archive, val_images, val_annotations, label_ids)
        if args.resolution_control:
            print(f'Evaluating unmodified starting checkpoint at {args.input_size}x{args.input_size} before training', flush=True)
            report['resolution_control_validation'] = evaluate(model, validation, label_ids, args.device)
            args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        for epoch in range(start_epoch, start_epoch + args.epochs):
            train = TargetedTrainingDataset(archive, train_images, train_annotations, label_ids, args.extras, args.seed + epoch)
            result = train_epoch(model, train, optimizer, args, epoch, args.device)
            result.update({'original_images_seen': len(train_images), 'targeted_crops_seen': args.extras,
                           'crop_focus_counts': dict(train.focus_counts), 'rare_classes': train.rare_classes})
            assert result['unique_images_seen'] == len(train_images) + args.extras
            print(f'Epoch {epoch}: evaluating all {len(validation)} validation images', flush=True)
            result['validation'] = evaluate(model, validation, label_ids, args.device)
            path = args.output / f'epoch-{epoch:02d}.pt'
            save_checkpoint(path, model, optimizer, epoch, label_ids, args)
            result['checkpoint'] = path.name
            result['checkpoint_sha256'] = digest(path)
            report['epochs'].append(result)
            if result['validation']['map_50_95'] > experiment_score:
                experiment_score = result['validation']['map_50_95']
                report['best_experiment_epoch'] = epoch
                report['best_experiment_checkpoint'] = path.name
            if result['validation']['map_50_95'] > best_score:
                best_score = result['validation']['map_50_95']
                report['best_epoch'] = epoch
                report['best_checkpoint'] = path.name
            args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            print(f'Epoch {epoch}: mAP50-95={result["validation"]["map_50_95"]:.4f}; best={best_score:.4f}', flush=True)
    print(f'Optimization completed. Selected epoch: {report["best_epoch"]}', flush=True)


if __name__ == '__main__':
    main()
