"""Compare CNN detectors on identical, class-covered train/validation subsets."""

import argparse
import csv
import hashlib
import io
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torchvision as tv
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ARCHITECTURES = ('ssdlite320', 'fasterrcnn_mobile320', 'retinanet_resnet50', 'fcos_resnet50')


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_partition(split_dir, verification, split):
    for kind in ('images', 'annotations'):
        path = split_dir / f'{split}_{kind}.csv'
        assert digest(path) == verification['split_file_fingerprints'][split][f'{kind}_sha256'], path


def choose_subset(images, annotations, limit, seed):
    """Select coverage for every class, then sample independent groups first."""
    rng = random.Random(seed)
    images = sorted(images, key=lambda row: row['image_id'])
    rng.shuffle(images)
    labels = defaultdict(set)
    for row in annotations:
        labels[row['image_id']].add(row['label'])
    class_frequency = Counter(label for names in labels.values() for label in names)
    selected, selected_ids, used_groups = [], set(), set()
    # All classes must be represented; rare classes are selected first.
    for label in sorted(class_frequency, key=lambda name: (class_frequency[name], name)):
        if any(label in labels[row['image_id']] for row in selected):
            continue
        candidates = [row for row in images if label in labels[row['image_id']] and row['image_id'] not in selected_ids]
        row = next((row for row in candidates if row['leakage_group'] not in used_groups), candidates[0])
        selected.append(row)
        selected_ids.add(row['image_id'])
        used_groups.add(row['leakage_group'])
    if limit < len(selected):
        raise ValueError('Subset limit too small to cover all classes')
    for prefer_new_group in (True, False):
        for row in images:
            if len(selected) == min(limit, len(images)):
                break
            if row['image_id'] in selected_ids or (prefer_new_group and row['leakage_group'] in used_groups):
                continue
            selected.append(row)
            selected_ids.add(row['image_id'])
            used_groups.add(row['leakage_group'])
    return selected, [row for row in annotations if row['image_id'] in selected_ids]


class DetectionDataset(torch.utils.data.Dataset):
    def __init__(self, archive, images, annotations, label_ids):
        self.archive = archive
        self.images = images
        self.annotations = defaultdict(list)
        for row in annotations:
            self.annotations[row['image_id']].append(row)
        self.label_ids = label_ids

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        row = self.images[index]
        with Image.open(io.BytesIO(self.archive.read(row['archive_member']))) as source:
            image = tv.transforms.functional.to_tensor(source.convert('RGB'))
        records = self.annotations[row['image_id']]
        boxes = torch.tensor([[float(record[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax')] for record in records], dtype=torch.float32)
        labels = torch.tensor([self.label_ids[record['label']] for record in records], dtype=torch.int64)
        return image, {'boxes': boxes, 'labels': labels, 'image_id': torch.tensor(index + 1)}


def create_model(name, classes):
    detection = tv.models.detection
    if name == 'ssdlite320':
        return detection.ssdlite320_mobilenet_v3_large(weights=None, num_classes=classes,
            weights_backbone=tv.models.MobileNet_V3_Large_Weights.DEFAULT, trainable_backbone_layers=0)
    if name == 'fasterrcnn_mobile320':
        return detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, num_classes=classes,
            weights_backbone=tv.models.MobileNet_V3_Large_Weights.DEFAULT, trainable_backbone_layers=0,
            box_detections_per_img=100)
    if name == 'retinanet_resnet50':
        return detection.retinanet_resnet50_fpn(weights=None, num_classes=classes,
            weights_backbone=tv.models.ResNet50_Weights.DEFAULT, trainable_backbone_layers=0,
            min_size=320, max_size=512, detections_per_img=100)
    if name == 'fcos_resnet50':
        return detection.fcos_resnet50_fpn(weights=None, num_classes=classes,
            weights_backbone=tv.models.ResNet50_Weights.DEFAULT, trainable_backbone_layers=0,
            min_size=320, max_size=512, detections_per_img=100)
    raise ValueError(name)


def set_ssdlite_resolution(model, size):
    """Change the fixed square detector input while preserving its learned parameters."""
    if size < 320 or size % 32:
        raise ValueError('SSDLite input size must be at least 320 and divisible by 32')
    model.transform.fixed_size = (size, size)
    model.transform.min_size = (size,)
    model.transform.max_size = size
    return model


def collate(batch):
    return tuple(zip(*batch))


def coco_ground_truth(dataset, label_ids):
    coco = COCO()
    images, annotations = [], []
    for index, row in enumerate(dataset.images, 1):
        images.append({'id': index, 'width': int(row['width']), 'height': int(row['height'])})
        for box in dataset.annotations[row['image_id']]:
            x1, y1, x2, y2 = (float(box[key]) for key in ('xmin', 'ymin', 'xmax', 'ymax'))
            annotations.append({'id': len(annotations) + 1, 'image_id': index, 'category_id': label_ids[box['label']],
                                'bbox': [x1, y1, x2 - x1, y2 - y1], 'area': (x2 - x1) * (y2 - y1), 'iscrowd': 0})
    coco.dataset = {'info': {}, 'images': images, 'annotations': annotations,
                    'categories': [{'id': index, 'name': label} for label, index in label_ids.items()]}
    coco.createIndex()
    return coco


def evaluate(model, dataset, label_ids, device='cpu'):
    model.eval()
    results = []
    start = time.monotonic()
    allowed_labels = set(label_ids.values())
    with torch.inference_mode():
        for index, (image, target) in enumerate(dataset, 1):
            prediction = {key: value.cpu() for key, value in model([image.to(device)])[0].items()}
            for box, label, score in zip(prediction['boxes'], prediction['labels'], prediction['scores']):
                x1, y1, x2, y2 = box.tolist()
                if int(label) in allowed_labels:
                    results.append({'image_id': int(target['image_id']), 'category_id': int(label),
                                    'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': float(score)})
            if index % 200 == 0:
                print(f'Validation: {index}/{len(dataset)} images', flush=True)
    inference_seconds = time.monotonic() - start
    if not results:
        return {'map_50_95': 0.0, 'map_50': 0.0, 'mean_recall_100': 0.0,
                'predictions': 0, 'inference_seconds': inference_seconds}
    truth = coco_ground_truth(dataset, label_ids)
    evaluator = COCOeval(truth, truth.loadRes(results), 'bbox')
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval['precision'][:, :, :, 0, 2]
    per_class = {}
    for index, label in enumerate(label_ids):
        values = precision[:, :, index]
        per_class[label] = float(values[values >= 0].mean()) if (values >= 0).any() else None
    return {'map_50_95': float(evaluator.stats[0]), 'map_50': float(evaluator.stats[1]),
            'map_small': float(evaluator.stats[3]), 'map_medium': float(evaluator.stats[4]), 'map_large': float(evaluator.stats[5]),
            'mean_recall_100': float(evaluator.stats[8]), 'per_class_ap': per_class,
            'predictions': len(results), 'inference_seconds': inference_seconds}


def train_candidate(name, train, validation, label_ids, args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = create_model(name, len(label_ids) + 1)
    optimizer = torch.optim.SGD([param for param in model.parameters() if param.requires_grad], lr=args.lr, momentum=0.9, weight_decay=0.0005)
    loader = torch.utils.data.DataLoader(train, batch_size=2, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(args.seed), drop_last=True, num_workers=0)
    losses = []
    start = time.monotonic()
    for epoch in range(args.epochs):
        model.train()
        running = []
        for images, targets in loader:
            optimizer.zero_grad()
            loss = sum(model(list(images), list(targets)).values())
            if not torch.isfinite(loss):
                raise RuntimeError(f'{name}: non-finite training loss')
            loss.backward()
            optimizer.step()
            running.append(float(loss.detach()))
        losses.append(float(np.mean(running)))
        print(f'{name} epoch {epoch + 1}: mean loss={losses[-1]:.4f}', flush=True)
    train_seconds = time.monotonic() - start
    metrics = evaluate(model, validation, label_ids)
    path = args.output / f'{name}.pt'
    torch.save({'architecture': name, 'label_ids': label_ids, 'model_state': model.state_dict(), 'seed': args.seed}, path)
    return {'architecture': name, 'epochs': args.epochs, 'mean_losses': losses, 'training_seconds': train_seconds,
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'total_parameters': sum(p.numel() for p in model.parameters()), 'checkpoint_bytes': path.stat().st_size,
            **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, required=True)
    parser.add_argument('--verification', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--train-limit', type=int, default=96)
    parser.add_argument('--validation-limit', type=int, default=96)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--architectures', nargs='+', choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument('--resume', action='store_true', help='Append missing architectures to an identical pilot configuration')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(args.output / 'weights_cache'))
    torch.set_num_threads(2)
    verification = json.loads(args.verification.read_text())
    for split in ('train', 'validation'):
        verify_partition(args.split_dir, verification, split)
    train_images, train_annotations = choose_subset(read_rows(args.split_dir / 'train_images.csv'), read_rows(args.split_dir / 'train_annotations.csv'), args.train_limit, args.seed)
    val_images, val_annotations = choose_subset(read_rows(args.split_dir / 'validation_images.csv'), read_rows(args.split_dir / 'validation_annotations.csv'), args.validation_limit, args.seed)
    label_ids = {label: index for index, label in enumerate(sorted({row['label'] for row in train_annotations}), 1)}
    assert {row['label'] for row in val_annotations} == set(label_ids)
    assert not {row['leakage_group'] for row in train_images}.intersection(row['leakage_group'] for row in val_images)
    report = {'seed': args.seed, 'device': 'cpu', 'torch_version': torch.__version__, 'torchvision_version': tv.__version__,
              'train_ids': [row['image_id'] for row in train_images], 'validation_ids': [row['image_id'] for row in val_images],
              'train_class_counts': dict(Counter(row['label'] for row in train_annotations)),
              'validation_class_counts': dict(Counter(row['label'] for row in val_annotations)), 'label_ids': label_ids,
              'learning_rate': args.lr, 'batch_size': 2, 'results': []}
    if args.resume:
        previous = json.loads(args.report.read_text())
        for key, value in report.items():
            if key != 'results' and previous.get(key) != value:
                raise ValueError(f'Cannot resume: differing pilot configuration for {key}')
        if any(result['epochs'] != args.epochs for result in previous['results']):
            raise ValueError('Cannot resume with a different epoch budget')
        report['results'] = previous['results']
    with ZipFile(args.images) as archive:
        train = DetectionDataset(archive, train_images, train_annotations, label_ids)
        validation = DetectionDataset(archive, val_images, val_annotations, label_ids)
        for architecture in args.architectures:
            if any(result['architecture'] == architecture for result in report['results']):
                continue
            report['results'].append(train_candidate(architecture, train, validation, label_ids, args))
            args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    winner = max(report['results'], key=lambda item: (item['map_50_95'], item['map_50'], item['mean_recall_100']))
    report['pilot_winner'] = winner['architecture']
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Pilot winner on validation subset: {winner["architecture"]}', flush=True)


if __name__ == '__main__':
    main()
