"""Train the selected SSDLite detector on every frozen training image per epoch."""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from benchmark_detectors import DetectionDataset, collate, create_model, digest, evaluate, read_rows, verify_partition


class TrainingDataset(DetectionDataset):
    """Apply train-only horizontal flips with consistent bounding-box geometry."""

    def __getitem__(self, index):
        image, target = super().__getitem__(index)
        if random.random() < 0.5:
            image = image.flip(-1)
            width = image.shape[-1]
            original = target['boxes'].clone()
            target['boxes'][:, 0] = width - original[:, 2]
            target['boxes'][:, 2] = width - original[:, 0]
        return image, target


def save_checkpoint(path, model, optimizer, epoch, label_ids, args):
    temporary = path.with_suffix('.tmp')
    torch.save({'architecture': 'ssdlite320', 'epoch': epoch, 'label_ids': label_ids,
                'input_resolution': getattr(args, 'input_size', 320),
                'model_state': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                'optimizer_state': optimizer.state_dict(), 'seed': args.seed}, temporary)
    temporary.replace(path)


def make_optimizer(model, args):
    backbone_ids = {id(parameter) for parameter in model.backbone.parameters()}
    backbone = [parameter for parameter in model.parameters() if id(parameter) in backbone_ids]
    heads = [parameter for parameter in model.parameters() if id(parameter) not in backbone_ids]
    return torch.optim.SGD([{'params': backbone, 'lr': args.backbone_lr}, {'params': heads, 'lr': args.head_lr}],
                           momentum=0.9, weight_decay=0.0005)


def train_epoch(model, train, optimizer, args, epoch, device):
    torch.manual_seed(args.seed + epoch)
    random.seed(args.seed + epoch)
    np.random.seed(args.seed + epoch)
    if device == 'mps':
        torch.mps.manual_seed(args.seed + epoch)
    model.train()
    for parameter in model.backbone.parameters():
        parameter.requires_grad = epoch > 1
    if epoch == 1:
        model.backbone.eval()
    loader = torch.utils.data.DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(args.seed + epoch), drop_last=False, num_workers=0)
    seen = Counter()
    losses = Counter()
    total_loss = 0.0
    last_index = 0
    start = time.monotonic()
    for batch_index, (images, targets) in enumerate(loader, 1):
        count = len(images)
        if count == 1:
            raise ValueError('Batch size leaves a one-image final batch; use a size with remainder other than 1.')
        for target in targets:
            seen[int(target['image_id'])] += 1
        images = [image.to(device) for image in images]
        targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
        optimizer.zero_grad(set_to_none=True)
        components = model(images, targets)
        loss = sum(components.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite training loss at epoch {epoch}, batch {batch_index}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * count
        losses.update({key: float(value.detach().cpu()) * count for key, value in components.items()})
        if sum(seen.values()) - last_index >= 200 or batch_index == len(loader):
            last_index = sum(seen.values())
            print(f'Epoch {epoch}: {last_index}/{len(train)} images, mean loss {total_loss / last_index:.4f}', flush=True)
    assert len(seen) == len(train) and all(value == 1 for value in seen.values()), 'Incomplete or duplicate epoch coverage'
    return {'epoch': epoch, 'phase': 'head_training' if epoch == 1 else 'backbone_fine_tuning',
            'images_seen': sum(seen.values()), 'unique_images_seen': len(seen), 'batches': len(loader),
            'mean_training_loss': total_loss / len(train), 'loss_components': {key: value / len(train) for key, value in losses.items()},
            'training_seconds': time.monotonic() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, required=True)
    parser.add_argument('--verification', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--pilot-results', type=Path, required=True)
    parser.add_argument('--pilot-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--head-lr', type=float, default=0.005)
    parser.add_argument('--backbone-lr', type=float, default=0.0005)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.hub.set_dir(str(args.pilot_checkpoint.parent / 'weights_cache'))
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Requested Metal device is unavailable')
    verification = json.loads(args.verification.read_text())
    for split in ('train', 'validation'):
        verify_partition(args.split_dir, verification, split)
    pilot = json.loads(args.pilot_results.read_text())
    assert pilot['pilot_winner_full_validation'] == 'ssdlite320'
    baseline = next(row for row in pilot['results'] if row['architecture'] == 'ssdlite320')
    assert digest(args.pilot_checkpoint) == baseline['checkpoint_sha256']
    train_images = read_rows(args.split_dir / 'train_images.csv')
    train_annotations = read_rows(args.split_dir / 'train_annotations.csv')
    val_images = read_rows(args.split_dir / 'validation_images.csv')
    val_annotations = read_rows(args.split_dir / 'validation_annotations.csv')
    assert len(train_images) == 3909 and len(train_annotations) == 12459
    assert len(val_images) == 840 and len(val_annotations) == 2715
    assert {row['leakage_group'] for row in train_images}.isdisjoint(row['leakage_group'] for row in val_images)
    assert args.batch_size >= 2 and len(train_images) % args.batch_size != 1
    initial = torch.load(args.pilot_checkpoint, map_location='cpu', weights_only=True)
    label_ids = initial['label_ids']
    assert {row['label'] for row in train_annotations} == set(label_ids) == {row['label'] for row in val_annotations}
    model = create_model('ssdlite320', len(label_ids) + 1)
    model.load_state_dict(initial['model_state'])
    model.score_thresh = 0.001
    model.detections_per_img = 100
    model.to(args.device)
    optimizer = make_optimizer(model, args)
    report = {'architecture': 'ssdlite320', 'initial_checkpoint_sha256': baseline['checkpoint_sha256'],
              'baseline_validation_map_50_95': baseline['map_50_95'], 'device': args.device, 'seed': args.seed,
              'batch_size': args.batch_size, 'head_lr': args.head_lr, 'backbone_lr': args.backbone_lr,
              'train_images': len(train_images), 'train_annotations': len(train_annotations),
              'validation_images': len(val_images), 'validation_annotations': len(val_annotations),
              'label_ids': label_ids, 'epochs_requested': args.epochs, 'epochs': [], 'best_epoch': None}
    best_score = -1.0
    start_epoch = 1
    if args.resume:
        previous = json.loads(args.report.read_text())
        for key in ('architecture', 'initial_checkpoint_sha256', 'seed', 'batch_size', 'head_lr', 'backbone_lr', 'label_ids'):
            if previous[key] != report[key]:
                raise ValueError(f'Resume configuration mismatch: {key}')
        report['epochs'] = previous['epochs']
        report['best_epoch'] = previous['best_epoch']
        report['best_checkpoint'] = previous['best_checkpoint']
        best_score = max(row['validation']['map_50_95'] for row in report['epochs'])
        start_epoch = len(report['epochs']) + 1
        last_path = args.output / f'epoch-{start_epoch - 1:02d}.pt'
        assert digest(last_path) == report['epochs'][-1]['checkpoint_sha256']
        checkpoint = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
    with ZipFile(args.images) as archive:
        train = TrainingDataset(archive, train_images, train_annotations, label_ids)
        validation = DetectionDataset(archive, val_images, val_annotations, label_ids)
        for epoch in range(start_epoch, args.epochs + 1):
            result = train_epoch(model, train, optimizer, args, epoch, args.device)
            print(f'Epoch {epoch} complete: evaluating 840 validation images', flush=True)
            result['validation'] = evaluate(model, validation, label_ids, args.device)
            path = args.output / f'epoch-{epoch:02d}.pt'
            save_checkpoint(path, model, optimizer, epoch, label_ids, args)
            result['checkpoint'] = path.name
            result['checkpoint_sha256'] = digest(path)
            report['epochs'].append(result)
            if result['validation']['map_50_95'] > best_score:
                best_score = result['validation']['map_50_95']
                report['best_epoch'] = epoch
                report['best_checkpoint'] = path.name
            args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            print(f'Epoch {epoch} validation mAP50-95: {best_score:.4f} best, current {result["validation"]["map_50_95"]:.4f}', flush=True)
    assert len(report['epochs']) == args.epochs
    print(f'Full dataset training completed. Best checkpoint: {report["best_checkpoint"]}', flush=True)


if __name__ == '__main__':
    main()
