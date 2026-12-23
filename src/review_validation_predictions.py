"""Render a fixed, reproducible validation sample with truth and predictions side by side."""

import argparse
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image, ImageDraw

from benchmark_detectors import DetectionDataset, create_model, digest, read_rows, verify_partition


def panel(sheet, image, objects, title, x, y, color):
    original_width, original_height = image.size
    image = image.copy()
    image.thumbnail((480, 320))
    sheet.paste(image, (x, y + 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((x + 4, y + 4), title, fill='black')
    sx, sy = image.width / original_width, image.height / original_height
    for coords, label in objects:
        x1, y1, x2, y2 = coords
        rect = (x + x1 * sx, y + 22 + y1 * sy, x + x2 * sx, y + 22 + y2 * sy)
        draw.rectangle(rect, outline=color, width=2)
        origin = (rect[0], max(y + 22, rect[1] - 12))
        draw.rectangle(draw.textbbox(origin, label), fill='black')
        draw.text(origin, label, fill='white')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, required=True)
    parser.add_argument('--verification', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--training-report', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--weights-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.hub.set_dir(str(args.weights_cache))
    verification = json.loads(args.verification.read_text())
    verify_partition(args.split_dir, verification, 'validation')
    training = json.loads(args.training_report.read_text())
    best = next(row for row in training['epochs'] if row['epoch'] == training['best_epoch'])
    checkpoint_path = args.models / training['best_checkpoint']
    assert digest(checkpoint_path) == best['checkpoint_sha256']
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    labels = checkpoint['label_ids']
    inverse_labels = {value: key for key, value in labels.items()}
    model = create_model('ssdlite320', len(labels) + 1)
    model.load_state_dict(checkpoint['model_state'])
    model.score_thresh = 0.25
    model.detections_per_img = 100
    model.eval()
    images = sorted(read_rows(args.split_dir / 'validation_images.csv'), key=lambda row: row['image_id'])
    rng = random.Random(42)
    rng.shuffle(images)
    selected, seen = [], set()
    for row in images:
        if row['leakage_group'] not in seen:
            selected.append(row)
            seen.add(row['leakage_group'])
        if len(selected) == 6:
            break
    ids = {row['image_id'] for row in selected}
    annotations = [row for row in read_rows(args.split_dir / 'validation_annotations.csv') if row['image_id'] in ids]
    sheet = Image.new('RGB', (960, 342 * len(selected)), 'white')
    results = []
    with ZipFile(args.images) as archive, torch.inference_mode():
        dataset = DetectionDataset(archive, selected, annotations, labels)
        for index, row in enumerate(selected):
            image, target = dataset[index]
            with Image.open(io.BytesIO(archive.read(row['archive_member']))) as source:
                rgb = source.convert('RGB')
            prediction = model([image])[0]
            truth = [(coords.tolist(), inverse_labels[int(label)]) for coords, label in zip(target['boxes'], target['labels'])]
            predictions = [(coords.tolist(), f'{inverse_labels[int(label)]} {float(score):.2f}')
                           for coords, label, score in zip(prediction['boxes'], prediction['labels'], prediction['scores']) if int(label) in inverse_labels]
            panel(sheet, rgb, truth, f'{row["image_id"]} — ground truth ({len(truth)})', 0, index * 342, '#21f65d')
            panel(sheet, rgb, predictions, f'{row["image_id"]} — predictions ({len(predictions)})', 480, index * 342, '#ffb429')
            results.append({'image_id': row['image_id'], 'ground_truth_count': len(truth), 'predictions_at_0_25': len(predictions)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=92)
    args.report.write_text(json.dumps({'validation_subset_seed': 42, 'confidence_threshold': 0.25,
        'checkpoint': training['best_checkpoint'], 'examples': results}, indent=2) + '\n', encoding='utf-8')
    print(f'Validation review saved: {args.output}')


if __name__ == '__main__':
    main()
