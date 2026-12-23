"""Recheck pilot checkpoint predictions on the entire frozen validation partition."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from benchmark_detectors import DetectionDataset, create_model, digest, evaluate, read_rows, verify_partition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', required=True, type=Path)
    parser.add_argument('--verification', required=True, type=Path)
    parser.add_argument('--images', required=True, type=Path)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--models', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    torch.hub.set_dir(str(args.models / 'weights_cache'))
    torch.set_num_threads(2)
    verification = json.loads(args.verification.read_text())
    verify_partition(args.split_dir, verification, 'validation')
    pilot = json.loads(args.pilot.read_text())
    label_ids = pilot['label_ids']
    images = read_rows(args.split_dir / 'validation_images.csv')
    annotations = read_rows(args.split_dir / 'validation_annotations.csv')
    report = {'validation_image_ids': len(images), 'validation_annotations': len(annotations),
              'score_threshold': 0.001, 'maximum_detections_per_image': 100, 'results': []}
    with ZipFile(args.images) as archive:
        validation = DetectionDataset(archive, images, annotations, label_ids)
        for candidate in pilot['results']:
            name = candidate['architecture']
            print(f'Evaluating {name} on {len(images)} validation images', flush=True)
            checkpoint_path = args.models / f'{name}.pt'
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
            assert checkpoint['label_ids'] == label_ids
            model = create_model(name, len(label_ids) + 1)
            model.load_state_dict(checkpoint['model_state'])
            if name == 'fasterrcnn_mobile320':
                model.roi_heads.score_thresh = 0.001
                model.roi_heads.detections_per_img = 100
            else:
                model.score_thresh = 0.001
                model.detections_per_img = 100
            metrics = evaluate(model, validation, label_ids)
            report['results'].append({'architecture': name, 'checkpoint_sha256': digest(checkpoint_path), **metrics})
            args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    report['pilot_winner_full_validation'] = max(report['results'], key=lambda row: (row['map_50_95'], row['map_50'], row['mean_recall_100']))['architecture']
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Full-validation pilot winner: {report["pilot_winner_full_validation"]}', flush=True)


if __name__ == '__main__':
    main()
