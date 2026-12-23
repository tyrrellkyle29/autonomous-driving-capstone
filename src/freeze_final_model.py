"""Verify all seven development epochs and freeze the best validation operating point."""

import argparse
import json
from pathlib import Path

from benchmark_detectors import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args()
    root = args.root
    reports = root / 'reports'
    runs = [('stage-05-training.json', 'stage-05'), ('stage-05-optimization.json', 'stage-05-optimized'),
            ('stage-05-highres-training.json', 'stage-05-highres')]
    history = []
    for report_name, directory in runs:
        report = json.loads((reports / report_name).read_text())
        for epoch in report['epochs']:
            number = epoch['epoch']
            expected = 3909 if number <= 3 else 5109
            assert epoch['unique_images_seen'] == epoch['images_seen'] == expected
            if number > 3:
                assert epoch['original_images_seen'] == 3909 and epoch['targeted_crops_seen'] == 1200
            path = Path('models') / directory / epoch['checkpoint']
            assert digest(root / path) == epoch['checkpoint_sha256']
            history.append({'epoch': number, 'input_resolution': report.get('input_resolution', 320),
                            'exposures': expected, 'checkpoint': str(path), 'sha256': epoch['checkpoint_sha256'],
                            'map_50_95': epoch['validation']['map_50_95']})
    assert [row['epoch'] for row in history] == list(range(1, 8))
    candidates = [json.loads((reports / name).read_text()) for name in ('stage-05-320-threshold-sweep.json', 'stage-05-highres-inference.json')]
    for candidate in candidates:
        assert candidate['validation_images'] == 840 and candidate['validation_annotations'] == 2715
        assert len(candidate['configurations']) == 7
        assert all(len(config['operating_points_iou_050']) == 8 for config in candidate['configurations'])
        assert digest(root / candidate['checkpoint']) == candidate['checkpoint_sha256']
    winner = max(candidates, key=lambda row: row['best_operating_point']['f1'])
    operating = winner['best_operating_point']
    config = next(row for row in winner['configurations'] if row['name'] == operating['configuration'])
    postflight = json.loads((reports / 'stage-05-final-postflight.json').read_text())
    assert postflight['status'] == 'passed' and all(postflight['checks'].values())
    split = json.loads((reports / 'stage-03-verification.json').read_text())
    result = {'training_epochs_completed': 7, 'training_exposures': sum(row['exposures'] for row in history),
              'original_image_exposures': 7 * 3909, 'targeted_crop_exposures': 4 * 1200, 'training_history': history,
              'selection_rule': 'Highest validation F1 at IoU 0.50 across 7 configurations and 8 tested confidence thresholds per model',
              'selected_checkpoint': winner['checkpoint'], 'checkpoint_sha256': winner['checkpoint_sha256'],
              'input_resolution': winner['input_resolution'], 'inference_configuration': operating['configuration'],
              'tiled': config['tiled'], 'same_class_nms_iou': config['same_class_nms_iou'], 'cross_class_nms_iou': config['cross_class_nms_iou'],
              'tile_score_weight': config['tile_score_weight'], 'score_threshold': operating['score_threshold'],
              'validation_operating_point': operating, 'validation_map_50_95': config['map_50_95'],
              'validation_map_50': config['map_50'], 'validation_small_ap': config['small_map'],
              'validation_rare_macro_ap': config['rare_class_macro_ap'], 'validation_per_class_ap': config['per_class_ap'],
              'comparison': [{'resolution': candidate['input_resolution'], 'checkpoint': candidate['checkpoint'],
                              'best_operating_point': candidate['best_operating_point']} for candidate in candidates],
              'test_fingerprints': split['split_file_fingerprints']['test'], 'test_evaluated': False}
    (reports / 'stage-05-final-selection.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'Frozen {winner["checkpoint"]} at threshold {operating["score_threshold"]}; validation F1 {operating["f1"]:.4f}')


if __name__ == '__main__':
    main()
