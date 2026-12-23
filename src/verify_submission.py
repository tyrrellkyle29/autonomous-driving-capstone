"""Read-only reconciliation of final capstone artifacts and original inputs."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    root, reports = args.root, args.root / 'reports'

    def load(name):
        return json.loads((reports / name).read_text())

    first = load('stage-01-audit.json')
    clean = load('stage-02-cleaning.json')
    split = load('stage-03-verification.json')
    model = load('stage-05-final-selection.json')
    test = load('stage-06-test-results.json')
    tesla = load('stage-07-tesla-analysis.json')
    checks = {}
    for part, name in [('Part 1', 'Images.zip'), ('Part 1', 'labels.csv'), ('Part 2', 'Tesla - Deaths.csv')]:
        checks[f'raw source hash: {name}'] = digest(args.source / part / name) == first['sources'][name]['sha256']
    images = read_csv(root / 'data/cleaned/clean_images.csv')
    annotations = read_csv(root / 'data/cleaned/clean_annotations.csv')
    quarantined = read_csv(root / 'data/cleaned/quarantined_images.csv')
    checks['clean image count and IDs unique'] = len(images) == len({r['image_id'] for r in images}) == 5590
    checks['clean image file hashes unique'] = len(images) == len({r['sha256'] for r in images})
    checks['quarantined IDs excluded'] = len(quarantined) == 36 and {r['image_id'] for r in quarantined}.isdisjoint(r['image_id'] for r in images)
    checks['annotation counts and image membership'] = len(annotations) == 17862 and {r['image_id'] for r in annotations} == {r['image_id'] for r in images}
    checks['annotation rows unique'] = len({tuple(r.values()) for r in annotations}) == len(annotations)
    manifest = read_csv(root / 'data/stage-03/image_split_manifest.csv')
    ownership = {row['image_id']: row['split'] for row in manifest}
    checks['disjoint and complete split IDs'] = len(ownership) == len(manifest) == len(images) and set(ownership) == {r['image_id'] for r in images}
    for field in ('sha256', 'pixel_sha256', 'duplicate_group', 'leakage_group'):
        groups = {}
        checks[f'zero cross-split {field} overlap'] = all(groups.setdefault(row[field], row['split']) == row['split'] for row in manifest)
    links = read_csv(root / 'data/stage-03/similarity_links.csv')
    checks['zero cross-split candidate links'] = all(ownership[r['image_id_a']] == ownership[r['image_id_b']] for r in links)
    for part in ('train', 'validation', 'test'):
        for kind in ('images', 'annotations'):
            path = root / 'data/stage-03' / f'{part}_{kind}.csv'
            checks[f'frozen {part} {kind} hash'] = digest(path) == split['split_file_fingerprints'][part][f'{kind}_sha256']
    history = model['training_history']
    checks['seven completed epochs'] = [r['epoch'] for r in history] == list(range(1, 8)) and sum(r['exposures'] for r in history) == 32163
    checks['all seven checkpoint hashes'] = all(digest(root / r['checkpoint']) == r['sha256'] for r in history)
    checks['four pilot checkpoint hashes'] = all(digest(root / 'models/stage-04' / f'{r["architecture"]}.pt') == r['checkpoint_sha256'] for r in load('stage-04-full-validation.json')['results'])
    checks['selected checkpoint retained'] = digest(root / model['selected_checkpoint']) == model['checkpoint_sha256'] == test['checkpoint_sha256']
    checks['final evaluation used frozen operating configuration'] = test['selection_sha256'] == digest(reports / 'stage-05-final-selection.json') and test['score_threshold'] == model['score_threshold'] and test['inference_configuration'] == model['inference_configuration'] and test['test_fingerprints'] == model['test_fingerprints']
    metrics = test['full_test_operating_point']
    tp, fp, fn = (metrics[name] for name in ('true_positive', 'false_positive', 'false_negative'))
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    checks['held-out metrics reconcile'] = (tp + fn == test['test_annotations'] == 2688 and test['test_images'] == 841
        and len(test['per_class']) == 11 and all(sum(r[k] for r in test['per_class'].values()) == metrics[k] for k in ('true_positive', 'false_positive', 'false_negative'))
        and abs(precision - metrics['precision']) < 1e-12 and abs(recall - metrics['recall']) < 1e-12
        and abs(2 * precision * recall / (precision + recall) - metrics['f1']) < 1e-12)
    cases = read_csv(root / 'data/cleaned/tesla_clean_cases.csv')
    checks['unique Tesla case IDs and deaths'] = len(cases) == len({r['Case #'] for r in cases}) == tesla['dataset']['identified_cases'] == 294 and sum(int(r['Deaths']) for r in cases) == tesla['dataset']['deaths'] == 353
    checks['all 307 source records accounted for'] = tesla['dataset']['source_rows'] == 307 and tesla['dataset']['identified_cases'] + tesla['dataset']['excluded_non_case_rows'] == 307
    checks['all Tesla aggregate groups reconcile'] = all(sum(r['cases'] for r in rows) == 294 and sum(r['deaths'] for r in rows) == 353 for rows in tesla['tables'].values())
    verified = 'Verified Tesla Autopilot Deaths'
    checks['verified Autopilot sums reconcile'] = sum(int(r[verified]) for r in cases if r[verified].isdigit()) == tesla['autopilot'][verified]['numeric_sum'] == 19
    checks['unallocated casualty discrepancy retained'] = tesla['role_field_reconciliation']['unallocated_deaths'] == 12 and len(tesla['role_field_reconciliation']['mismatch_cases']) == 8
    checks['qualitative test review exists'] = (root / 'data/stage-06/test-inference-review.jpg').is_file() and len(test['sample_results']) == 6
    if not all(checks.values()):
        raise RuntimeError(f'Failed submission checks: {[name for name, value in checks.items() if not value]}')
    result = {'status': 'passed', 'checks': checks, 'check_count': len(checks),
              'data': {'clean_images': len(images), 'clean_annotations': len(annotations), 'quarantined_image_ids': len(quarantined),
                       'split_counts': dict(Counter(ownership.values())), 'tesla_cases': len(cases), 'tesla_deaths': 353},
              'no_model_retraining_or_test_reevaluation': True}
    (reports / 'stage-08-verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'Final submission integrity verified: {len(checks)} checks passed.')


if __name__ == '__main__':
    main()
