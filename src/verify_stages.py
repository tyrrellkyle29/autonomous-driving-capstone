"""Reconcile the Stage 1–3 evidence before an architecture experiment."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--reports', type=Path, required=True)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    load = lambda name: json.loads((args.reports / name).read_text())
    stage1 = load('stage-01-audit.json')
    stage2 = load('stage-02-reconciliation.json')
    cleaning = load('stage-02-cleaning.json')
    split = load('stage-03-split.json')
    verification = load('stage-03-verification.json')
    sources = [args.source / 'Part 1' / 'Images.zip', args.source / 'Part 1' / 'labels.csv', args.source / 'Part 2' / 'Tesla - Deaths.csv']
    checks = {}
    for path in sources:
        with path.open('rb') as stream:
            checks[f'unchanged_source: {path.name}'] = hashlib.file_digest(stream, 'sha256').hexdigest() == stage1['sources'][path.name]['sha256']
    i1, i2, clean = stage1['labels'], stage2['images'], cleaning['images']
    checks['all_source_annotation_rows_accounted_for'] = i2['matched_annotations'] + i2['missing_image_annotations'] == i1['annotation_rows']
    checks['all_source_image_ids_accounted_for'] = i2['matched_image_ids'] + i2['missing_image_ids'] == i1['unique_labeled_images']
    checks['available_images_accounted_for'] = clean['retained_image_ids'] + clean['quarantined_image_ids'] == i2['matched_image_ids']
    checks['matched_annotations_accounted_for'] = clean['retained_annotations'] + clean['quarantined_annotations'] == i2['matched_annotations']
    checks['all_tesla_records_accounted_for'] = sum(stage2['tesla']['dispositions'].values()) == stage1['accidents']['rows']
    checks['tesla_case_count_preserved'] = cleaning['tesla']['cases_retained'] == stage2['tesla']['case_records']
    checks['cleaned_images_in_split'] = split['total_images'] == clean['retained_image_ids'] == verification['verified_image_ids']
    checks['cleaned_annotations_in_split'] = split['total_annotations'] == clean['retained_annotations'] == verification['verified_annotation_rows']
    checks['all_reported_leakage_checks_pass'] = all(value == 0 for value in split['checks'].values())
    for partition in ('train', 'validation', 'test'):
        for kind in ('images', 'annotations'):
            with (args.splits / f'{partition}_{kind}.csv').open('rb') as stream:
                checks[f'frozen_{partition}_{kind}'] = hashlib.file_digest(stream, 'sha256').hexdigest() == verification['split_file_fingerprints'][partition][f'{kind}_sha256']
    if not all(checks.values()):
        raise RuntimeError(f'Preflight failed: {[key for key, value in checks.items() if not value]}')
    args.output.write_text(json.dumps({'status': 'passed', 'checks': checks}, indent=2) + '\n')
    print(f'Stage 1–3 preflight passed ({len(checks)} checks)')


if __name__ == '__main__':
    main()
