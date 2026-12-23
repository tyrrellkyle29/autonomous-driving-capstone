"""Independently reconcile split files with cleaned data and fingerprint the holdout."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tuples(rows, columns):
    return Counter(tuple(row[key] for key in columns) for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cleaned', type=Path, required=True)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    source_images = read(args.cleaned / 'clean_images.csv')
    source_annotations = read(args.cleaned / 'clean_annotations.csv')
    manifest = read(args.splits / 'image_split_manifest.csv')
    quarantine = {row['image_id'] for row in read(args.cleaned / 'quarantined_images.csv')}
    assignments = {row['image_id']: row['split'] for row in manifest}
    assert len(assignments) == len(manifest) == len(source_images)
    assert tuples(manifest, source_images[0].keys()) == tuples(source_images, source_images[0].keys())
    assert not quarantine.intersection(assignments)
    assert set(assignments.values()) == {'train', 'validation', 'test'}
    for field in ('sha256', 'pixel_sha256', 'duplicate_group', 'leakage_group'):
        owners = {}
        for row in manifest:
            prior = owners.setdefault(row[field], row['split'])
            assert prior == row['split'], (field, row[field], prior, row['split'])
    for link in read(args.splits / 'similarity_links.csv'):
        assert assignments[link['image_id_a']] == assignments[link['image_id_b']]
    all_annotations = []
    all_classes = {row['label'] for row in source_annotations}
    fingerprints = {}
    for split in ('train', 'validation', 'test'):
        image_path = args.splits / f'{split}_images.csv'
        annotation_path = args.splits / f'{split}_annotations.csv'
        images = read(image_path)
        annotations = read(annotation_path)
        assert tuples(images, manifest[0].keys()) == tuples([row for row in manifest if row['split'] == split], manifest[0].keys())
        assert {row['image_id'] for row in images} == {row['image_id'] for row in annotations}
        assert {row['label'] for row in annotations} == all_classes
        all_annotations.extend(annotations)
        fingerprints[split] = {'images_sha256': digest(image_path), 'annotations_sha256': digest(annotation_path)}
    assert tuples(all_annotations, source_annotations[0].keys()) == tuples(source_annotations, source_annotations[0].keys())
    report = {'verified_image_ids': len(manifest), 'verified_annotation_rows': len(all_annotations),
              'quarantined_ids_excluded': len(quarantine), 'classes_in_every_split': len(all_classes),
              'split_manifest_sha256': digest(args.splits / 'image_split_manifest.csv'),
              'split_file_fingerprints': fingerprints, 'checks': 'passed'}
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Independent verification passed: {args.report}')


if __name__ == '__main__':
    main()
