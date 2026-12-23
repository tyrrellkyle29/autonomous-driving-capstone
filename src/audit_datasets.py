"""Read-only inventory of vehicle images, bounding boxes, and accident records."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def audit_images(path):
    sizes = {}
    hashes = Counter()
    dimensions = Counter()
    unreadable = 0
    with ZipFile(path) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        images = [item for item in members if PurePosixPath(item.filename).suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        for member in images:
            try:
                data = archive.read(member)
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
                    size = image.size
                sizes[PurePosixPath(member.filename).stem] = size
                dimensions[f'{size[0]}x{size[1]}'] += 1
                hashes[hashlib.sha256(data).hexdigest()] += 1
            except (OSError, ValueError, RuntimeError):
                unreadable += 1
    return sizes, {
        'archive_members': len(members), 'image_count': len(images),
        'unique_readable_image_ids': len(sizes), 'unreadable_images': unreadable,
        'dimensions': dict(dimensions),
        'exact_duplicate_image_files': sum(count - 1 for count in hashes.values()),
    }


def audit_labels(path, sizes):
    classes = Counter()
    matched_classes = Counter()
    ids = Counter()
    records = Counter()
    issues = Counter()
    total = 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.reader(stream):
            total += 1
            if len(row) != 6:
                issues['malformed_rows'] += 1
                continue
            image_id, label, *coordinates = row
            ids[image_id] += 1
            classes[label] += 1
            records[tuple(row)] += 1
            try:
                x1, y1, x2, y2 = map(int, coordinates)
            except ValueError:
                issues['non_integer_coordinates'] += 1
                continue
            if image_id not in sizes:
                issues['missing_image'] += 1
                continue
            matched_classes[label] += 1
            width, height = sizes[image_id]
            if x1 >= x2 or y1 >= y2:
                issues['non_positive_box_area'] += 1
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                issues['outside_image_bounds'] += 1
    return {
        'annotation_rows': total, 'unique_labeled_images': len(ids),
        'images_without_annotations': len(sizes.keys() - ids.keys()),
        'label_ids_without_readable_image': len(ids.keys() - sizes.keys()),
        'classes': dict(classes.most_common()), 'issues': dict(issues),
        'matched_annotation_rows': sum(matched_classes.values()),
        'matched_classes': dict(matched_classes.most_common()),
        'duplicate_annotation_rows': sum(count - 1 for count in records.values()),
    }


def audit_accidents(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = [value.strip() for value in next(reader)]
        rows = list(reader)
    case_ids = Counter(row[0].strip() for row in rows if row and row[0].strip())
    missing = Counter()
    widths = Counter()
    years = Counter()
    for row in rows:
        widths[len(row)] += 1
        for index, name in enumerate(header):
            if index >= len(row) or row[index].strip() in {'', '-'}:
                missing[f'{index + 1}: {name or "unnamed"}'] += 1
        if len(row) > 1:
            years[row[1].strip()] += 1
    return {
        'rows': len(rows), 'header_columns': len(header), 'columns': header,
        'row_widths': dict(widths), 'blank_or_dash_counts': dict(missing),
        'duplicate_case_id_rows': sum(count - 1 for count in case_ids.values()),
        'missing_case_ids': len(rows) - sum(case_ids.values()),
        'exact_duplicate_rows': len(rows) - len(set(map(tuple, rows))),
        'year_values': dict(years),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    image_path = args.data_dir / 'Part 1' / 'Images.zip'
    label_path = args.data_dir / 'Part 1' / 'labels.csv'
    accident_path = args.data_dir / 'Part 2' / 'Tesla - Deaths.csv'
    sizes, images = audit_images(image_path)
    report = {
        'sources': {path.name: {'bytes': path.stat().st_size, 'sha256': sha256(path)}
                    for path in (image_path, label_path, accident_path)},
        'images': images, 'labels': audit_labels(label_path, sizes),
        'accidents': audit_accidents(accident_path),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Audit saved to {args.output}')


if __name__ == '__main__':
    main()
