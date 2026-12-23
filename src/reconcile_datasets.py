"""Reconcile course inputs, record exclusions, and prepare inspection artifacts."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageDraw


def write_csv(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def difference_hash(image):
    pixels = list(image.convert('L').resize((9, 8), Image.Resampling.LANCZOS).getdata())
    return sum((pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
               for y in range(8) for x in range(8))


def image_inventory(archive):
    inventory = {}
    for member in archive.infolist():
        if PurePosixPath(member.filename).suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
            continue
        image_id = PurePosixPath(member.filename).stem
        if image_id in inventory:
            raise ValueError(f'Duplicate archive image ID: {image_id}')
        raw = archive.read(member)
        with Image.open(io.BytesIO(raw)) as image:
            image = image.convert('RGB')
            inventory[image_id] = (member.filename, *image.size,
                                   hashlib.sha256(raw).hexdigest(), difference_hash(image))
    return inventory


def duplicate_groups(inventory):
    """Group exact matches and candidate similar images (64-bit dHash distance <= 4)."""
    parent = {image_id: image_id for image_id in inventory}

    def find(image_id):
        while parent[image_id] != image_id:
            parent[image_id] = parent[parent[image_id]]
            image_id = parent[image_id]
        return image_id

    exact = defaultdict(list)
    bands = defaultdict(list)
    links = []
    for image_id, (_, _, _, digest, dhash) in sorted(inventory.items()):
        candidates = set(exact[digest])
        for band, (shift, width) in enumerate(((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))):
            key = (band, (dhash >> shift) & ((1 << width) - 1))
            candidates.update(bands[key])
            bands[key].append(image_id)
        for prior in sorted(candidates):
            distance = (dhash ^ inventory[prior][4]).bit_count()
            same_file = digest == inventory[prior][3]
            if same_file or distance <= 4:
                parent[find(image_id)] = find(prior)
                links.append((prior, image_id, 'exact' if same_file else 'near_candidate', distance))
        exact[digest].append(image_id)
    return {image_id: find(image_id) for image_id in inventory}, links


def visual_sample(archive, inventory, annotations, output):
    selected = []
    for label in sorted({row[0] for rows in annotations.values() for row in rows}):
        if any(any(row[0] == label for row in annotations[key]) for key in selected):
            continue
        selected.append(next(key for key in sorted(annotations) if any(row[0] == label for row in annotations[key])))
    for dimensions in sorted({entry[1:3] for entry in inventory.values()}):
        if not any(inventory[key][1:3] == dimensions for key in selected):
            selected.append(next(key for key in sorted(annotations) if inventory[key][1:3] == dimensions))
    tile_width, tile_height = 380, 284
    sheet = Image.new('RGB', (tile_width * 3, tile_height * ((len(selected) + 2) // 3)), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, image_id in enumerate(selected):
        member, width, height, *_ = inventory[image_id]
        with Image.open(io.BytesIO(archive.read(member))) as source:
            image = source.convert('RGB')
        image.thumbnail((tile_width, tile_height - 30))
        x, y = (index % 3) * tile_width, (index // 3) * tile_height
        sheet.paste(image, (x, y))
        sx, sy = image.width / width, image.height / height
        for label, x1, y1, x2, y2 in annotations[image_id]:
            box = (x + x1 * sx, y + y1 * sy, x + x2 * sx, y + y2 * sy)
            draw.rectangle(box, outline='#00ff77', width=1)
        draw.text((x + 4, y + tile_height - 26), f'{image_id} | {width}x{height} | {len(annotations[image_id])} boxes', fill='black')
    sheet.save(output)
    return selected


def reconcile_images(archive_path, label_path, output):
    with ZipFile(archive_path) as archive:
        inventory = image_inventory(archive)
        annotations = defaultdict(list)
        label_counts = Counter()
        available_classes, missing_classes = Counter(), Counter()
        invalid = Counter()
        with label_path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.reader(stream):
                image_id, label, *coords = row
                label_counts[image_id] += 1
                if image_id not in inventory:
                    missing_classes[label] += 1
                    continue
                available_classes[label] += 1
                x1, y1, x2, y2 = map(int, coords)
                _, width, height, *_ = inventory[image_id]
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    invalid[image_id] += 1
                annotations[image_id].append((label, x1, y1, x2, y2))
        groups, links = duplicate_groups(inventory)
        matched = sorted(inventory.keys() & label_counts.keys())
        missing = sorted(label_counts.keys() - inventory.keys())
        unlabeled = sorted(inventory.keys() - label_counts.keys())
        write_csv(output / 'image_id_reconciliation.csv', ['image_id', 'status', 'annotation_count'],
                  [(key, 'matched', label_counts[key]) for key in matched] +
                  [(key, 'missing_image', label_counts[key]) for key in missing] +
                  [(key, 'missing_labels', 0) for key in unlabeled])
        write_csv(output / 'matched_images.csv', ['image_id', 'archive_member', 'width', 'height', 'sha256', 'duplicate_group', 'annotation_count'],
                  [(key, *inventory[key][:4], groups[key], label_counts[key]) for key in matched])
        write_csv(output / 'matched_annotations.csv', ['image_id', 'label', 'xmin', 'ymin', 'xmax', 'ymax'],
                  [(key, *row) for key in matched for row in annotations[key]])
        write_csv(output / 'duplicate_candidates.csv', ['image_id_1', 'image_id_2', 'kind', 'dhash_distance'], links)
        sample = visual_sample(archive, inventory, annotations, output / 'bounding_box_review.jpg')
    group_sizes = Counter(groups.values())
    conflicts = sum(kind == 'exact' and sorted(annotations[a]) != sorted(annotations[b]) for a, b, kind, _ in links)
    return {'matched_image_ids': len(matched), 'missing_image_ids': len(missing), 'unlabeled_image_ids': len(unlabeled),
            'matched_annotations': sum(available_classes.values()), 'missing_image_annotations': sum(missing_classes.values()),
            'matched_class_counts': dict(available_classes), 'missing_class_counts': dict(missing_classes),
            'invalid_matched_annotations': sum(invalid.values()), 'candidate_groups_with_multiple_images': sum(n > 1 for n in group_sizes.values()),
            'largest_candidate_group': max(group_sizes.values()), 'duplicate_pair_counts': dict(Counter(row[2] for row in links)),
            'exact_duplicate_pairs_with_different_annotations': conflicts, 'visual_review_image_ids': sample}


def reconcile_accidents(path, output):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = [value.strip() or f'unnamed_{index + 1}' for index, value in enumerate(next(reader))]
        rows = list(reader)
    dispositions = []
    cases = []
    flags = Counter()
    date_review = []
    for row_no, raw in enumerate(rows, 2):
        row = [value.strip() for value in raw]
        if not row[0]:
            disposition = 'non_case_blank' if not any(value not in {'', '-'} for value in row) else 'non_case_content'
            dispositions.append((row_no, '', disposition, 'missing_case_id'))
            continue
        issues = []
        try:
            date_year = datetime.strptime(row[2], '%m/%d/%Y').year
        except ValueError:
            date_year = None
            issues.append('unparseable_date')
        if len(row[1]) != 4 or not row[1].isdigit():
            issues.append('malformed_year')
        elif date_year is not None and int(row[1]) != date_year:
            issues.append('year_date_disagreement')
        if 'malformed_year' in issues or 'year_date_disagreement' in issues:
            date_review.append({'case_id': row[0], 'reported_year': row[1], 'reported_date': row[2], 'date_year': date_year})
        if not row[6].isdigit() or int(row[6]) <= 0:
            issues.append('invalid_death_count')
        flags.update(issues)
        dispositions.append((row_no, row[0], 'case_review' if issues else 'case', '|'.join(issues)))
        cases.append((row_no, *row))
    write_csv(output / 'tesla_row_disposition.csv', ['source_row', 'case_id', 'status', 'flags'], dispositions)
    write_csv(output / 'tesla_case_records.csv', ['source_row', *header], cases)
    case_ids = Counter(row[1] for row in cases)
    fields = {name: Counter(row[index + 1] for row in cases)
              for index, name in enumerate(header) if index in {6, 7, 8, 9, 10, 11, 12, 13, 14, 15}}
    death_values = fields['Deaths']
    total_deaths = sum(int(value) * count for value, count in death_values.items() if value.isdigit())
    return {'source_records': len(rows), 'case_records': len(cases), 'dispositions': dict(Counter(row[2] for row in dispositions)),
            'review_flags': dict(flags), 'review_case_ids': [row[1] for row in dispositions if row[2] == 'case_review'],
            'date_review': date_review, 'reported_deaths_in_case_records': total_deaths,
            'case_field_value_counts': {name: dict(counts) for name, counts in fields.items()},
            'duplicate_case_ids': sum(count - 1 for count in case_ids.values()),
            'blank_header_positions': [i + 1 for i, name in enumerate(header) if name.startswith('unnamed_')]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--work-dir', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    image_report = reconcile_images(args.data_dir / 'Part 1' / 'Images.zip', args.data_dir / 'Part 1' / 'labels.csv', args.work_dir)
    tesla_report = reconcile_accidents(args.data_dir / 'Part 2' / 'Tesla - Deaths.csv', args.work_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({'images': image_report, 'tesla': tesla_report}, indent=2) + '\n', encoding='utf-8')
    print(f'Stage 2 reconciliation saved to {args.report}')


if __name__ == '__main__':
    main()
