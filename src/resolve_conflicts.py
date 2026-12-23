"""Review conflicting ground truth and produce traceable, conservative clean inputs."""

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_rows(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def box(row):
    return tuple(int(row[key]) for key in ('xmin', 'ymin', 'xmax', 'ymax'))


def intersection_over_union(a, b):
    x1, y1, x2, y2 = a
    u1, v1, u2, v2 = b
    overlap = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    return overlap / ((x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - overlap)


def compare_annotations(first, second):
    """Greedy, one-to-one spatial pairing, independent of class, for diagnosis."""
    candidates = sorted(((intersection_over_union(box(a), box(b)), i, j)
                         for i, a in enumerate(first) for j, b in enumerate(second)), reverse=True)
    matched_a, matched_b, matches = set(), set(), []
    for score, i, j in candidates:
        if score < 0.5:
            break
        if i in matched_a or j in matched_b:
            continue
        matched_a.add(i)
        matched_b.add(j)
        matches.append({'label_a': first[i]['label'], 'label_b': second[j]['label'],
                        'box_a': box(first[i]), 'box_b': box(second[j]), 'iou': round(score, 4)})
    return {'spatial_matches': matches, 'same_class_spatial_matches': sum(m['label_a'] == m['label_b'] for m in matches),
            'different_class_spatial_matches': sum(m['label_a'] != m['label_b'] for m in matches),
            'unmatched_a': [row for i, row in enumerate(first) if i not in matched_a],
            'unmatched_b': [row for j, row in enumerate(second) if j not in matched_b]}


def draw_panel(sheet, archive, manifest, annotations, image_id, x, y, width, height):
    with Image.open(io.BytesIO(archive.read(manifest[image_id]['archive_member']))) as source:
        image = source.convert('RGB')
    original_width, original_height = image.size
    image.thumbnail((width, height - 25))
    sheet.paste(image, (x, y))
    draw = ImageDraw.Draw(sheet)
    sx, sy = image.width / original_width, image.height / original_height
    for row in annotations[image_id]:
        x1, y1, x2, y2 = box(row)
        rect = (x + x1 * sx, y + y1 * sy, x + x2 * sx, y + y2 * sy)
        draw.rectangle(rect, outline='#09ff76', width=2)
        label = row['label'].replace('_', ' ')
        text_x, text_y = rect[0], max(y, rect[1] - 11)
        bounds = draw.textbbox((text_x, text_y), label)
        draw.rectangle(bounds, fill='black')
        draw.text((text_x, text_y), label, fill='white')
    draw.text((x + 4, y + height - 21), f'{image_id}  |  {len(annotations[image_id])} objects', fill='black')


def clean_images(stage2, output, archive_path):
    image_header, images = read_rows(stage2 / 'matched_images.csv')
    annotation_header, annotation_rows = read_rows(stage2 / 'matched_annotations.csv')
    _, duplicates = read_rows(stage2 / 'duplicate_candidates.csv')
    manifest = {row['image_id']: row for row in images}
    annotations = defaultdict(list)
    for row in annotation_rows:
        annotations[row['image_id']].append(row)
    pairs = [(row['image_id_1'], row['image_id_2']) for row in duplicates if row['kind'] == 'exact']
    excluded = {image_id for pair in pairs for image_id in pair}
    comparisons = []
    with ZipFile(archive_path) as archive:
        for start in range(0, len(pairs), 6):
            subset = pairs[start:start + 6]
            sheet = Image.new('RGB', (1000, 360 * len(subset)), 'white')
            for index, (first, second) in enumerate(subset):
                if manifest[first]['sha256'] != manifest[second]['sha256']:
                    raise ValueError('Exact duplicate listed with unequal hashes')
                draw_panel(sheet, archive, manifest, annotations, first, 0, index * 360, 500, 360)
                draw_panel(sheet, archive, manifest, annotations, second, 500, index * 360, 500, 360)
                detail = compare_annotations(annotations[first], annotations[second])
                comparisons.append({'image_id_a': first, 'image_id_b': second,
                                    'annotations_a': len(annotations[first]), 'annotations_b': len(annotations[second]),
                                    'classes_a': dict(Counter(row['label'] for row in annotations[first])),
                                    'classes_b': dict(Counter(row['label'] for row in annotations[second])),
                                    **detail, 'decision': 'quarantine_both_conflicting_ground_truth'})
            sheet.save(output / f'duplicate_review_{start // 6 + 1}.jpg', quality=92)
    retained_images = [row for row in images if row['image_id'] not in excluded]
    retained_annotations = [row for row in annotation_rows if row['image_id'] not in excluded]
    quarantine_images = [row for row in images if row['image_id'] in excluded]
    quarantine_annotations = [row for row in annotation_rows if row['image_id'] in excluded]
    write_rows(output / 'clean_images.csv', image_header, retained_images)
    write_rows(output / 'clean_annotations.csv', annotation_header, retained_annotations)
    write_rows(output / 'quarantined_images.csv', image_header, quarantine_images)
    write_rows(output / 'quarantined_annotations.csv', annotation_header, quarantine_annotations)
    assert len({row['sha256'] for row in retained_images}) == len(retained_images)
    assert {row['image_id'] for row in retained_annotations} == {row['image_id'] for row in retained_images}
    return {'pairs_reviewed': len(pairs), 'quarantined_image_ids': len(excluded),
            'quarantined_annotations': len(quarantine_annotations), 'retained_image_ids': len(retained_images),
            'retained_annotations': len(retained_annotations), 'retained_class_counts': dict(Counter(row['label'] for row in retained_annotations)),
            'comparisons': comparisons}


def clean_tesla(stage2, output):
    header, records = read_rows(stage2 / 'tesla_case_records.csv')
    decisions = []
    cleaned = []
    count_fields = ['Deaths', 'Tesla driver', 'Tesla occupant', 'Other vehicle', 'Cyclists/ Peds', 'TSLA+cycl / peds',
                    'Autopilot claimed', 'Verified Tesla Autopilot Deaths',
                    'Verified Tesla Autopilot Deaths + All Deaths Reported to NHTSA SGO']
    additional = ['date_iso', 'analysis_year', 'year_status'] + [f'{field}__numeric' for field in count_fields]
    for row in records:
        parsed = datetime.strptime(row['Date'], '%m/%d/%Y').date()
        if len(row['Year']) != 4 or not row['Year'].isdigit():
            status = 'malformed_source_year'
        elif int(row['Year']) != parsed.year:
            status = 'source_year_disagrees_with_date'
        else:
            status = 'agrees'
        if status != 'agrees':
            decisions.append({'case_id': row['Case #'], 'source_row': int(row['source_row']), 'raw_year': row['Year'],
                              'raw_date': row['Date'], 'analysis_year': parsed.year, 'status': status})
        result = {**row, 'date_iso': parsed.isoformat(), 'analysis_year': parsed.year, 'year_status': status}
        for field in count_fields:
            value = row[field]
            # Both missing forms are represented as an empty nullable numeric field; original values remain available.
            result[f'{field}__numeric'] = int(value) if value.isdigit() else ''
        cleaned.append(result)
    write_rows(output / 'tesla_clean_cases.csv', header + additional, cleaned)
    assert len({row['Case #'] for row in cleaned}) == len(cleaned)
    assert all(int(row['analysis_year']) == int(row['date_iso'][:4]) for row in cleaned)
    return {'cases_retained': len(cleaned), 'reported_deaths': sum(int(row['Deaths']) for row in cleaned),
            'year_counts_from_date': dict(Counter(row['analysis_year'] for row in cleaned)), 'date_year_decisions': decisions,
            'numeric_missing_counts': {field: sum(row[f'{field}__numeric'] == '' for row in cleaned) for field in count_fields}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage2', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'images': clean_images(args.stage2, args.output, args.images), 'tesla': clean_tesla(args.stage2, args.output)}
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Clean inputs and conflict decisions saved to {args.report}')


if __name__ == '__main__':
    main()
