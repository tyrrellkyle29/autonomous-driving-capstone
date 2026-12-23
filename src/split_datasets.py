"""Create deterministic, group-aware splits and audit all identified leakage links."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


SPLITS = ('train', 'validation', 'test')
FRACTIONS = np.array([0.70, 0.15, 0.15])


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_rows(path, header, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


class Groups:
    def __init__(self, keys):
        self.parent = {key: key for key in keys}

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def merge(self, a, b):
        left, right = sorted((self.find(a), self.find(b)))
        self.parent[right] = left


def normalized(vector):
    vector = vector.astype(np.float32).ravel()
    vector -= vector.mean()
    magnitude = np.linalg.norm(vector)
    return vector / magnitude if magnitude else vector


def fingerprints(images, archive_path):
    """Decode each image and build independent pixel, perceptual, and scene fingerprints."""
    dct = np.cos(np.pi / 32 * (np.arange(32) + 0.5) * np.arange(8)[:, None])
    pixels, hashes, scenes, edges = [], [], [], []
    with ZipFile(archive_path) as archive:
        for row in images:
            with Image.open(io.BytesIO(archive.read(row['archive_member']))) as source:
                rgb = source.convert('RGB')
                pixels.append(hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode() + rgb.tobytes()).hexdigest())
                gray = rgb.convert('L')
                small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
                coefficients = (dct @ small @ dct.T).ravel()[1:]
                bits = coefficients > np.median(coefficients)
                hashes.append(sum(int(bit) << index for index, bit in enumerate(bits)))
                # Exclude the bottom strip where camera timestamps often appear.
                crop = gray.crop((0, 0, gray.width, int(gray.height * 0.90)))
                scene = np.asarray(crop.resize((24, 16), Image.Resampling.LANCZOS), dtype=np.float32)
                scenes.append(normalized(scene))
                edges.append(normalized(np.concatenate((np.diff(scene, axis=0).ravel(), np.diff(scene, axis=1).ravel()))))
    return pixels, hashes, np.stack(scenes), np.stack(edges)


def perceptual_links(hashes, max_distance=6):
    """Seven disjoint bands guarantee candidate recall within six Hamming bits."""
    bands = defaultdict(list)
    for index, value in enumerate(hashes):
        candidates = set()
        for band in range(7):
            key = (band, (value >> (band * 9)) & 511)
            candidates.update(bands[key])
            bands[key].append(index)
        for prior in sorted(candidates):
            distance = (value ^ hashes[prior]).bit_count()
            if distance <= max_distance:
                yield prior, index, distance


def scene_links(scenes, edges):
    """Check every pair for high luminance and gradient similarity."""
    for start in range(0, len(scenes), 128):
        similarities = scenes[start:start + 128] @ scenes.T
        for offset, row in enumerate(similarities):
            index = start + offset
            candidates = np.flatnonzero(row[:index] >= 0.975)
            if len(candidates):
                edge_similarities = edges[candidates] @ edges[index]
                for prior, score in zip(candidates, edge_similarities):
                    if score >= 0.93:
                        yield int(prior), index, round(float(row[prior]), 5), round(float(score), 5)


def build_groups(images, archive_path, candidates_path):
    ids = [row['image_id'] for row in images]
    groups = Groups(ids)
    links = []
    by_old_group = defaultdict(list)
    for row in images:
        by_old_group[row['duplicate_group']].append(row['image_id'])
    for group in by_old_group.values():
        for key in group[1:]:
            groups.merge(group[0], key)
    _, candidates = read_rows(candidates_path)
    id_set = set(ids)
    for row in candidates:
        a, b = row['image_id_1'], row['image_id_2']
        if a in id_set and b in id_set:
            groups.merge(a, b)
            links.append({'image_id_a': a, 'image_id_b': b, 'method': 'stage2_dhash', 'score': row['dhash_distance']})
    pixels, hashes, scenes, edges = fingerprints(images, archive_path)
    first_by_pixel = {}
    for key, digest in zip(ids, pixels):
        if digest in first_by_pixel:
            a = first_by_pixel[digest]
            groups.merge(a, key)
            links.append({'image_id_a': a, 'image_id_b': key, 'method': 'decoded_pixel_exact', 'score': 'equal'})
        else:
            first_by_pixel[digest] = key
    for a, b, distance in perceptual_links(hashes):
        groups.merge(ids[a], ids[b])
        links.append({'image_id_a': ids[a], 'image_id_b': ids[b], 'method': 'phash', 'score': distance})
    for a, b, similarity, edge_score in scene_links(scenes, edges):
        groups.merge(ids[a], ids[b])
        links.append({'image_id_a': ids[a], 'image_id_b': ids[b], 'method': 'scene_similarity', 'score': f'{similarity}/{edge_score}'})
    return {key: groups.find(key) for key in ids}, dict(zip(ids, pixels)), links


def allocate(images, annotations, groups, seed):
    classes = sorted({row['label'] for row in annotations})
    class_index = {label: index + 2 for index, label in enumerate(classes)}
    group_vectors = defaultdict(lambda: np.zeros(len(classes) + 2, dtype=np.int64))
    for row in images:
        group_vectors[groups[row['image_id']]][0] += 1
    for row in annotations:
        group_vectors[groups[row['image_id']]][class_index[row['label']]] += 1
    for vector in group_vectors.values():
        vector[1] = 1
    total = sum(group_vectors.values())
    targets = FRACTIONS[:, None] * total
    weights = np.ones(len(total))
    weights[0] = 3
    weights[1] = 3
    rng = np.random.default_rng(seed)
    keys = sorted(group_vectors)
    rng.shuffle(keys)
    # Place larger/rare-class-heavy groups first; minimize normalized class and image deviations.
    keys.sort(key=lambda key: float(np.max(group_vectors[key] / total)), reverse=True)
    current = np.zeros_like(targets)
    assignment = {}
    for key in keys:
        vector = group_vectors[key]
        scores = []
        for split in range(3):
            after = current.copy()
            after[split] += vector
            scores.append(float(np.sum(weights * ((after - targets) / np.maximum(targets, 1)) ** 2)))
        best = int(np.argmin(scores))
        current[best] += vector
        assignment[key] = SPLITS[best]
    # Improve the initial allocation using only whole-group moves. Each accepted move
    # reduces the same objective, including the independent group-count target.
    scale = weights / np.maximum(targets, 1) ** 2
    for _ in range(12):
        moved = False
        for key in keys:
            old = SPLITS.index(assignment[key])
            vector = group_vectors[key]
            residual = current - targets
            removal = float(np.sum(scale[old] * (vector ** 2 - 2 * residual[old] * vector)))
            deltas = [float(np.sum(scale[split] * (vector ** 2 + 2 * residual[split] * vector))) + removal
                      if split != old else 0.0 for split in range(3)]
            best = int(np.argmin(deltas))
            if deltas[best] < -1e-10:
                current[old] -= vector
                current[best] += vector
                assignment[key] = SPLITS[best]
                moved = True
        if not moved:
            break
    return {key: assignment[group] for key, group in groups.items()}, classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cleaned', type=Path, required=True)
    parser.add_argument('--stage2', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    image_header, images = read_rows(args.cleaned / 'clean_images.csv')
    annotation_header, annotations = read_rows(args.cleaned / 'clean_annotations.csv')
    groups, pixels, links = build_groups(images, args.images, args.stage2 / 'duplicate_candidates.csv')
    assignments, classes = allocate(images, annotations, groups, args.seed)
    split_images = [{**row, 'leakage_group': groups[row['image_id']], 'pixel_sha256': pixels[row['image_id']],
                     'split': assignments[row['image_id']]} for row in images]
    group_sets = defaultdict(set)
    pixel_sets = defaultdict(set)
    file_sets = defaultdict(set)
    for row in split_images:
        group_sets[row['leakage_group']].add(row['split'])
        pixel_sets[row['pixel_sha256']].add(row['split'])
        file_sets[row['sha256']].add(row['split'])
    cross_links = [link for link in links if assignments[link['image_id_a']] != assignments[link['image_id_b']]]
    checks = {'cross_split_groups': sum(len(v) > 1 for v in group_sets.values()),
              'cross_split_decoded_pixel_hashes': sum(len(v) > 1 for v in pixel_sets.values()),
              'cross_split_original_file_hashes': sum(len(v) > 1 for v in file_sets.values()),
              'cross_split_similarity_links': len(cross_links)}
    assert all(value == 0 for value in checks.values()), checks
    assert len(assignments) == len(images)
    assert {row['image_id'] for row in annotations} == set(assignments)
    write_rows(args.output / 'image_split_manifest.csv', image_header + ['leakage_group', 'pixel_sha256', 'split'], split_images)
    write_rows(args.output / 'similarity_links.csv', ['image_id_a', 'image_id_b', 'method', 'score'], links)
    stats = {}
    for split in SPLITS:
        subset = [row for row in split_images if row['split'] == split]
        labels = [row for row in annotations if assignments[row['image_id']] == split]
        class_counts = Counter(row['label'] for row in labels)
        write_rows(args.output / f'{split}_images.csv', image_header + ['leakage_group', 'pixel_sha256', 'split'], subset)
        write_rows(args.output / f'{split}_annotations.csv', annotation_header, labels)
        stats[split] = {'image_ids': len(subset), 'annotations': len(labels), 'groups': len({row['leakage_group'] for row in subset}),
                        'class_counts': {label: class_counts[label] for label in classes}}
    assert sum(item['image_ids'] for item in stats.values()) == len(images)
    assert sum(item['annotations'] for item in stats.values()) == len(annotations)
    assert all(count > 0 for item in stats.values() for count in item['class_counts'].values()), 'Missing class in split'
    report = {'seed': args.seed, 'target_fractions': dict(zip(SPLITS, FRACTIONS.tolist())), 'total_images': len(images),
              'total_annotations': len(annotations), 'groups': len(group_sets),
              'largest_group': max(Counter(groups.values()).values()), 'link_counts': dict(Counter(link['method'] for link in links)),
              'checks': checks, 'splits': stats}
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Split verified: {args.report}')


if __name__ == '__main__':
    main()
