"""Build an indexed action-only subset from the public V3 image and annotation releases."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
import argparse
import json
import time

HF = 'https://huggingface.co/datasets/'
PHOTOS = HF + 'Voxel51/SoccerNet-V3/resolve/c628eb9acb48b2969e64c8e79744ffe1133c315d/'
LABELS = HF + 'SoccerNet/SN-Labels/resolve/8e01649fe968da9f541c91019b65b3028b2425fc/'


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def game(row):
    return '/'.join([row['league'], row['year'], row['match']])


def prepare(folder):
    (folder/'v3').mkdir(exist_ok=True, parents=True)
    samples = json.loads(fetch(PHOTOS+'samples.json'))['samples']
    games = sorted({game(row) for row in samples})

    def labels(g):
        return json.loads(fetch(LABELS+quote(g+'/Labels-v3.json')))['actions']

    with ThreadPoolExecutor(5) as pool:
        annotations = list(pool.map(labels, games))
    manifest = []
    for row in samples:
        if row['group']['name'] != 'action':
            continue
        i = games.index(game(row))
        name = Path(row['filepath']).stem.split('-')[0]+'.png'
        item = annotations[i][name]
        meta = item['imageMetadata']
        det = row['ground_truth']['detections']
        if det and item['bboxes']:
            x = item['bboxes'][0]['points']['x1']/meta['width']
            if abs(det[0]['bounding_box'][0]-x) >= .0002:
                raise ValueError("Annotation and frame disagree")
        manifest.append([row['filepath'], meta['label'], i, meta['set']])
    if len(manifest) != 1799 or len(games) != 55:
        raise ValueError("Unexpected dataset size")
    (folder/'v3manifest.json').write_text(json.dumps(manifest))

    def download(i):
        path = folder/'v3'/f'{i}.png'
        if not path.exists():
            data = fetch(PHOTOS + quote(manifest[i][0]))
            if not data.startswith(b'\x89PNG'):
                raise ValueError("Expected PNG")
            path.with_suffix('.part').write_bytes(data)
            path.with_suffix('.part').replace(path)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(download, range(len(manifest))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    prepare(p.parse_args().folder)
