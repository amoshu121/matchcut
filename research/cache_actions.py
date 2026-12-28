"""Cache the deployment resize once, before random training-time color jitter."""
import argparse
import json
import shutil
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor


def prepare(source, dest):
    manifest = source / "v3manifest.json"
    rows = json.loads(manifest.read_text())
    if source.resolve() == dest.resolve() or len(rows) != 1799:
        raise ValueError("Keep original V3 data and resized data in separate folders")
    (dest / "v3").mkdir(parents=True, exist_ok=True)

    def job(i):
        file = dest / "v3" / f"{i}.png"
        if file.exists():
            return
        with Image.open(source / "v3" / file.name) as im:
            rgb = im.convert('RGB').resize((224, 224), Image.Resampling.BICUBIC)
            tmp = file.with_suffix('.part')
            rgb.save(tmp, format='PNG', compress_level=1)
            tmp.replace(file)

    with ThreadPoolExecutor(2) as workers:
        for i, _ in enumerate(workers.map(job, range(len(rows))), start=1):
            if i % 200 == 0:
                print(i, flush=True)
    shutil.copyfile(manifest, dest / manifest.name)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('dest', type=Path)
    args = p.parse_args()
    prepare(args.source, args.dest)
