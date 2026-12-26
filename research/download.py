"""Download only public feature tensors and labels. Raw video is never requested."""
import json
import random
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from urllib.request import urlopen

FEATURES = "6e11358b77fc1f94d2d07264bdf4fd6747c60b0c"
LABELS = "8e01649fe968da9f541c91019b65b3028b2425fc"
ROOT = Path(__file__).resolve().parents[1] / "data" / "spotting"


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=75) as f:
                return f.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def prepare():
    def games(repo, revision, suffix):
        url = f"https://huggingface.co/api/datasets/SoccerNet/SN-{repo}/revision/{revision}"
        return {a["rfilename"].rsplit("/", 1)[0] for a in json.loads(fetch(url))["siblings"]
                if a["rfilename"].endswith(suffix)}
    available = sorted(games("Labels", LABELS, "Labels-v2.json") &
                       games("Features", FEATURES, "1_ResNET_TF2_PCA512.npy") &
                       games("Features", FEATURES, "2_ResNET_TF2_PCA512.npy"))
    random.Random(121).shuffle(available)
    return available[:60]


def download(index_game):
    idx, game = index_game
    dest = ROOT / f"{idx:02d}"
    dest.mkdir(exist_ok=True)
    for repo, rev, name in [("Labels", LABELS, "Labels-v2.json"),
                            ("Features", FEATURES, "1_ResNET_TF2_PCA512.npy"),
                            ("Features", FEATURES, "2_ResNET_TF2_PCA512.npy")]:
        file = dest / name
        if not file.exists():
            url = f"https://huggingface.co/datasets/SoccerNet/SN-{repo}/resolve/{rev}/{quote(game)}/{name}"
            data = fetch(url)
            if name.endswith(".npy") and not data.startswith(b"\x93NUMPY"):
                raise ValueError(name)
            if name.endswith(".json"):
                json.loads(data)
            file.with_suffix(".part").write_bytes(data)
            file.with_suffix(".part").replace(file)
    print("Completed", idx, flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "games.json"
    if not manifest.exists():
        manifest.write_text(json.dumps(prepare(), indent=2))
    games = json.loads(manifest.read_text())
    assert len(set(games)) == 60
    with ThreadPoolExecutor(4) as pool:
        results = [pool.submit(download, pair) for pair in enumerate(games)]
        for result in results:
            result.result()
