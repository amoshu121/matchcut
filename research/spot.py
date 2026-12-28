"""Reproducible offline shot ranking on SoccerNet ResNet PCA features."""
from pathlib import Path
import argparse
import json
import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "data" / "spotting"
MODEL = BASE / "research" / "ranker.npz"
CHANNELS = 128
# Half-open intervals in frames, at two frames per second.
BINS = [(-16, -6), (-6, -2), (-2, 2), (2, 6), (6, 16), (16, 30)]


def design(frames, temporal=True):
    if frames.ndim != 2 or frames.shape[1] != 512 or len(frames) < 2:
        raise ValueError("Expected a 2 Hz [time,512] ResNet PCA matrix")
    x = np.asarray(frames[:, :CHANNELS], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    if not temporal:
        return x[::2]
    # Capture the lead-in, shot, camera cut and reaction. Offline only.
    t = np.arange(0, len(x), 2)
    padded = np.pad(x, ((16, 30), (0, 0)), mode="edge")
    sums = np.vstack((np.zeros(CHANNELS), np.cumsum(padded, axis=0, dtype=np.float64)))
    bins = [(sums[t + b + 16] - sums[t + a + 16]) / (b - a) for a, b in BINS]
    changes = [np.abs(bins[j+1] - bins[j]) for j in [1, 2, 3]]
    return np.column_stack(bins + changes).astype(np.float32)


def peaks(scores, limit=5, spacing=12):
    """Greedy temporal non-maximum suppression at one score per second."""
    keep = []
    for t in np.argsort(-np.asarray(scores), kind="stable"):
        if all(abs(t - other) >= spacing for other in keep):
            keep.append(int(t))
        if len(keep) == limit:
            break
    return keep


def matches(ranked, truth, tolerance=5):
    remaining = list(truth)
    hits = []
    for t in ranked:
        nearest = min(remaining, key=lambda s: abs(s-t), default=None)
        ok = nearest is not None and abs(nearest-t) <= tolerance
        hits.append(ok)
        if ok:
            remaining.remove(nearest)
    return hits


def half(game, h, temporal):
    folder = ROOT / f"{game:02d}"
    frames = np.load(folder / f"{h}_ResNET_TF2_PCA512.npy", allow_pickle=False)
    annotations = json.loads((folder / "Labels-v2.json").read_bytes())["annotations"]
    times = sorted(float(a["position"]) / 1000 for a in annotations
                   if int(a["gameTime"].split(" - ")[0]) == h and
                   a["label"].lower() in {"shots on target", "goal"} and
                   0 <= float(a["position"]) < len(frames) * 500)
    features = design(frames, temporal)
    target = np.zeros(len(features), dtype=bool)
    clock = np.arange(len(features))
    for t in times:
        target |= np.abs(clock - t) <= 2
    return features, target, times


def predict(matrix, weights):
    return matrix @ weights["w"] + float(weights["bias"])


def measure(rows, weights):
    from sklearn.metrics import average_precision_score
    scores, truth, total, hits, picks = [], [], 0, 0, 0
    for x, y, times in rows:
        z = predict(x, weights)
        ranked = peaks(z)
        scores.append(z)
        truth.append(y)
        hits += sum(matches(ranked, times))
        total += len(times)
        picks += len(ranked)
    return dict(ap=float(average_precision_score(np.concatenate(truth), np.concatenate(scores))),
                hits=hits, events=total, picks=picks, precision=hits / picks, recall=hits / total)


def train(temporal):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(121)
    xs, ys = [], []
    for i in range(36):
        for h in (1, 2):
            x, y, _ = half(i, h, temporal)
            select = (rng.random(len(y)) < .14) | y
            xs.append(x[select])
            ys.append(y[select])
    scaler = StandardScaler()
    x = scaler.fit_transform(np.vstack(xs))
    y = np.concatenate(ys)
    val = [half(i, h, temporal) for i in range(36, 48) for h in (1, 2)]
    trials = []
    for c in [0.0001, 0.001, 0.01]:
        model = LogisticRegression(C=c, class_weight="balanced", max_iter=300).fit(x, y)
        w = model.coef_.ravel() / scaler.scale_
        params = dict(w=w, bias=model.intercept_[0] - scaler.mean_ @ w)
        metrics = measure(val, params)
        trials.append((metrics["ap"], c, params))
        print("Validation", temporal, c, metrics, flush=True)
    best, c, weights = max(trials, key=lambda t: t[0])
    del val
    test = [half(i, h, temporal) for i in range(48, 60) for h in (1, 2)]
    metrics = dict(C=c, validation_ap=best, **measure(test, weights))
    print("Test", temporal, metrics, flush=True)
    if temporal:
        np.savez(MODEL, **weights)
        # Only model scores, no video, labels or feature tensors are published.
        names = json.loads((ROOT / "games.json").read_text())
        samples = []
        for j, (x, _, _) in enumerate(test[:6]):
            scores = predict(x, weights)
            samples.append(dict(name=names[48+j//2].split("/")[-1], half=1+j%2,
                                scores=np.round(scores, 5).tolist()))
        folder = BASE / "outputs"
        folder.mkdir(exist_ok=True)
        (folder / "baseline-scores.json").write_text(json.dumps(samples, separators=(",", ":")))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if args.train:
        metrics = {"single_frame": train(False), "temporal": train(True)}
        (BASE / "research" / "results.json").write_text(json.dumps(metrics, indent=2) + "\n")
    elif args.features and args.limit > 0:
        x = design(np.load(args.features, allow_pickle=False))
        scores = predict(x, np.load(MODEL, allow_pickle=False))
        print(*sorted(peaks(scores, args.limit)))
    else:
        parser.error("Choose --train or --features FILE and a positive limit")
