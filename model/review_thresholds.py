"""Compare F1 vs a precision-weighted review policy, choosing thresholds on validation only."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve
from .train_keyframes import split_games, measure
from .keyframes import Adapter, load_visual


@torch.no_grad()
def run(folder, out):
    rows = json.loads((folder/'v3manifest.json').read_text())
    groups = split_games(rows)
    visual = load_visual(folder)
    y = np.array([int(r[1] in ('Shots on target', 'Goal')) for r in rows])
    report = {}
    for name in ('keyframes', 'multitask'):
        saved = torch.load(out/f'{name}.pt', weights_only=True)
        net = Adapter().eval()
        net.load_state_dict(saved['adapter'])

        def score(ids):
            x, h = [torch.stack(a) for a in zip(*[torch.load(folder/'vit-b32'/f'{int(i)}.pt',
                                                              weights_only=True) for i in ids])]
            z = visual.ln_post(x + net.up(net.down(h))) @ visual.proj - saved.get('mean', 0)
            return net.head(z).flatten().sigmoid().numpy()

        va, te = groups['valid'], groups['test']
        p, r, t = precision_recall_curve(y[va], score(va))
        f = 1.25*p*r/(.25*p + r + 1e-9)
        threshold = float(t[np.argmax(f[:-1])])
        report[name] = dict(threshold=threshold, test=measure(y[te], score(te), threshold))
        print(name, report[name], flush=True)
    (out/'review.json').write_text(json.dumps(report, indent=2), newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('--out', type=Path, default=Path('weights'))
    args = p.parse_args()
    run(args.data, args.out)
