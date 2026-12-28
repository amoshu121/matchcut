"""Compare deployment weights at validation-only operating points on identical games."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .keyframes import Adapter, load_visual
from .train_keyframes import measure, split_games
from .prompt_probe import operating_point


def fpr_limit(labels, scores, budget):
    """Retain the highest possible recall without exceeding a negative-frame budget."""
    if not 0 <= budget < 1:
        raise ValueError('Expected a fraction in [0, 1)')
    negatives = np.sort(np.asarray(scores, dtype=np.float32)[np.asarray(labels) == 0])[::-1]
    if not len(negatives) or not np.isfinite(negatives).all():
        raise ValueError('Finite negative scores required')
    # The player accepts ties, so all copies of the first excluded score must stay out.
    boundary = negatives[int(budget * len(negatives))]
    return float(np.nextafter(boundary, np.float32(np.inf)))


def audit(labels, scores):
    va, te = labels['valid'], labels['test']
    v, t = scores['valid'], scores['test']
    result = {}
    for key, threshold in [('recall70', operating_point(va, v, .70)),
                           ('fpr15', fpr_limit(va, v, .15)),
                           ('fpr10', fpr_limit(va, v, .10))]:
        result[key] = dict(threshold=threshold, validation=measure(va, v, threshold),
                           test=measure(te, t, threshold))
    return result


@torch.inference_mode()
def run(folder, weights, joint, report):
    rows = json.loads((folder/'v3manifest.json').read_text())
    ids = {k:v for k,v in split_games(rows).items() if k in ('valid','test')}
    y = np.array([int(r[1] in ('Goal','Shots on target')) for r in rows])
    labels = {k:y[v] for k,v in ids.items()}
    results = {}
    if weights:
        visual = load_visual(folder)
        for name in ('frozen', 'keyframes', 'multitask'):
            saved = torch.load(weights/f'{name}.pt', map_location='cpu', weights_only=True)
            net = Adapter().eval()
            net.load_state_dict(saved['adapter'])
            scores = {}
            for split, indexes in ids.items():
                pairs = [torch.load(folder/'vit-b32'/f'{int(i)}.pt', weights_only=True) for i in indexes]
                x, h = [torch.stack(a) for a in zip(*pairs)]
                z = visual.ln_post(x + net.up(net.down(h))) @ visual.proj - saved.get('mean', 0)
                scores[split] = net.head(z).flatten().sigmoid().numpy()
            results[name] = audit(labels, scores)
        del visual
    if joint:
        from .joint import Actions, JointClassifier
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = JointClassifier(joint, folder).to(device)
        scores = {}
        for split, indexes in ids.items():
            data = Actions(folder, rows, indexes, False)
            batches = DataLoader(data, batch_size=16, num_workers=2)
            scores[split] = torch.cat([model(x.to(device)).flatten().sigmoid().cpu()
                                       for x, _ in batches]).numpy()
        results['joint'] = audit(labels, scores)
    if not results:
        raise ValueError('Pass --joint and/or --weights')
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(results, indent=2)+'\n', newline='\n')
    for name, policies in results.items():
        for key, p in policies.items():
            print(name, key, p['threshold'], p['test']['confusion'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('--weights', type=Path, help='Folder containing the three baselines')
    p.add_argument('--joint', type=Path, help='Full fine-tuning deployment checkpoint')
    p.add_argument('--out', type=Path, default=Path('weights/screening.json'))
    args = p.parse_args()
    run(args.data, args.weights, args.joint, args.out)
