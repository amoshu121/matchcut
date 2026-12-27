"""Compare a frozen CLIP classifier with a rank-16 visual adaptation."""
from pathlib import Path
import argparse
import copy
import json
import random

import torch
import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve, accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score)

from .keyframes import Adapter, load_visual


def split_games(rows):
    train_games = sorted({g for _, _, g, sp in rows if sp == 'train'})
    random.Random(121).shuffle(train_games)
    held_out = set(train_games[:10])
    groups = {'train': [], 'valid': [], 'test': []}
    for i, (_, _, g, sp) in enumerate(rows):
        groups['test' if g in held_out else sp].append(i)
    seen = set()
    for ids in groups.values():
        games = {rows[i][2] for i in ids}
        if seen.intersection(games):
            raise ValueError("A match crossed splits")
        seen.update(games)
    return {key: torch.tensor(value) for key, value in groups.items()}


def measure(y, prob, threshold):
    pred = prob >= threshold
    return dict(ap=float(average_precision_score(y, prob)), auc=float(roc_auc_score(y, prob)),
                accuracy=float(accuracy_score(y, pred)), f1=float(f1_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred)), confusion=confusion_matrix(y, pred).tolist())


def fit(visual, x, h, y, groups, tune):
    torch.manual_seed(121)
    net = Adapter()
    params = [{'params': net.head.parameters(), 'lr': .001}]
    if tune:
        params.append({'params': list(net.up.parameters()) + list(net.down.parameters()), 'lr': .0015})
    else:
        net.up.requires_grad_(False)
        net.down.requires_grad_(False)
    opt = torch.optim.AdamW(params, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
    tr, va = groups['train'], groups['valid']
    weight = (1-y[tr]).sum()/y[tr].sum()
    best = -1.
    history = []
    for epoch in range(20):
        net.train()
        losses = []
        for ids in tr[torch.randperm(len(tr))].split(64):
            opt.zero_grad(set_to_none=True)
            logits = net(visual, x[ids], h[ids])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[ids], pos_weight=weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            losses.append(loss.item())
        schedule.step()
        net.eval()
        with torch.no_grad():
            probs = net(visual, x[va], h[va]).sigmoid().numpy()
        ap = float(average_precision_score(y[va], probs))
        history.append(dict(epoch=epoch+1, train_loss=float(np.mean(losses)), validation_ap=ap))
        if ap > best:
            best = ap
            state = copy.deepcopy(net.state_dict())
            chosen = epoch+1
            p, r, thresholds = precision_recall_curve(y[va], probs)
            threshold = float(thresholds[np.argmax((2*p*r/(p+r+1e-9))[:-1])])
        print('adapted' if tune else 'frozen', history[-1], flush=True)
    return dict(adapter=state, threshold=threshold, epoch=chosen, validation_ap=best), history


def run(folder, out):
    torch.set_num_threads(2)
    rows = json.loads((folder/'v3manifest.json').read_text())
    assert len(rows) == len(set(row[0] for row in rows)) == 1799
    groups = split_games(rows)
    y = torch.tensor([float(row[1] in ('Shots on target', 'Goal')) for row in rows])
    x, h = [torch.stack(a) for a in zip(*[torch.load(folder/'vit-b32'/f'{i}.pt', weights_only=True)
                                         for i in range(len(rows))])]
    visual = load_visual(folder)
    out.mkdir(parents=True, exist_ok=True)
    trials = {key: fit(visual, x, h, y, groups, key == 'adapted') for key in ('frozen', 'adapted')}
    chosen = max(trials, key=lambda key: trials[key][0]['validation_ap'])
    torch.save(trials['adapted'][0], out/'keyframes.pt')
    torch.save(trials['frozen'][0], out/'frozen.pt')
    report = dict(selected_by_validation=chosen, splits={})
    for name, idx in groups.items():
        report['splits'][name] = dict(frames=len(idx), positive=int(y[idx].sum()),
                                      games=sorted({rows[i][2] for i in idx}))
    test = groups['test']
    for key, (result, history) in trials.items():
        net = Adapter().eval()
        net.load_state_dict(result['adapter'])
        with torch.no_grad():
            probs = net(visual, x[test], h[test]).sigmoid().numpy()
        scores = measure(y[test].numpy(), probs, result['threshold'])
        print(key, scores)
        report[key] = dict(test=scores, history=history, **{k:v for k,v in result.items() if k!='adapter'})
    (out/'keyframes.json').write_text(json.dumps(report, indent=2), newline='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, default=Path('weights'))
    args = parser.parse_args()
    run(args.data, args.out)
