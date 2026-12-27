"""Follow-up CLIP experiment with auxiliary action labels and train-only centering."""
from pathlib import Path
import json
import argparse
import copy
import torch
import numpy as np
from torch import nn
from sklearn.metrics import average_precision_score, precision_recall_curve
from .train_keyframes import split_games, measure
from .keyframes import Adapter, load_visual


def run(folder, out):
    torch.set_num_threads(2)
    torch.manual_seed(121)
    rows = json.loads((folder/'v3manifest.json').read_text())
    groups = split_games(rows)
    tr, va, te = (groups[k] for k in ('train', 'valid', 'test'))
    classes = ['Shots on target', 'Goal', 'Shots off target', 'Foul', 'Ball out of play', 'Offside']
    category = torch.tensor([classes.index(row[1]) if row[1] in classes else 6 for row in rows])
    y = (category < 2).float()
    x, h = [torch.stack(a) for a in zip(*[torch.load(folder/'vit-b32'/f'{i}.pt', weights_only=True)
                                         for i in range(len(rows))])]
    visual = load_visual(folder)
    mean = (visual.ln_post(x[tr]) @ visual.proj).mean(0)
    net = Adapter()
    aux = nn.Linear(512, 7)
    opt = torch.optim.AdamW([{'params':net.head.parameters(), 'lr': .00045},
                             {'params':aux.parameters(), 'lr': .00075},
                             {'params':list(net.down.parameters())+list(net.up.parameters()), 'lr': .00035}],
                            weight_decay=.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24)
    best = -1.
    history = []

    def project(ids):
        features = visual.ln_post(x[ids] + net.up(net.down(h[ids]))) @ visual.proj
        return net.head[1](net.head[0](features - mean))

    for epoch in range(24):
        net.train()
        losses = []
        for ids in tr[torch.randperm(len(tr))].split(64):
            z = project(ids)
            score = net.head[2](z).flatten()
            # Keep the natural class frequency and use off-target shots as explicit negatives.
            loss = nn.functional.binary_cross_entropy_with_logits(score, y[ids])
            loss = loss + .5*nn.functional.cross_entropy(aux(z), category[ids], label_smoothing=.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            losses.append(loss.item())
        scheduler.step()
        net.eval()
        with torch.no_grad():
            prob = net.head[2](project(va)).flatten().sigmoid().numpy()
        ap = float(average_precision_score(y[va], prob))
        history.append(dict(epoch=epoch+1, train_loss=float(np.mean(losses)), validation_ap=ap))
        if ap > best:
            best = ap
            p, r, t = precision_recall_curve(y[va], prob)
            threshold = float(t[np.argmax((2*p*r/(p+r+1e-9))[:-1])])
            saved = dict(adapter=copy.deepcopy(net.state_dict()), mean=mean, threshold=threshold,
                         validation_ap=best, epoch=epoch+1)
        print(history[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(saved, out/'multitask.pt')
    net.load_state_dict(saved['adapter'])
    with torch.no_grad():
        prob = net.head[2](project(te)).flatten().sigmoid().numpy()
    result = measure(y[te].numpy(), prob, saved['threshold'])
    report = dict(test=result, history=history, epoch=saved['epoch'],
                  validation_ap=best, threshold=saved['threshold'])
    print(result, saved['epoch'], best, saved['threshold'])
    (out/'multitask.json').write_text(json.dumps(report, indent=2), newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('--out', type=Path, default=Path('weights'))
    args = p.parse_args()
    run(args.data, args.out)
