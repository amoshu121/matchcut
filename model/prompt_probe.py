"""Measure what natural-language CLIP prompts add to the exact same image features."""
from pathlib import Path
import argparse
import json
import torch
import numpy as np
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from .train_keyframes import split_games, measure

ACTIONS = [
    "the ball crossing the goal line into the net",
    "the goalkeeper saving a shot on target",
    "a striker shooting the ball directly at the goal",
    "a shot missing the goal and going wide of the post",
    "a high cross into a crowded penalty box",
    "a defender clearing the ball away from the goal",
    "a player fouling an opponent during a tackle",
    "a corner kick from the corner flag",
    "players passing the ball near midfield",
    "the ball going out over the touchline",
    "a referee stopping play for offside",
    "a goalkeeper taking a goal kick",
]
CONTEXTS = ("a TV broadcast of a soccer game showing {}.",
            "a wide angle photo of a football match with {}.",
            "a still frame of {} in professional soccer.")


@torch.no_grad()
def prototypes(model, device):
    import clip
    tokens = clip.tokenize([p.format(a) for a in ACTIONS for p in CONTEXTS]).to(device)
    v = F.normalize(model.encode_text(tokens).float(), dim=-1)
    return F.normalize(v.view(len(ACTIONS), len(CONTEXTS), -1).mean(1), dim=-1)


def operating_point(y, prob, floor=.70):
    """Maximize validation precision while maintaining the requested recall."""
    p, r, t = precision_recall_curve(y, prob)
    ids = np.where(r[:-1] >= floor)[0]
    return float(t[ids[np.argmax(p[ids])]])


def fit_probe(X, y, splits):
    tr, va = splits['train'], splits['valid']
    model = LogisticRegression(C=1, class_weight="balanced", max_iter=500)
    model.fit(X[tr], y[tr])
    logits = model.decision_function(X)
    return logits, operating_point(y[va], logits[va])


def run(folder, out):
    import clip
    rows = json.loads((folder/'v3manifest.json').read_text())
    splits = {k:v.numpy() for k,v in split_games(rows).items()}
    tr, va, te = (splits[k] for k in ('train', 'valid', 'test'))
    y = np.array([row[1] in ('Shots on target','Goal') for row in rows], dtype=int)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, _ = clip.load("ViT-B/32", device=device, download_root=str(folder))
    cls = torch.stack([torch.load(folder/'vit-b32'/f'{i}.pt', weights_only=True)[0] for i in range(len(rows))])
    with torch.no_grad():
        v = model.visual
        x = F.normalize((v.ln_post(cls.to(device, dtype=v.proj.dtype)) @ v.proj).float(), dim=-1)
        text = prototypes(model, device)
        sims = (x @ text.T).cpu().numpy()
        x = x.cpu().numpy()
    zero = sims[:,:3].max(1) - sims[:,3:].max(1)
    # Fit centering/scaling on training only. Give both feature blocks unit RMS norm.
    def normal(a):
        c = a-a[tr].mean(0)
        return c/np.linalg.norm(c[tr],axis=1).mean()
    image, language = normal(x), normal(sims)
    cases = {
        'zero_shot': (zero, operating_point(y[va], zero[va])),
        'image': fit_probe(image, y, splits),
        'image_with_text': fit_probe(np.column_stack([image, language]), y, splits),
    }
    report = {}
    for name,(scores,t) in cases.items():
        report[name] = dict(validation=measure(y[va],scores[va],t),
                            test=measure(y[te],scores[te],t), threshold=t)
        print(name, report[name], flush=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2)+'\n',newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('--out',type=Path,default=Path('weights/prompts.json'))
    args=p.parse_args()
    run(args.data, args.out)
