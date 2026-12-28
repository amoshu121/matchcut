"""Compare temporal convolution with the published 60-game ranker, grouped by match."""
import argparse
from pathlib import Path
import copy
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score
from . import spot


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(64, 64, 3, padding=d, dilation=d),
                               nn.BatchNorm1d(64), nn.GELU(), nn.Dropout1d(.15),
                               nn.Conv1d(64, 64, 1))

    def forward(self, x):
        return self.f(x) + x


class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.BatchNorm1d(256), nn.Conv1d(256,64,1),
                                    nn.BatchNorm1d(64), nn.GELU(), nn.Dropout1d(.2),
                                    *(Block(i) for i in [1,2,4,8,1]),
                                    nn.Conv1d(64, 2, 1))

    def forward(self, x):
        return self.layers(x)


def series(frames):
    if len(frames) % 2:
        frames=np.vstack([frames, frames[-1:]])
    x = frames[:,:256].reshape(-1,2,256).mean(1)
    return torch.as_tensor(x.T.copy(),dtype=torch.float32)


def load(i, h):
    path = spot.ROOT/f'{i:02d}'
    feats = series(np.load(path/f'{h}_ResNET_TF2_PCA512.npy', allow_pickle=False))
    labels = json.loads((path/'Labels-v2.json').read_bytes())['annotations']
    goals, off = [], []
    for item in labels:
        t = float(item['position'])/1000
        if int(item['gameTime'].split(' - ')[0]) != h or not 0 <= t < feats.shape[1]:
            continue
        name = item['label'].lower()
        if name in {'goal','shots on target'}:
            goals.append(t)
        if name == 'shots off target':
            off.append(t)
    times = torch.arange(feats.shape[1])
    target = torch.zeros(2,len(times))
    for t in goals + off:
        target[1,(times-t).abs() <= 2] = 1
    for t in goals:
        target[0,(times-t).abs() <= 2] = 1
    return feats, target, sorted(goals)


def examples(data):
    # Every second contributes once, with a different sequence offset each epoch.
    xs, ys = [], []
    for x, y, _ in data:
        offset = int(torch.randint(128, ()).item())
        pad = (offset, (-(x.shape[1]+offset))%128)
        xs.append(F.pad(x,pad).unfold(1,128,128).transpose(0,1))
        ys.append(F.pad(y,pad,value=-1).unfold(1,128,128).transpose(0,1))
    return torch.cat(xs), torch.cat(ys)


def metrics(data, scores, cut=-np.inf):
    tp = k = total = 0
    games = []
    for j,((_,_,times),z) in enumerate(zip(data,scores)):
        picks=[t for t in spot.peaks(z) if z[t] >= cut]
        hits=sum(spot.matches(picks,times))
        if j%2==0:
            games.append([0,0])
        games[-1][0]+=hits
        games[-1][1]+=len(picks)-hits
        tp+=hits
        k+=len(picks)
        total+=len(times)
    return dict(hits=tp, false_alarms=k-tp, misses=total-tp,
                precision=tp/max(k,1), recall=tp/max(total,1),
                ap=float(average_precision_score(np.concatenate([y[0] for _,y,_ in data]),
                                                 np.concatenate(scores))), per_game=games)


@torch.no_grad()
def predict(net, data, device):
    net.eval()
    return [net(x[None].to(device))[0,0].cpu().numpy() for x,_,_ in data]


def smooth(z):
    return np.convolve(np.pad(z,2,mode='edge'),[.08,.22,.4,.22,.08],mode='valid')


def old(ids):
    params = np.load(spot.MODEL,allow_pickle=False)
    return [spot.predict(spot.half(i,h,True)[0],params) for i in ids for h in (1,2)]


def train(out, epochs=18):
    torch.manual_seed(121)
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    trainset=[load(i,h) for i in range(36) for h in (1,2)]
    valid=[load(i,h) for i in range(36,48) for h in (1,2)]
    model=Sequence().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    best=-1
    history=[]
    for epoch in range(epochs):
        model.train()
        xs,ys=examples(trainset)
        for idx in torch.randperm(len(xs)).split(40):
            x,y=xs[idx].to(device),ys[idx].to(device)
            opt.zero_grad(set_to_none=True)
            logits=model(x)
            bce=F.binary_cross_entropy_with_logits(logits,y.clamp_min(0),reduction='none',
                                                    pos_weight=x.new_tensor([22,12])[None,:,None])
            loss=((bce[:,0]+.4*bce[:,1])*(y[:,0]>=0)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        scheduler.step()
        preds=predict(model,valid,device)
        report=metrics(valid,preds)
        history.append(report['ap'])
        print('Epoch',epoch+1,'validation AP',report['ap'],'hits',report['hits'],flush=True)
        if report['ap']>best:
            best=report['ap']
            chosen=epoch+1
            state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    # Select the score combination on validation halves only.
    def options(data,ids):
        a=old(ids)
        b=predict(model,data,device)
        return [[smooth((1-w)*i + w*j) for i,j in zip(a,b)] for w in (0,.25,.5,.75,1)]
    choices=options(valid,range(36,48))
    index=max(range(len(choices)),key=lambda j:metrics(valid,choices[j])['ap'])
    z=choices[index]
    # Reduce the number of proposals by up to 50% while preserving 85% of validation hits.
    ref=metrics(valid,z)
    vals=np.array([p[t] for p in z for t in spot.peaks(p)])
    cuts=np.unique(np.quantile(vals,np.linspace(0,.5,21)))
    threshold=max(float(c) for c in cuts if metrics(valid,z,c)['hits']>=.85*ref['hits'])
    test=[load(i,h) for i in range(48,60) for h in (1,2)]
    predicted=options(test,range(48,60))[index]
    report=dict(epoch=chosen,validation_ap=history,weight=index/4,cut=threshold,
                previous=metrics(test,old(range(48,60))),same_budget=metrics(test,predicted),
                selective=metrics(test,predicted,threshold))
    out.mkdir(parents=True,exist_ok=True)
    print(report,flush=True)
    torch.save(dict(state=model.cpu().state_dict(),weight=index/4,cut=threshold),out/'sequence.pt')
    (out/'sequence.json').write_text(json.dumps(report,indent=2)+'\n',newline='\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('weights'))
    args=p.parse_args()
    train(args.out)
