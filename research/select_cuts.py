"""Review candidates from the validated ensemble or regenerate its six demo traces."""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
from . import spot
from .sequence import Sequence, series, smooth, metrics, load


def classifier():
    pack=torch.load(spot.BASE/'weights/sequence.pt',map_location='cpu',weights_only=True)
    net=Sequence().eval()
    net.load_state_dict(pack['state'])
    return net, pack['weight'], pack['cut']


@torch.no_grad()
def score(frames,net,weight):
    old=spot.predict(spot.design(frames),np.load(spot.MODEL,allow_pickle=False))
    new=net(series(frames)[None])[0,0].numpy()
    return smooth((1-weight)*old+weight*new)


def main():
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--features',type=Path)
    group.add_argument('--demo',action='store_true')
    p.add_argument('--selective',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(2)
    net,w,threshold=classifier()
    if args.features:
        z=score(np.load(args.features,allow_pickle=False),net,w)
        print(*sorted(t for t in spot.peaks(z) if not args.selective or z[t]>=threshold))
        return
    games=json.loads((spot.ROOT/'games.json').read_text())
    data, traces, samples=[],[],[]
    for i in range(48,60):
        for h in (1,2):
            path=spot.ROOT/f'{i:02d}'/f'{h}_ResNET_TF2_PCA512.npy'
            z=score(np.load(path,allow_pickle=False),net,w)
            data.append(load(i,h))
            traces.append(z)
            if i<51:
                samples.append(dict(name=games[i].split('/')[-1],half=h,
                                    scores=z.round(7).tolist(),cut=threshold))
    reference=json.loads((spot.BASE/'weights/sequence.json').read_text())
    for key,cut in [('same_budget',-np.inf),('selective',threshold)]:
        m=metrics(data,traces,cut)
        if m['per_game'] != reference[key]['per_game']:
            raise ValueError('Saved network did not reproduce reported peaks')
        print(key,m['hits'],m['false_alarms'])
    (spot.BASE/'docs/scores.json').write_text(json.dumps(samples,separators=(',',':')))


if __name__=='__main__':
    main()
