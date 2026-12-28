"""Train both CLIP towers with action prompts and export a compact visual classifier."""
import argparse
from pathlib import Path
import json
import os
import random
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import average_precision_score
from .keyframes import preprocess
from .train_keyframes import split_games, measure
from .prompt_probe import operating_point

LABELS = ('Goal','Shots on target','Shots off target','Foul','Ball out of play','Offside')
PROMPTS = (
    'the ball going into the net for a goal',
    'a shot on target stopped by the goalkeeper',
    'a shot flying wide or above the goal',
    'a foul or a tackle between two players',
    'the ball going out of play over a line',
    'an attacker caught offside',
    'a routine set piece, corner, clearance or pass')
TEMPLATES = ('a televised soccer match showing {}.', 'a football broadcast of {}.',
             'a sports photograph of {} in professional soccer.')


class Actions(Dataset):
    def __init__(self, folder, rows, ids, train):
        self.folder, self.rows, self.ids = folder, rows, ids
        self.tf = preprocess()
        if train:
            self.tf = transforms.Compose([transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(.07,.08,.06,.01), self.tf])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        idx = int(self.ids[i])
        label = self.rows[idx][1]
        with Image.open(self.folder/'v3'/f'{idx}.png') as pic:
            x = self.tf(pic.convert('RGB'))
        return x, LABELS.index(label) if label in LABELS else len(LABELS)


def score(logits):
    return logits[:,:2].logsumexp(1) - logits[:,2:].logsumexp(1)


def template_features(net, tokens):
    return F.normalize(F.normalize(net.encode_text(tokens.flatten(0,1)).float(),dim=-1)
                       .reshape(len(TEMPLATES),len(PROMPTS),-1).mean(0),dim=-1)


def objective(net, image, y, prompt):
    # Multiple examples in a batch can have the same label. Align to class
    # prototypes, not to a one-to-one pairing of frames and repeated captions.
    visual = F.normalize(net.encode_image(image).float(),dim=-1)
    text = F.normalize(net.encode_text(prompt).float(),dim=-1)
    logits = net.logit_scale.exp().clamp(max=100) * (visual @ text.T)
    target = (y < 2).float()
    binary = F.binary_cross_entropy_with_logits(score(logits).float(), target)
    return F.cross_entropy(logits.float(), y, label_smoothing=.03) + .6*binary


@torch.no_grad()
def evaluate(net, tokens, loader, device):
    net.eval()
    text = template_features(net, tokens)
    scores, labels = [], []
    for x,y in loader:
        logits = net.logit_scale.exp().clamp(max=100) * (
            F.normalize(net.encode_image(x.to(device)).float(),dim=-1) @ text.T)
        scores.append(score(logits).cpu())
        labels.append(y < 2)
    return torch.cat(labels).int().numpy(), torch.cat(scores).numpy(), text


def save(obj, path):
    tmp = path.with_suffix('.partial')
    torch.save(obj, tmp)
    os.replace(tmp,path)


def main(folder, out, epochs, batch, workers):
    import clip
    if not torch.cuda.is_available():
        raise SystemExit("Select a GPU runtime before launching full fine-tuning")
    device = 'cuda'
    torch.manual_seed(121)
    random.seed(121)
    rows = json.loads((folder/'v3manifest.json').read_text())
    splits = split_games(rows)
    if len(rows)!=1799 or len(splits['test'])!=320:
        raise ValueError('Expected the pinned SoccerNet V3 release')
    out.mkdir(exist_ok=True,parents=True)
    loaders = {k:DataLoader(Actions(folder,rows,v,k=='train'),batch_size=batch,
                            shuffle=k=='train',num_workers=workers,pin_memory=True)
               for k,v in splits.items()}
    net,_ = clip.load('ViT-B/32',device='cpu',download_root=str(folder))
    net = net.float().to(device).requires_grad_(True)
    tokens = torch.stack([clip.tokenize([fmt.format(p) for p in PROMPTS]) for fmt in TEMPLATES]).to(device)
    visual = list(net.visual.parameters())
    ids = {id(p) for p in visual}
    opt = torch.optim.AdamW([dict(params=visual,lr=2e-6),
                             dict(params=[p for p in net.parameters() if id(p) not in ids],lr=5e-7)],
                            weight_decay=.02,foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    scaler = torch.amp.GradScaler("cuda")
    start, best, history = 0, -1., []
    last, checkpoint = out/'last.pt', out/'joint.pt'
    if last.exists():
        pack=torch.load(last,map_location='cpu',weights_only=True)
        if pack['epochs'] != epochs or pack['batch'] != batch:
            raise ValueError('Choose a new output directory for a different schedule')
        net.load_state_dict(pack['net'])
        opt.load_state_dict(pack['opt'])
        schedule.load_state_dict(pack['schedule'])
        scaler.load_state_dict(pack['scale'])
        start, best, history = pack['epoch'],pack['best'],pack['history']
        torch.set_rng_state(pack['rng'])
        torch.cuda.set_rng_state(pack['cuda_rng'])
        del pack
    for epoch in range(start,epochs):
        net.train()
        total=0.
        for i,(x,y) in enumerate(loaders['train']):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                loss = objective(net,x.to(device),y.to(device),tokens[(epoch+i)%len(tokens)])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            total+=loss.item()
        schedule.step()
        y,z,text=evaluate(net,tokens,loaders['valid'],device)
        ap=float(average_precision_score(y,z))
        threshold=operating_point(y,z,.70)
        event=dict(epoch=epoch+1,loss=total/len(loaders['train']),validation=measure(y,z,threshold),
                   threshold=threshold)
        history.append(event)
        if ap>best:
            best=ap
            # All training is float32 with AMP. Keep the deployment copy compact.
            save(dict(visual={k:v.detach().cpu().half() for k,v in net.visual.state_dict().items()},
                      prototypes=text.cpu(),scale=float(net.logit_scale.detach().exp().clamp(max=100)),
                      epoch=epoch+1,threshold=threshold),checkpoint)
        save(dict(net=net.state_dict(),opt=opt.state_dict(),schedule=schedule.state_dict(),
                  scale=scaler.state_dict(),epoch=epoch+1,epochs=epochs,history=history,best=best,
                  batch=batch,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),last)
        print(json.dumps(event),flush=True)
    del opt,schedule,net
    torch.cuda.empty_cache()
    classifier=JointClassifier(checkpoint,folder).to(device)
    with torch.no_grad():
        labels,values=[],[]
        for x,y in loaders['test']:
            labels.append(y<2)
            values.append(classifier(x.to(device)).flatten().cpu())
    test=measure(torch.cat(labels).int().numpy(),torch.cat(values).numpy(),classifier.logit_threshold)
    print("Test",test,flush=True)
    (out/'joint.json').write_text(json.dumps(dict(test=test,history=history),indent=2))


class JointClassifier(torch.nn.Module):
    def __init__(self,path,cache=None):
        super().__init__()
        from .keyframes import load_visual
        weights=torch.load(path,weights_only=True,map_location='cpu')
        self.visual=load_visual(cache)
        self.visual.load_state_dict(weights['visual'])
        self.register_buffer('prototypes',weights['prototypes'])
        self.scale=weights['scale']
        self.logit_threshold=weights['threshold']
        self.threshold=float(torch.sigmoid(torch.tensor(self.logit_threshold)))
        self.preprocess=preprocess()
        self.eval()

    def forward(self,x):
        v=F.normalize(self.visual(x).float(),dim=-1)
        return score(self.scale*(v @ self.prototypes.T))[:,None]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,default=Path('outputs/joint'))
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    main(args.data,args.out,args.epochs,args.batch,args.workers)
