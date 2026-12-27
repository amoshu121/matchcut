"""Fine-tune the last ViT-B/32 MLP output projection on action frames."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
from torchvision import transforms
from PIL import Image


def preprocess():
    # Retain the goalmouth at either end of the broadcast frame.
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))
    ])


def load_visual(cache):
    if cache and (Path(cache)/"ViT-B-32.pt").exists() and (Path(cache)/"clip_model.py").exists():
        import importlib.util
        import hashlib
        # Standalone OpenAI vision module for machines without a text tokenizer.
        path = Path(cache)/"ViT-B-32.pt"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af":
                raise ValueError("Unexpected CLIP weights")
        source = Path(cache)/"clip_model.py"
        if hashlib.sha256(source.read_bytes()).hexdigest() != "9902cbe5ee90a1da2aa3e6f043e8a23dc1f8831193b963785c9af03d5c7bef2c":
            raise ValueError("Unexpected OpenAI vision module")
        spec = importlib.util.spec_from_file_location("vision", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.build_model(torch.jit.load(str(path), map_location="cpu").state_dict())
        return model.visual.float().eval().requires_grad_(False)
    import clip
    model, _ = clip.load("ViT-B/32", device="cpu", download_root=str(cache) if cache else None)
    return model.visual.eval().requires_grad_(False)


@torch.no_grad()
def extract(visual, batch):
    """Return the CLS token before final normalization and the last MLP activation."""
    values = {}
    def save_input(name):
        def capture(module, args):
            values[name] = args[0].detach()
        return capture
    h = visual.transformer.resblocks[-1].mlp.c_proj.register_forward_pre_hook(save_input("hidden"))
    k = visual.ln_post.register_forward_pre_hook(save_input("residual"))
    try:
        visual(batch)
        return values["residual"].clone(), values["hidden"][0].clone()
    finally:
        h.remove()
        k.remove()


def cache_frames(visual, folder, n, wait):
    dest = folder / 'vit-b32'
    dest.mkdir(exist_ok=True)
    todo = {i for i in range(n) if not (dest / f'{i}.pt').exists()}
    prep = preprocess()
    start = time.monotonic()
    while todo:
        available = [i for i in sorted(todo) if (folder/'v3'/f'{i}.png').exists()][:16]
        if not available:
            if wait and time.monotonic() - start < 1800:
                time.sleep(2)
                continue
            raise FileNotFoundError(f"Missing {len(todo)} action images")
        batch = []
        for i in available:
            with Image.open(folder/'v3'/f'{i}.png') as im:
                batch.append(prep(im.convert("RGB")))
        a, b = extract(visual, torch.stack(batch))
        for index, x, y in zip(available, a, b):
            torch.save((x.clone(), y.clone()), dest/f'{index}.pt')
            todo.remove(index)
        if (n-len(todo)) % 128 < 16:
            print("Encoded", n-len(todo), "of", n, round(time.monotonic()-start), "seconds", flush=True)


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(3072, 16, bias=False)
        self.up = nn.Linear(16, 768, bias=False)
        nn.init.zeros_(self.up.weight)
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Dropout(.25), nn.Linear(512, 1))

    def forward(self, visual, cls, hidden):
        tuned = cls + self.up(self.down(hidden))
        return self.head(visual.ln_post(tuned) @ visual.proj).flatten()


class KeyframeClassifier(nn.Module):
    def __init__(self, file, cache=None):
        super().__init__()
        saved = torch.load(file, map_location='cpu', weights_only=True)
        self.threshold = saved['threshold']
        self.register_buffer("mean", saved.get("mean", torch.zeros(512)))
        self.visual = load_visual(cache)
        self.preprocess = preprocess()
        adapter = Adapter()
        adapter.load_state_dict(saved['adapter'])
        # Merge the trained rank-16 update back into CLIP for inference.
        with torch.no_grad():
            self.visual.transformer.resblocks[-1].mlp.c_proj.weight.add_(
                adapter.up.weight @ adapter.down.weight)
        self.head = adapter.head
        self.eval()

    def forward(self, batch):
        return self.head(self.visual(batch) - self.mean)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('--wait', action='store_true')
    args = p.parse_args()
    manifest = json.loads((args.data/'v3manifest.json').read_text())
    torch.set_num_threads(3)
    cache_frames(load_visual(args.data), args.data, len(manifest), args.wait)
