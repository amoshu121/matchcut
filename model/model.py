import torch

from torch import nn


class FineTunedCLIP(nn.Module):
    def __init__(self, freeze_clip=False, unfreeze_layers=2):
        super().__init__()
        import clip
        self.clip_model, self.preprocess = clip.load("ViT-B/32", device="cpu")
        # Train only the requested image-transformer blocks and the classifier.
        self.clip_model.requires_grad_(False)
        blocks = self.clip_model.visual.transformer.resblocks
        if not freeze_clip and unfreeze_layers > 0:
            for block in list(blocks)[-unfreeze_layers:]:
                block.requires_grad_(True)

        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
        # self.classifier = nn.Sequential(
        #     nn.Linear(512, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 1)
        # )


    def forward(self, x):
        features = self.clip_model.encode_image(x)
        return self.classifier(features.float())
