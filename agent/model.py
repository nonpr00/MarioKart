"""CNN por frame + GRU temporal."""
import torch
from torch import nn
from torchvision.models import resnet34, ResNet34_Weights

import common

STEER_BINS = 21
HORIZON = 5        # accion actual + 4 futuras (15 Hz)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class PowerupNet(nn.Module):
    """Lee el icono del arma en el HUD. Entrada: uint8/255 [N,3,28,64]."""
    def __init__(self):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
        self.net = nn.Sequential(block(3, 24), block(24, 48), block(48, 64), nn.Flatten(),
                                 nn.Linear(64 * 3 * 8, 128), nn.ReLU(),
                                 nn.Linear(128, len(common.POWERUPS)))

    def forward(self, x):
        return self.net(x - 0.5)


class Driver(nn.Module):
    def __init__(self, pretrained=False, hidden=384):
        super().__init__()
        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-2])
        # Sin pooling global: la posicion en pantalla (pista, minimapa, HUD) importa.
        cells = (common.HEIGHT // 32) * (common.WIDTH // 32)
        self.neck = nn.Sequential(nn.Conv2d(512, 64, 1), nn.ReLU(), nn.Flatten(),
                                  nn.Linear(64 * cells, 512), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(512, hidden, batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(512 + hidden, 384), nn.ReLU(), nn.Dropout(0.1))
        self.steer = nn.Linear(384, STEER_BINS * HORIZON)
        self.binary = nn.Linear(384, len(common.BINARY))
        self.aux = nn.Linear(384, common.AUX_DIM)
        self.target = nn.Linear(384, 1)      # rival a tiro
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('bins', torch.linspace(-1, 1, STEER_BINS), persistent=False)

    def encode(self, images):
        """images: float [N,3,H,W] en [0,1] -> [N,512]."""
        return self.neck(self.backbone((images - self.mean) / self.std))

    def head(self, features):
        """features: [B,T,512] en orden temporal."""
        memory, _ = self.gru(features)
        x = self.fuse(torch.cat([features[:, -1], memory[:, -1]], dim=1))
        return {'steer': self.steer(x).view(-1, HORIZON, STEER_BINS),
                'binary': self.binary(x), 'aux': self.aux(x),
                'target': self.target(x)[:, 0]}

    def forward(self, clips):
        """clips: [B,T,3,H,W] en [0,1]."""
        b, t = clips.shape[:2]
        return self.head(self.encode(clips.flatten(0, 1)).view(b, t, -1))

    def expected_steer(self, logits):
        return (logits.softmax(-1) * self.bins).sum(-1)
