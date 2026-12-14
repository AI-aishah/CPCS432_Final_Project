"""Saved R3 ordinal head and input transformations, with the inactive GLCM slots zeroed."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Branch(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(width, 128), nn.LayerNorm(128), nn.GELU())


class OrdinalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = 128
        self.score = nn.Linear(128, 1)
        self.raw_gap = nn.Parameter(torch.tensor(0.0))

    @property
    def thresholds(self):
        half = .5 * F.softplus(self.raw_gap.float()) + 1e-6
        return torch.stack((-half, half))

    def forward(self, x):
        half = self.thresholds
        return self.score(x).float() - half


class R3Head(nn.Module):
    def __init__(self, checkpoint, normalization, device):
        super().__init__()
        self.layers = nn.ModuleDict({"deep": Branch(4608), "lbp": Branch(10)})
        self.gate = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 2))
        self.head = OrdinalHead()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("epoch") != 16 or state.get("steps") != 352:
            raise ValueError("Unexpected R3 checkpoint provenance")
        self.load_state_dict(state["state"], strict=True)
        self.norm = torch.load(normalization, map_location="cpu", weights_only=True)
        self.device = device
        self.eval().requires_grad_(False).to(device)

    def forward(self, fused):
        return self.head(fused)

    @torch.inference_mode()
    def predict(self, deep, lbp):
        deep = torch.as_tensor(deep, dtype=torch.float32, device=self.device)
        lbp = torch.as_tensor(lbp, dtype=torch.float32, device=self.device)
        if deep.shape != (1, 4608) or lbp.shape != (1, 10):
            raise ValueError("R3 expects one 4608-dimensional deep vector and one 10-bin LBP vector")
        deep = (deep - self.norm["deep_mean"].to(self.device)) / self.norm["deep_scale"].to(self.device)
        lbp = (lbp - self.norm["lbp_mean"].to(self.device)) / self.norm["lbp_scale"].to(self.device)
        zdeep = self.layers["deep"](deep)
        zlbp = self.layers["lbp"](lbp)
        weights = self.gate(torch.cat((zdeep, zlbp), dim=1)).softmax(1)
        fused = weights[:, :1] * zdeep + weights[:, 1:] * zlbp
        a, b = self(fused).unbind(-1)
        low, high = self.head.thresholds
        log_mid = F.logsigmoid(a) + F.logsigmoid(-b) + torch.log(-torch.expm1(low-high))
        probs = torch.stack((F.logsigmoid(-a), log_mid, F.logsigmoid(b)), -1).exp()
        labels = ((probs.max(1, keepdim=True).values.double()-probs.double()) <= 1e-12).long().argmax(1) + 3
        return probs[0].cpu().numpy(), int(labels.item()), weights[0].cpu().numpy()


def lbp_vector(image):
    from skimage.feature import local_binary_pattern
    pixels = np.asarray(image.convert("L"), dtype=np.uint8)
    pattern = local_binary_pattern(pixels, P=8, R=1, method="uniform")
    counts, _ = np.histogram(pattern.ravel(), bins=np.arange(11))
    if counts.sum() != pixels.size:
        raise ValueError("R3 LBP histogram pixel count mismatch")
    return (counts.astype(np.float32) / float(pixels.size))[None, :]
