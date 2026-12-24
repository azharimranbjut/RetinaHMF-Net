"""Batched GPU augmentation and controlled image degradation.

Degradations have a known severity s in [0, 1]. During training the quality head
regresses 1 - s, which replaces quality labels that no public OCT set provides.
Corruption types are split: SEEN types are used for training, UNSEEN types only for
the robustness test, so the test does not reward memorising a corruption.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

SEEN = {"fundus": ("blur", "illumination", "noise"), "oct": ("blur", "attenuation", "speckle")}
UNSEEN = {"fundus": ("haze", "occlusion", "pixelate"), "oct": ("contrast", "shadow", "pixelate")}


class Augmenter:
    """Turns uint8 image batches into normalised network inputs on the GPU."""

    def __init__(self, fundus_size: int, oct_size: int, device: torch.device, seed: int = 0, degrade_prob: float = 0.3) -> None:
        self.size = {"fundus": fundus_size, "oct": oct_size}
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.degrade_prob = degrade_prob
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def __call__(self, images: torch.Tensor, kind: str, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """images uint8 (N,C,H,W) -> normalised float (N,3,S,S) and quality (N,)."""
        x = images.to(self.device, non_blocking=True).float().div_(255.0)
        n = x.shape[0]
        quality = torch.ones(n, device=self.device)
        x = self._geometry(x, kind, train)
        if train:
            x = self._photometry(x, kind)
            hit = self._rand(n) < self.degrade_prob
            if hit.any():
                severity = 0.2 + 0.8 * self._rand(int(hit.sum()))
                x[hit] = degrade(x[hit], kind, severity, SEEN[kind], self.rng)
                quality[hit] = 1.0 - severity
        return self.normalise(x), quality

    def degraded(self, images: torch.Tensor, kind: str, severity: float, types: tuple[str, ...]) -> torch.Tensor:
        """Deterministic test-time corruption of a clean evaluation batch."""
        x = images.to(self.device).float().div_(255.0)
        x = self._geometry(x, kind, train=False)
        s = torch.full((x.shape[0],), severity, device=self.device)
        return self.normalise(degrade(x, kind, s, types, self.rng))

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        return (x.clamp(0, 1) - self.mean) / self.std

    def _rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, device=self.device, generator=self.rng)

    def _uniform(self, n: int, low: float, high: float) -> torch.Tensor:
        return low + (high - low) * self._rand(n)

    def _geometry(self, x: torch.Tensor, kind: str, train: bool) -> torch.Tensor:
        n, size = x.shape[0], self.size[kind]
        if not train:
            if x.shape[-1] == size:
                return x
            return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        limit = 30.0 if kind == "fundus" else 8.0
        angle = self._uniform(n, -limit, limit) * math.pi / 180
        shift = 0.05 if kind == "fundus" else 0.08
        tx, ty = self._uniform(n, -shift, shift), self._uniform(n, -shift, shift)
        scale_x = scale_y = self._uniform(n, 0.9, 1.1)
        if kind == "oct":
            # Scan width and export size differ between OCT classes and devices, so the aspect ratio
            # after resizing is a shortcut for the label unless it is randomised.
            scale_x = scale_x * self._uniform(n, 0.8, 1.25)
        scale_x = scale_x * torch.where(self._rand(n) < 0.5, -1.0, 1.0)
        if kind == "fundus":  # vertical flips are anatomically impossible for B-scans
            scale_y = scale_y * torch.where(self._rand(n) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(angle), torch.sin(angle)
        theta = torch.stack([cos * scale_x, -sin * scale_y, tx, sin * scale_x, cos * scale_y, ty], 1).view(n, 2, 3)
        grid = F.affine_grid(theta, (n, x.shape[1], size, size), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def _photometry(self, x: torch.Tensor, kind: str) -> torch.Tensor:
        n = x.shape[0]
        view = (n, 1, 1, 1)
        x = x * self._uniform(n, 0.8, 1.2).view(view)
        mean = x.mean((1, 2, 3), keepdim=True)
        x = (x - mean) * self._uniform(n, 0.8, 1.2).view(view) + mean
        if kind == "fundus":
            gray = x.mean(1, keepdim=True)
            x = (x - gray) * self._uniform(n, 0.8, 1.2).view(view) + gray
        else:
            x = x.clamp(1e-4, 1.0) ** self._uniform(n, 0.8, 1.25).view(view)
        return x.clamp(0, 1)


def degrade(
    x: torch.Tensor, kind: str, severity: torch.Tensor, types: tuple[str, ...], rng: torch.Generator
) -> torch.Tensor:
    """Apply one randomly chosen corruption type per image at the given severity."""
    choice = torch.randint(len(types), (x.shape[0],), device=x.device, generator=rng)
    out = x.clone()
    for i, name in enumerate(types):
        rows = choice == i
        if rows.any():
            out[rows] = CORRUPTIONS[name](x[rows], severity[rows].view(-1, 1, 1, 1), rng)
    return out.clamp(0, 1)


def _noise(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    return torch.randn(x.shape, device=x.device, generator=rng)


def _axes(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h, w = x.shape[-2:]
    ys = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1)
    xs = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w)
    return ys, xs


def _uniform_like(s: torch.Tensor, rng: torch.Generator, low: float, high: float) -> torch.Tensor:
    return low + (high - low) * torch.rand(s.shape, device=s.device, generator=rng)


def blur(x: torch.Tensor, s: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    n, c, h, w = x.shape
    sigma = (0.3 + 0.014 * h * s).view(n, 1)
    radius = max(3, int(0.04 * h))
    t = torch.arange(-radius, radius + 1, device=x.device).float()[None]
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(c, 0)
    y = F.pad(x.reshape(1, n * c, h, w), (radius,) * 4, mode="replicate")
    y = F.conv2d(y, k.view(n * c, 1, 1, -1), groups=n * c)
    y = F.conv2d(y, k.view(n * c, 1, -1, 1), groups=n * c)
    return y.view(n, c, h, w)


def illumination(x, s, rng):
    ys, xs = _axes(x)
    angle = _uniform_like(s, rng, 0, 2 * math.pi)
    ramp = (torch.cos(angle) * xs + torch.sin(angle) * ys) / math.sqrt(2)
    return x * (1.0 - 0.85 * s * (0.5 + 0.5 * ramp))


def noise(x, s, rng):
    return x + 0.25 * s * _noise(x, rng)


def speckle(x, s, rng):
    return x * (1.0 + 0.9 * s * _noise(x, rng)) + 0.05 * s * _noise(x, rng).abs()


def attenuation(x, s, rng):
    ys, _ = _axes(x)
    depth = torch.exp(-2.5 * s * (0.5 + 0.5 * ys))
    return x * (1.0 - 0.5 * s) * depth + 0.08 * s * _noise(x, rng).abs()


def haze(x, s, rng):
    veil = x.mean((1, 2, 3), keepdim=True) + 0.25
    return x * (1.0 - 0.8 * s) + 0.8 * s * veil


def contrast(x, s, rng):
    mean = x.mean((1, 2, 3), keepdim=True)
    return (x - mean) * (1.0 - 0.85 * s) + mean


def occlusion(x, s, rng):
    ys, xs = _axes(x)
    keep = torch.ones_like(x[:, :1])
    for _ in range(4):
        cy, cx = _uniform_like(s, rng, -0.7, 0.7), _uniform_like(s, rng, -0.7, 0.7)
        radius = 0.45 * s * _uniform_like(s, rng, 0.6, 1.0)
        keep = keep * ((ys - cy) ** 2 + (xs - cx) ** 2 > radius**2)
    return x * keep


def shadow(x, s, rng):
    _, xs = _axes(x)
    keep = torch.ones_like(x[:, :1])
    for _ in range(3):
        cx = _uniform_like(s, rng, -0.9, 0.9)
        keep = keep * (1.0 - 0.9 * ((xs - cx).abs() < 0.22 * s).float())
    return x * keep


def pixelate(x, s, rng):
    h = x.shape[-1]
    out = []
    for image, level in zip(x, s.flatten().tolist()):
        small = max(8, int(h / (1 + 9 * level)))
        low = F.interpolate(image[None], size=(small, small), mode="bilinear", antialias=True, align_corners=False)
        out.append(F.interpolate(low, size=(h, h), mode="nearest")[0])
    return torch.stack(out)


CORRUPTIONS = {
    f.__name__: f
    for f in (blur, illumination, noise, speckle, attenuation, haze, contrast, occlusion, shadow, pixelate)
}
