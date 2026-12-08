"""Core PyTorch implementation of ReSCOPE for single-frame online adaptation.

The Fourier prompt and BN moment alignment build on VPTTA (Chen et al.,
CVPR 2024). See LICENSE-VPTTA for the upstream notice.
"""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


class _FrameBatchNorm(nn.Module):
    def __init__(self, source, warm_n):
        super().__init__()
        if source.running_mean is None or source.weight is None:
            raise ValueError("Expected affine source BN with running statistics")
        for name in ("running_mean", "running_var", "weight", "bias"):
            self.register_buffer(name, getattr(source, name).detach().clone())
        self.eps = source.eps
        self.warm_n = warm_n
        self.reference = None
        self.loss = None
        self.record = False

    def forward(self, x):
        if x.shape[-2] * x.shape[-1] <= 1:
            raise ValueError("BN moment alignment needs at least two spatial samples")
        if self.record:
            # The normalization clock is always one for ReSCOPE.
            blend = 1.0 / (x.new_tensor(1.0).sqrt() / self.warm_n + 1.0)
            mu = x.mean((0, 2, 3), keepdim=True).detach()
            var = x.var((0, 2, 3), keepdim=True, unbiased=True).detach()
            ref_mu = blend * mu + (1 - blend) * self.running_mean[None, :, None, None]
            ref_var = blend * var + (1 - blend) * self.running_var[None, :, None, None]
            self.reference = (ref_mu.detach(), ref_var.detach())
            self.loss = (
                (ref_mu - x.mean((2, 3), keepdim=True)).abs().mean()
                + (ref_var.sqrt() - x.std((2, 3), keepdim=True, unbiased=True)).abs().mean()
            )
        else:
            if self.reference is None:
                raise RuntimeError("BN prediction requires the current frame's reference")
            ref_mu, ref_var = self.reference

        return ((x - ref_mu) / (ref_var + self.eps).sqrt()
                * self.weight[None, :, None, None] + self.bias[None, :, None, None])


class ReferenceConsistentMeasurement(nn.Module):
    """Wrap a frozen binary segmentation model with a frame-local BN reference."""

    def __init__(self, model, size=(480, 480), window_ratio=0.01, warm_n=5.0):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.size = tuple(size)
        self.window = tuple(max(1, int(n * window_ratio)) for n in self.size)
        self.layers = []

        def replace_bn(module):
            for name, child in list(module.named_children()):
                if isinstance(child, _FrameBatchNorm):
                    raise ValueError("Pass a fresh source model with unmodified BN layers")
                if isinstance(child, nn.BatchNorm2d):
                    layer = _FrameBatchNorm(child, warm_n)
                    setattr(module, name, layer)
                    self.layers.append(layer)
                else:
                    replace_bn(child)

        replace_bn(self.model.encoder)
        if not self.layers:
            raise ValueError("The model encoder must contain trained BatchNorm2d layers")

    @property
    def prompt_size(self):
        return 3 * self.window[0] * self.window[1]

    def _logits(self, image, multiplier):
        h, w = self.size
        ph, pw = self.window
        top, left = h // 2 - ph // 2, w // 2 - pw // 2
        multiplier = F.pad(multiplier.view(1, 3, ph, pw),
                           (left, w - left - pw, top, h - top - ph), value=1.0)
        spectrum = torch.fft.fft2(image, dim=(-2, -1))
        multiplier = torch.fft.ifftshift(multiplier, dim=(-2, -1))
        prompted = torch.fft.ifft2(spectrum * multiplier, dim=(-2, -1)).real
        logits = self.model(prompted)
        if isinstance(logits, dict):
            logits = logits["logits"]
        if logits.ndim != 4 or logits.shape[1] not in (1, 2):
            raise ValueError("Expected one or two spatial segmentation logits")
        if logits.shape[1] == 1:
            logits = torch.cat((torch.zeros_like(logits), logits), dim=1)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite segmentation logits")
        return F.interpolate(logits, size=self.size, mode="bilinear", align_corners=False)

    @contextmanager
    def _frame(self, image, eta):
        if image.shape != (1, 3, *self.size):
            raise ValueError("Expected one RGB frame on the configured input grid")
        self.model.eval()
        for layer in self.layers:
            layer.record = True
        try:
            with torch.enable_grad():
                identity = image.new_ones(self.prompt_size).requires_grad_()
                self._logits(image, identity)
                loss = torch.stack([layer.loss for layer in self.layers]).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite BN alignment loss")
                gradient, = torch.autograd.grad(loss, identity)
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError("Nonfinite prompt gradient")
                measurement = (-eta * gradient).detach()
            for layer in self.layers:
                layer.record = False
                layer.loss = None
            yield measurement
        finally:
            for layer in self.layers:
                layer.record = False
                layer.loss = None
                layer.reference = None

    def measure(self, image, eta=0.03):
        """Compute an identity-start measurement for source calibration."""
        with self._frame(image, eta) as measurement:
            return measurement


def persistent_local_fusion(z, m, V, Q, C, R):
    """Return the retained mean and variance, and the local prompt correction."""
    P = V + Q
    innovation = z - m
    S = P + C + R
    if not torch.isfinite(S).all() or (S <= 0).any():
        raise ValueError("Invalid innovation covariance")
    keep = P / S
    return m + keep * innovation, (1 - keep) * P, (C / S) * innovation


class ReSCOPE(nn.Module):
    """One adaptation step and prediction per unlabeled frame."""

    def __init__(self, measurement, calibration, eta=0.03):
        super().__init__()
        self.rcm = measurement
        self.eta = eta
        device = self.rcm.layers[0].running_mean.device
        for name in ("Q", "C", "R", "s0", "V0"):
            value = calibration[name].detach().to(device=device, dtype=torch.float32).clone()
            if value.shape != (self.rcm.prompt_size,):
                raise ValueError(f"Calibration vector {name} must match the prompt size")
            if not torch.isfinite(value).all() or (name != "s0" and (value < 0).any()):
                raise ValueError(f"Invalid calibration vector {name}")
            self.register_buffer(name, value)
        self.register_buffer("m", self.s0.clone(), persistent=False)
        self.register_buffer("V", self.V0.clone(), persistent=False)

    @torch.no_grad()
    def reset(self):
        """Call at the start of an independent stream."""
        self.m.copy_(self.s0)
        self.V.copy_(self.V0)

    def step(self, image):
        """Return [1, 2, H, W] probabilities in background/foreground order."""
        with self.rcm._frame(image, self.eta) as z, torch.no_grad():
            m, V, local = persistent_local_fusion(z, self.m, self.V, self.Q, self.C, self.R)
            probability = self.rcm._logits(image, 1 + (m + local)).softmax(1)
            self.m.copy_(m)
            self.V.copy_(V)
        return probability
