"""Crossed source measurements and diagonal scale estimation for CPLF."""

import torch


GAINS = (0.7, 1.0, 1.3)
TRAJECTORY = (0, 0, 1, 1, 2, 2, 1, 0)


def estimate_calibration(measurements):
    """Aggregate measurements of shape [gain, source image, repeat, prompt]."""
    if measurements.ndim != 4 or measurements.shape[0] != len(GAINS):
        raise ValueError("Expected measurements for the three source gain states")
    if min(measurements.shape[1:3]) < 2:
        raise ValueError("Calibration requires multiple source images and repeats")

    values = measurements.double()
    repeats = values.shape[2]
    r = values.var(2, unbiased=True).mean((0, 1))
    scene_means = values.mean(2)
    c = (scene_means.var(1, unbiased=True).mean(0) - r / repeats).clamp_min(0)
    gain_means = scene_means.mean(1)
    q = gain_means[list(TRAJECTORY)].diff(dim=0).square().mean(0)

    def shrink(v):
        return 0.95 * v + 0.05 * v.mean().clamp_min(1e-12)

    return {"Q": shrink(q).float(), "C": shrink(c).float(), "R": shrink(r).float(),
            "s0": gain_means[1].float(), "V0": shrink(gain_means.var(0)).float()}


def calibrate_from_source(measurement, source_images, eta=0.03, repeats=3,
                          noise_std=0.005, seed=42):
    """Measure the supplied normalized source frames at a fixed step size."""
    images = tuple(source_images)
    if len(images) < 2 or repeats < 2:
        raise ValueError("Calibration requires multiple source images and repeats")
    rng = torch.Generator(device=images[0].device).manual_seed(seed)
    values = []
    for gain in GAINS:
        scenes = []
        for image in images:
            mean = image.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
            std = image.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
            pixels = ((image * std + mean) * gain).clamp(0, 1)
            repeated = []
            for _ in range(repeats):
                noise = torch.randn(image.shape, device=image.device, dtype=image.dtype,
                                    generator=rng) * noise_std
                proxy = ((pixels + noise).clamp(0, 1) - mean) / std
                repeated.append(measurement.measure(proxy, eta).cpu())
            scenes.append(torch.stack(repeated))
        values.append(torch.stack(scenes))
    return estimate_calibration(torch.stack(values))
