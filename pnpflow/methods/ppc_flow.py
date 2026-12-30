from functools import lru_cache

import torch

from ._common import bridge_variance, proximal_step


@lru_cache(maxsize=1)
def _squared_norm(degradation, image_shape, device, dtype):
    H, Ht = degradation.H, degradation.H_adj
    rng = torch.Generator(device=device).manual_seed(0)
    v = torch.randn((1, *image_shape), device=device, dtype=dtype, generator=rng)
    for _ in range(30):
        v = Ht(H(v))
        v = v / v.norm().clamp_min(1e-12)
    return float((v * Ht(H(v))).sum() / (v * v).sum())


@torch.no_grad()
def ppc_flow(model, y, degradation, sigma_noise, batch, *, damp, steps=100):
    shape = degradation.H_adj(y).shape
    norm2 = _squared_norm(degradation, shape[1:], y.device, y.dtype)
    delta = 1.0 / steps

    seed = 10_000 * batch + 13
    rng = torch.Generator(device=y.device).manual_seed(seed)
    other = torch.Generator(device=y.device).manual_seed(seed + 7919)
    x = torch.cat(
        [
            torch.randn(shape, device=y.device, dtype=y.dtype, generator=stream)
            for stream in (rng, other)
        ]
    )
    times = y.new_ones(len(x))

    for i in range(steps):
        t = i * delta
        variance = bridge_variance(t)
        w_max = variance * norm2 / (variance * norm2 + sigma_noise**2)
        gain = min(damp * (1 - t), 1.9 / w_max - 1)

        endpoints = x + (1 - t) * model(x, times * t)
        corrected = []
        for m in endpoints.chunk(2):
            y_eff = y + gain * (y - degradation.H(m))
            corrected.append(
                proximal_step(m, y_eff, degradation, sigma_noise, variance)
            )

        noise = torch.randn(shape, device=y.device, dtype=y.dtype, generator=rng)
        x = (t + delta) * torch.cat(corrected) + (1 - t - delta) * torch.cat(
            [noise, -noise]
        )

    return x.reshape(2, *shape).mean(dim=0)
