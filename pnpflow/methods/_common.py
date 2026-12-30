import math

import torch


def baseline_rng(y, batch):
    rng = torch.Generator(device=y.device).manual_seed(batch)
    torch.randn(y.shape, generator=rng, device=y.device, dtype=y.dtype)
    return rng


def bridge_variance(t):
    sigma = (1 - t) / math.sqrt(t**2 + (1 - t) ** 2)
    return sigma**2


def proximal_step(m, y, degradation, sigma_noise, variance):
    H, Ht = degradation.H, degradation.H_adj
    precision = 1.0 / variance
    noise_var = sigma_noise**2
    dims = (1, 2, 3)

    def normal(z):
        return Ht(H(z)) / noise_var + z * precision

    rhs = Ht(y) / noise_var + m * precision
    x = m
    r = rhs - normal(x)
    p = r
    r2 = (r**2).sum(dim=dims, keepdim=True)
    for _ in range(50):
        Ap = normal(p)
        step = r2 / (p * Ap).sum(dim=dims, keepdim=True).clamp_min(1e-20)
        x = x + step * p
        r = r - step * Ap
        next_r2 = (r**2).sum(dim=dims, keepdim=True)
        if next_r2.sqrt().max() < 1e-5:
            break
        p = r + (next_r2 / r2.clamp_min(1e-20)) * p
        r2 = next_r2
    return x
