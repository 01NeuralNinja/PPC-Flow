import torch

from ._common import baseline_rng, bridge_variance, proximal_step


@torch.no_grad()
def flower(model, y, degradation, sigma_noise, batch, *, num_samples, steps=100):
    rng = baseline_rng(y, batch)
    delta = 1.0 / steps
    total = torch.zeros_like(degradation.H_adj(y))
    times = y.new_ones(len(y))

    for _ in range(num_samples):
        x = torch.randn(total.shape, device=y.device, dtype=y.dtype, generator=rng)
        for i in range(steps):
            t = i * delta
            m = x + (1 - t) * model(x, times * t)
            z = proximal_step(m, y, degradation, sigma_noise, bridge_variance(t))
            noise = torch.randn(x.shape, device=y.device, dtype=y.dtype, generator=rng)
            x = (t + delta) * z + (1 - t - delta) * noise
        total += x
    return total / num_samples
