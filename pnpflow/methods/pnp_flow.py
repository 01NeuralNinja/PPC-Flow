import torch

from ._common import baseline_rng


@torch.no_grad()
def pnp_flow(
    model, y, degradation, sigma_noise, batch, *, num_samples, alpha, steps=100
):
    H, Ht = degradation.H, degradation.H_adj
    rng = baseline_rng(y, batch)
    x = Ht(torch.ones_like(y))
    delta = 1.0 / steps
    times = y.new_ones(len(y))
    noise_var = sigma_noise**2

    for i in range(steps):
        t = times * delta * i
        weight = t.view(-1, 1, 1, 1)
        lr = noise_var * (1 - weight) ** alpha
        z = x - lr * (Ht(H(x) - y) / noise_var)

        total = torch.zeros_like(x)
        for _ in range(num_samples):
            noise = torch.randn(x.shape, device=y.device, dtype=y.dtype, generator=rng)
            state = weight * z + noise * (1 - weight)
            total += state + (1 - weight) * model(state, t)
        x = total / num_samples
    return x
