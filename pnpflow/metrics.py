import math

import lpips
import torch
from ignite.metrics import SSIM
from skimage.metrics import peak_signal_noise_ratio


class Metrics:
    def __init__(self, device):
        self.alex = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.ssim = SSIM(data_range=1.0)

    @torch.no_grad()
    def __call__(self, clean, restored):
        ref = (clean + 1) / 2
        rec = (restored + 1) / 2
        lpips_vals = self.alex(2 * ref - 1, 2 * rec - 1, normalize=True).flatten()
        for x, y, lp in zip(ref.cpu(), rec.cpu(), lpips_vals.cpu(), strict=True):
            self.ssim.reset()
            self.ssim.update((y[None], x[None]))
            psnr = peak_signal_noise_ratio(
                x.permute(1, 2, 0).numpy(), y.permute(1, 2, 0).numpy(), data_range=1.0
            )
            scores = (float(psnr), float(self.ssim.compute()), float(lp))
            if not all(map(math.isfinite, scores)):
                raise ValueError("Non-finite image metric")
            yield scores
