import numpy as np
import torch

from .benchmark import SIZES


class Denoising:
    def H(self, x):
        return x

    H_adj = H


class BoxInpainting:
    def H(self, x):
        center = x.shape[-1] // 2
        half = 20 if x.shape[-1] == 128 else 40
        start, end = center - half, center + half
        out = x.clone()
        out[..., start:end, start:end] = 0
        return out

    H_adj = H


class RandomInpainting:
    def __init__(self, device, size):
        rng = np.random.RandomState(42)
        mask = rng.binomial(1, 1 - 0.7, size=(1, 1, size, size))
        self.mask = torch.as_tensor(mask, device=device, dtype=torch.float32)

    def H(self, x):
        return x * self.mask

    H_adj = H


class Superresolution:
    def __init__(self, factor):
        self.factor = factor

    def H(self, x):
        return x[..., :: self.factor, :: self.factor]

    def H_adj(self, y):
        out = y.new_zeros(
            (*y.shape[:2], y.shape[-2] * self.factor, y.shape[-1] * self.factor)
        )
        out[..., :: self.factor, :: self.factor] = y
        return out


class GaussianDeblurring:
    def __init__(self, device, size):
        sigma = 1.0 if size == 128 else 3.0
        axis = torch.arange(-30.0, 31.0)
        x, y = torch.meshgrid(axis, axis, indexing="ij")
        kernel = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
        padded = torch.zeros(1, 3, size, size, device=device)
        padded[..., :61, :61] = kernel / kernel.sum()
        self.transfer = torch.fft.fft2(padded.roll((-30, -30), dims=(-2, -1)))

    def H(self, x):
        return torch.fft.ifft2(torch.fft.fft2(x) * self.transfer).real

    def H_adj(self, y):
        return torch.fft.ifft2(torch.fft.fft2(y) * self.transfer.conj()).real


def operator(problem, device, dataset="celeba"):
    size = SIZES[dataset]
    if problem == "denoising":
        return Denoising()
    if problem == "gaussian_deblurring_FFT":
        return GaussianDeblurring(device, size)
    if problem == "superresolution":
        return Superresolution(2 if size == 128 else 4)
    if problem == "random_inpainting":
        return RandomInpainting(device, size)
    if problem == "inpainting":
        return BoxInpainting()
    raise ValueError(f"Unknown problem: {problem}")
