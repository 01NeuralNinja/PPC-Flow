import hashlib
from pathlib import Path
from typing import NamedTuple


class Task(NamedTuple):
    sigma: float
    steps: int
    strength: float
    alpha: float


TASKS = {
    "celeba": {
        "denoising": Task(0.20, 100, 2, 0.8),
        "gaussian_deblurring_FFT": Task(0.05, 100, 2, 0.01),
        "superresolution": Task(0.05, 100, 12, 0.3),
        "random_inpainting": Task(0.01, 100, 12, 0.01),
        "inpainting": Task(0.05, 100, 3, 0.5),
    },
    "afhq_cat": {
        "denoising": Task(0.20, 100, 6, 0.8),
        "gaussian_deblurring_FFT": Task(0.05, 500, 12, 0.01),
        "superresolution": Task(0.05, 500, 12, 0.01),
        "random_inpainting": Task(0.01, 200, 12, 0.01),
        "inpainting": Task(0.05, 100, 0, 0.5),
    },
}
SIZES = {"celeba": 128, "afhq_cat": 256}
METHODS = ("ppc_flow", "flower1", "flower5", "pnp_flow1", "pnp_flow5")
METRICS = ("psnr", "ssim", "lpips")
WEIGHTS = {
    "celeba": "a5b8e7f0c96fb7b751f21a085992b6babaf4f1c4083b674495ea6e4cd9cc0a4c",
    "afhq_cat": "c8f1b67c623f9bd4b62ff588b2480873fb5797a75118b2803657fdf134e689af",
}


GRADIENT_WEIGHTS = {
    "celeba": "2986d5443370e9c2fcd2242f6c0c0fc661a180217e5f5ae533648c0b15103146",
    "afhq_cat": "b24b7630de4e15141efafee7dad6d75eb5ea56790b80447dd5a3e6a747861689",
}


DIFFUNET = "diffusion_ffhq_10m.pt"
DIFFUNET_SHA256 = "81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa"


def verify_checkpoint(path, dataset, model="ot"):
    if model == "diffusion":
        expected = DIFFUNET_SHA256
    else:
        expected = {"ot": WEIGHTS, "gradient_step": GRADIENT_WEIGHTS}[model][dataset]
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected {model} checkpoint for {dataset}: {path}")


def test_filenames(dataset):
    if dataset == "celeba":
        return tuple(f"{i:06d}.jpg" for i in range(182638, 182738))
    if dataset == "afhq_cat":
        split = Path(__file__).resolve().parents[1] / "data_splits" / "afhq_cat_100.txt"
        names = tuple(split.read_text(encoding="utf-8").splitlines())
        if len(names) != 100 or len(set(names)) != 100:
            raise ValueError(f"Expected 100 distinct test filenames in {split}")
        return names
    raise ValueError(f"Unknown dataset: {dataset}")
