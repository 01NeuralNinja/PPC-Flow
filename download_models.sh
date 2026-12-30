#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python - "$@" <<'PY'
import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from pnpflow.benchmark import verify_checkpoint, WEIGHTS, DIFFUNET

parser = argparse.ArgumentParser(
    description="Prepare checkpoints for Tables 1 and 2."
)
parser.add_argument(
    "dataset", nargs="?", choices=("celeba", "afhq_cat", "all"), default="celeba"
)
parser.add_argument("--with-baselines", action="store_true", help="Include PnP-GS and DiffPIR")
args = parser.parse_args()

revision = "23f30be9c68eb19054e0e625404b4180e6144c5d"
datasets = WEIGHTS if args.dataset == "all" else (args.dataset,)


def download(dataset, model):
    if model == "diffusion":
        import torch
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / DIFFUNET
        url = f"https://huggingface.co/deepinv/diffunet/resolve/6b0a2cf45decab1f022d22eefe3787d9d515f32b/{DIFFUNET}"
    else:
        checkpoint = Path("model") / dataset / model / "model_final.pt"
        url = f"https://huggingface.co/mehrsapo/flower-weights/resolve/{revision}/{checkpoint.as_posix()}"
    if checkpoint.exists():
        verify_checkpoint(checkpoint, dataset, model)
    else:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=checkpoint.parent) as temp:
            target = Path(temp) / checkpoint.name
            subprocess.run(
                ["curl", "-fL", "--retry", "3", "-o", str(target), url], check=True
            )
            verify_checkpoint(target, dataset, model)
            target.rename(checkpoint)
    print(f"Verified {checkpoint}")


for dataset in datasets:
    download(dataset, "ot")
    if args.with_baselines:
        download(dataset, "gradient_step")
if args.with_baselines:
    download("shared", "diffusion")
PY
