#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python - "$@" <<'PY'
import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from pnpflow.dataloaders import image_directory, test_filenames, verify_images

parser = argparse.ArgumentParser(description="Prepare the original test JPEGs.")
parser.add_argument(
    "dataset", nargs="?", choices=("celeba", "afhq_cat", "all"), default="celeba"
)
args = parser.parse_args()


def prepare_celeba(root):
    archive = root / "celeba-dataset.zip"
    if not archive.exists():
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "jessicali9530/celeba-dataset",
                "-p",
                str(root),
            ],
            check=True,
        )
    with ZipFile(archive) as source:
        if not (root / "list_eval_partition.csv").exists():
            source.extract("list_eval_partition.csv", root)
        for name in test_filenames("celeba"):
            member = f"img_align_celeba/img_align_celeba/{name}"
            if not (root / member).exists():
                source.extract(member, root)


def prepare_afhq(root):
    archive = root.parent / "afhq.zip"
    if not archive.exists():
        url = "https://www.dropbox.com/s/t9l9o3vsx2jai3z/afhq.zip?dl=1"
        with TemporaryDirectory(dir=root.parent) as temp:
            target = Path(temp) / archive.name
            subprocess.run(
                ["curl", "-fL", "--retry", "3", "-o", str(target), url], check=True
            )
            with ZipFile(target) as source:
                for name in test_filenames("afhq_cat"):
                    source.getinfo(f"afhq/val/cat/{name}")
            target.rename(archive)
    directory = root / "test" / "cat"
    directory.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        for name in test_filenames("afhq_cat"):
            dest = directory / name
            if not dest.exists():
                dest.write_bytes(source.read(f"afhq/val/cat/{name}"))


preparers = {"celeba": prepare_celeba, "afhq_cat": prepare_afhq}
datasets = preparers if args.dataset == "all" else (args.dataset,)
for dataset in datasets:
    root = Path("data") / dataset
    if image_directory(root, dataset) is None:
        root.mkdir(parents=True, exist_ok=True)
        preparers[dataset](root)
    digest = verify_images(root, dataset)
    print(f"Verified 100 {dataset} test images (SHA-256 {digest})")
PY
