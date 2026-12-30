import hashlib
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .benchmark import SIZES, test_filenames

IMAGE_DIGESTS = {
    "celeba": "e80dca404451fb95be95a2554bd1ad5d6a2fe1a80d728e270299fc5185f839c3",
    "afhq_cat": "bcf6063132b562c3e52c93f098d3660fba759fd56420c2be95437b2189be37b9",
}


def image_directory(data_dir, dataset="celeba"):
    root = Path(data_dir)
    names = test_filenames(dataset)
    if dataset == "celeba":
        candidates = (root / "img_align_celeba" / "img_align_celeba", root)
    else:
        candidates = (root / "test" / "cat", root / "val" / "cat", root)
    for directory in candidates:
        if all((directory / name).is_file() for name in names):
            return directory
    return None


def verify_images(data_dir, dataset="celeba"):
    directory = image_directory(data_dir, dataset)
    if directory is None:
        raise FileNotFoundError(
            f"Expected all 100 {dataset} test images under {data_dir}. "
            f"Run 'bash download_data.sh {dataset}' first."
        )
    manifest = hashlib.sha256()
    for name in test_filenames(dataset):
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        manifest.update(f"{digest}  {name}\n".encode())
    actual = manifest.hexdigest()
    if actual != IMAGE_DIGESTS[dataset]:
        raise ValueError(
            f"{dataset} test images differ from the benchmark in {directory} "
            f"(SHA-256 {actual}). Use the original JPEGs without re-encoding."
        )
    return actual


class BenchmarkImages(Dataset):
    def __init__(self, data_dir, dataset):
        self.digest = verify_images(data_dir, dataset)
        self.directory = image_directory(data_dir, dataset)
        self.filenames = test_filenames(dataset)
        size = SIZES[dataset]
        operations = [transforms.CenterCrop(178)] if dataset == "celeba" else []
        operations.append(transforms.Resize((size, size)))
        self.transform = transforms.Compose(
            operations
            + [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
        )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        with Image.open(self.directory / self.filenames[index]) as image:
            return self.transform(image.convert("RGB"))


def load_data(data_dir, batch_size=1, dataset="celeba"):
    return DataLoader(
        BenchmarkImages(data_dir, dataset), batch_size=batch_size, shuffle=False
    )
