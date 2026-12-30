import argparse
import csv
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pnpflow.benchmark import DIFFUNET, METHODS, TASKS, verify_checkpoint

N_IMAGES = 100


def read_scores(raw):
    scores = []
    for metric in ("psnr", "ssim", "lpips"):
        path = raw / f"final_{metric}.txt"
        lines = path.read_text().splitlines()
        if (
            len(lines) != 2
            or lines[0].split()[:1] != [f"{metric}_rec"]
            or not lines[1].split()
        ):
            raise ValueError(f"Expected summary score in {path}")
        scores.append(float(lines[1].split()[0]))
    return scores


FLOW_ROWS = tuple(name for name in METHODS if name != "ppc_flow")
MODELS = {"pnp_gs": "gradient_step", "pnp_diff": "diffusion"}
COMMON = "eval_split test train False eval True save_results True batch_size_ip 1"
FIELDS = ("dataset", "method", "problem", "n_images", "psnr", "ssim", "lpips")

SETTINGS = {
    "pnp_gs": {
        "denoising": "lr_pnp 1.0 alpha 1.0 algo pgd max_iter 1 sigma_factor 1.0",
        "gaussian_deblurring_FFT": "lr_pnp 2.0 alpha 0.5 algo pgd max_iter 35 sigma_factor 1.8",
        "superresolution": "lr_pnp 2.0 alpha 1.0 algo pgd max_iter 20 sigma_factor 3.0",
        "random_inpainting": "algo hqs max_iter 23",
    },
    "pnp_diff": {
        "denoising": "lmbda 1.0 zeta 1.0",
        "gaussian_deblurring_FFT": "lmbda 1000.0 zeta 1.0",
        "superresolution": "lmbda 100.0 zeta 1.0",
        "random_inpainting": "lmbda 1.0 zeta 1.0",
    },
    "ot_ode": {
        "denoising": "start_time 0.3 gamma gamma_t",
        "gaussian_deblurring_FFT": "start_time 0.4 gamma gamma_t",
        "superresolution": "start_time 0.1 gamma constant",
        "random_inpainting": "start_time 0.1 gamma constant",
        "inpainting": "start_time 0.1 gamma gamma_t",
    },
    "d_flow": {
        "denoising": "lmbda 0.001 alpha 0.1 max_iter 3",
        "gaussian_deblurring_FFT": "lmbda 0.001 alpha 0.1 max_iter 7",
        "superresolution": "lmbda 0.001 alpha 0.1 max_iter 10",
        "random_inpainting": "lmbda 0.01 alpha 0.1 max_iter 20",
        "inpainting": "lmbda 0.001 alpha 0.1 max_iter 9",
    },
    "flow_priors": {
        "denoising": "eta 0.01 lmbda 100",
        "gaussian_deblurring_FFT": "eta 0.01 lmbda 1000",
        "superresolution": "eta 0.1 lmbda 10000",
        "random_inpainting": "eta 0.01 lmbda 10000",
        "inpainting": "eta 0.01 lmbda 10000",
    },
}
AFHQ_OVERRIDES = {
    "pnp_gs": {
        "gaussian_deblurring_FFT": "lr_pnp 2.0 alpha 0.3 algo pgd max_iter 60 sigma_factor 1.8",
        "superresolution": "lr_pnp 2.0 alpha 1.0 algo pgd max_iter 50 sigma_factor 5.0",
    },
    "ot_ode": {"gaussian_deblurring_FFT": "start_time 0.3 gamma gamma_t"},
    "d_flow": {
        "gaussian_deblurring_FFT": "lmbda 0.01 alpha 0.5 max_iter 20",
        "superresolution": "lmbda 0.001 alpha 0.1 max_iter 20",
        "random_inpainting": "lmbda 0.001 alpha 0.1 max_iter 20",
        "inpainting": "lmbda 0.01 alpha 0.1 max_iter 9",
    },
}


def settings(dataset, row, problem):
    if row not in FLOW_ROWS:
        options = SETTINGS[row][problem]
        if dataset == "afhq_cat":
            options = AFHQ_OVERRIDES.get(row, {}).get(problem, options)
        return row, options

    method = row[:-1]
    count = row[-1]
    task = TASKS[dataset][problem]
    if method == "flower":
        return method, f"steps {task.steps} num_samples {count}"
    return (
        method,
        f"steps_pnp {task.steps} num_samples {count} lr_pnp 1.0 alpha {task.alpha}",
    )


def prepare(work, flower, assets, dataset):
    from pnpflow.dataloaders import BenchmarkImages

    data = assets / "data" / dataset
    images = BenchmarkImages(data, dataset)
    shutil.copy2(flower / "main.py", work)
    shutil.copytree(
        flower / "pnpflow",
        work / "pnpflow",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (work / "config").symlink_to(flower / "config", target_is_directory=True)
    (work / "model").symlink_to(assets / "model", target_is_directory=True)
    target = work / "data" / dataset
    target.mkdir(parents=True)
    if dataset == "celeba":
        partition = data / "list_eval_partition.csv"
        if not partition.is_file():
            raise FileNotFoundError(
                f"Flower requires {partition}. Extract list_eval_partition.csv "
                "from the original CelebA archive."
            )
        with partition.open(newline="") as f:
            names = [name for name, split in csv.reader(f) if split == "2"]
        if tuple(names[:N_IMAGES]) != images.filenames:
            raise ValueError(f"Unexpected CelebA test order in {partition}")
        (target / partition.name).symlink_to(partition)
        folder = target / "img_align_celeba"
        folder.mkdir()
        (folder / "img_align_celeba").symlink_to(
            images.directory, target_is_directory=True
        )
    else:
        for split in ("test", "train", "val"):
            (target / split).mkdir()
            (target / split / "cat").symlink_to(
                images.directory, target_is_directory=True
            )
        (work / "data_splits").mkdir()
        (work / "data_splits/400_filenames.txt").write_text(
            "\n".join(images.filenames) + "\n", encoding="utf-8"
        )


def prepare_diffpir_sr(work):
    path = work / "pnpflow/methods/pnp_diff.py"
    source = path.read_text()
    original = """diag = self.degradation.downsampling_matrix
        h_adj_h = torch.matmul(diag.T, diag)
        sol_tmp = 1 / (torch.diag(h_adj_h) * self.norm + 1 / gamma)"""
    replacement = """mask = self.H_adj(torch.ones_like(y))
        sol_tmp = 1 / (mask[0, 0].flatten() * self.norm + 1 / gamma)"""
    if source.count(original) != 1:
        raise ValueError("Expected the DiffPIR SR operator from Flower 9c43cbe3")
    path.write_text(source.replace(original, replacement))


def run(args, dataset, jobs):
    out = args.output / dataset
    summary = out / "flower_baselines.csv"
    if not args.dry_run:
        if summary.exists() or (out / "flower_raw").exists():
            raise FileExistsError(
                f"Flower results already exist in {out}. Choose a new --output."
            )
        for model in {MODELS.get(method, "ot") for _, _, method, _ in jobs}:
            checkpoint = args.assets / "model" / dataset / model / "model_final.pt"
            if model == "diffusion":
                import torch

                checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / DIFFUNET
            verify_checkpoint(checkpoint, dataset, model)

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        if not args.dry_run:
            prepare(work, args.flower, args.assets, dataset)
            if any(
                m == "pnp_diff" and task == "superresolution" for _, task, m, _ in jobs
            ):
                prepare_diffpir_sr(work)
            out.mkdir(parents=True, exist_ok=True)
            with summary.open("x", newline="") as f:
                csv.writer(f).writerow(FIELDS)
        for row, problem, method, options in jobs:
            model = MODELS.get(method, "ot")
            cell = f"dataset {dataset} model {model} problem {problem} method {method}"
            overrides = f"{COMMON} max_batch {N_IMAGES} {cell} {options}".split()
            command = [sys.executable, "main.py", "--opts", *overrides]
            print(shlex.join(command), flush=True)
            if args.dry_run:
                continue
            raw = out / "flower_raw" / row / problem
            raw.mkdir(parents=True)
            target = work / "results" / dataset / model / problem / method / "test"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(raw, target_is_directory=True)
            subprocess.run(command, cwd=work, check=True)
            target.unlink()
            scores = read_scores(raw)
            with summary.open("a", newline="") as f:
                csv.writer(f).writerow((dataset, row, problem, N_IMAGES, *scores))
            print(f"{dataset} {row} {problem}: {scores} -> {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run Flower baselines")
    parser.add_argument(
        "--flower", type=Path, default=Path("../Flower"), help="Flower checkout"
    )
    parser.add_argument(
        "--assets",
        type=Path,
        help="Parent of data/ and model/ (default: Flower checkout)",
    )
    parser.add_argument("--dataset", choices=(*TASKS, "all"), default="celeba")
    rows = (*SETTINGS, *FLOW_ROWS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--method", choices=rows, help="Run only this row")
    group.add_argument(
        "--include-flow",
        action="store_true",
        help="Include Flower and PnP-Flow at K=1,5",
    )
    parser.add_argument("--problem", choices=TASKS["celeba"], help="Run only this task")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without running Flower"
    )
    args = parser.parse_args()
    args.flower = args.flower.expanduser().resolve()
    args.assets = (args.assets or args.flower).expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    selected = rows if args.include_flow else tuple(SETTINGS)
    if args.method:
        selected = (args.method,)
    for dataset in TASKS if args.dataset == "all" else (args.dataset,):
        jobs = [
            (row, problem, *settings(dataset, row, problem))
            for row in selected
            for problem in SETTINGS.get(row, TASKS[dataset])
            if args.problem in (None, problem)
        ]
        if not jobs:
            parser.error("Box inpainting is not supported for PnP-GS or DiffPIR.")
        run(args, dataset, jobs)


if __name__ == "__main__":
    main()
