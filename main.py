import argparse
import csv
from pathlib import Path
from statistics import fmean

from pnpflow.benchmark import METHODS, METRICS, TASKS


def parse_args():
    parser = argparse.ArgumentParser(description="PPC-Flow inference")
    parser.add_argument("--dataset", choices=(*TASKS, "all"), default="celeba")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="ppc_flow")
    parser.add_argument("--problem", choices=(*TASKS["celeba"], "all"), default="all")
    parser.add_argument(
        "--data",
        type=Path,
        help="One dataset directory, or the data root for --dataset all",
    )
    parser.add_argument("--checkpoint", type=Path, help="OT weights for one dataset")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--save-images", action="store_true", help="Save restored PNGs")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print settings without loading weights or data",
    )
    args = parser.parse_args()
    if args.dataset == "all" and args.checkpoint:
        parser.error("--checkpoint requires a single dataset")
    return args


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    tmp.replace(path)


def evaluate(args, dataset, model, metrics, method, problem):
    import torch
    from torchvision.utils import save_image
    from pnpflow.dataloaders import load_data
    from pnpflow.degradations import operator
    from pnpflow.methods import flower, pnp_flow, ppc_flow

    task = TASKS[dataset][problem]
    op = operator(problem, args.device, dataset)
    if method == "ppc_flow":
        solve, settings = ppc_flow, {"damp": task.strength}
    elif method.startswith("flower"):
        solve, settings = flower, {"num_samples": int(method[-1])}
    else:
        solve, settings = (
            pnp_flow,
            {"num_samples": int(method[-1]), "alpha": task.alpha},
        )

    out = args.output / dataset / problem / method
    if args.save_images:
        out.mkdir(parents=True, exist_ok=True)
    data = args.data or Path("data") / dataset
    if args.data and args.dataset == "all":
        data = args.data / dataset
    loader = load_data(data, batch_size=1, dataset=dataset)
    names = loader.dataset.filenames
    rows = []
    for batch, clean in enumerate(loader):
        clean = clean.to(args.device)
        y = op.H(clean)
        torch.manual_seed(batch)
        y = y + torch.randn_like(y) * task.sigma
        result = solve(model, y, op, task.sigma, batch, steps=task.steps, **settings)
        for i, values in enumerate(metrics(clean, result)):
            name = names[len(rows)]
            rows.append((name, *values))
            if args.save_images:
                save_image((result[i] + 1) / 2, out / Path(name).with_suffix(".png"))
        if len(rows) % 20 == 0:
            print(f"  {len(rows)} / {len(names)} images", flush=True)

    if len(rows) != 100 or len(set(names)) != 100:
        raise RuntimeError(f"Incomplete {dataset} run: {len(rows)} images")
    write_csv(out / "metrics.csv", ("image", *METRICS), rows)
    means = [fmean(col) for col in list(zip(*rows))[1:]]
    print(
        "  " + ", ".join(f"{key}={val:.6f}" for key, val in zip(METRICS, means)),
        flush=True,
    )
    return (dataset, method, problem, len(rows), *means)


def main():
    args = parse_args()
    datasets = TASKS if args.dataset == "all" else (args.dataset,)
    methods = METHODS if args.method == "all" else (args.method,)
    if not args.dry_run:
        for dataset in datasets:
            for method in methods:
                for task in TASKS[dataset]:
                    if args.problem not in ("all", task):
                        continue
                    cell = args.output / dataset / task / method / "metrics.csv"
                    if cell.exists():
                        raise FileExistsError(
                            f"{cell} exists. Choose a fresh --output directory."
                        )
        import torch
        from pnpflow.metrics import Metrics
        from pnpflow.models import load_model

        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit(
                "CUDA is unavailable. CPU random streams differ from the paper."
            )
        if args.device == "cpu":
            print("CPU and CUDA use different random streams. Expect different scores.")
        torch.manual_seed(0)
        torch.backends.cudnn.deterministic = True
        metrics = Metrics(args.device)

    for dataset in datasets:
        if not args.dry_run:
            checkpoint = (
                args.checkpoint or Path("model") / dataset / "ot/model_final.pt"
            )
            model = load_model(checkpoint, args.device, dataset)
        problems = TASKS[dataset] if args.problem == "all" else (args.problem,)
        rows = []
        for method in methods:
            for problem in problems:
                task = TASKS[dataset][problem]
                extra = f" a={task.strength}" if method == "ppc_flow" else ""
                if method.startswith("pnp_flow"):
                    extra = f" alpha={task.alpha}"
                batch = 1
                print(
                    f"{dataset} / {method} / {problem}  T={task.steps} sigma={task.sigma} batch={batch}{extra}",
                    flush=True,
                )
                if not args.dry_run:
                    rows.append(
                        evaluate(args, dataset, model, metrics, method, problem)
                    )
        if rows:
            path = args.output / dataset / f"{args.method}_{args.problem}.csv"
            write_csv(
                path, ("dataset", "method", "problem", "n_images", *METRICS), rows
            )
            print(f"Saved {path}")
            del model


if __name__ == "__main__":
    main()
