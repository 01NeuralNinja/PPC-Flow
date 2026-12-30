# PPC-Flow

Official implementation of **Better Trajectories, Not More: Paired Posterior Correction for Flow-Matching Inverse Problems** (ICLR 2027).

![PPC-Flow Figure 1](assets/figure-1.png)

## 1. Setup

```bash
git clone https://github.com/01NeuralNinja/PPC-Flow.git
cd PPC-Flow
conda env create -f environment.yml
conda activate ppcflow
```

Download data and pretrained checkpoints:

```bash
bash download_data.sh all
bash download_models.sh all
```

## 2. Reproducing Results

Run PPC-Flow, Flower, and PnP-Flow across both benchmarks:

```bash
python main.py --dataset all --method all
```

Run PPC-Flow only:

```bash
python main.py --dataset all --method ppc_flow
```

Single dataset / task example:

```bash
python main.py --dataset celeba --method ppc_flow --problem superresolution --save-images
```

Run the remaining baselines (`pnp_gs`, `pnp_diff`, `ot_ode`, `d_flow`, `flow_priors`) using a local [Flower](https://github.com/mehrsapo/Flower) checkout (tested with commit `9c43cbe3`):

```bash
python -m pip install -r requirements-flower.txt
bash download_models.sh all --with-baselines
python scripts/run_flower_baselines.py --flower /path/to/Flower --assets . --dataset all
```

Available options for `main.py`:
- `--dataset`: `celeba`, `afhq_cat`, `all`
- `--problem`: `denoising`, `gaussian_deblurring_FFT`, `superresolution`, `random_inpainting`, `inpainting`, `all`
- `--method`: `ppc_flow`, `flower1`, `flower5`, `pnp_flow1`, `pnp_flow5`, `all`

Per-image metrics and summary tables are saved to `results/`.

## 3. Contact

- Email: `winhappybird@gmail.com`

## License

See [LICENSE](LICENSE).
