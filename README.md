# FLMNet

Official code for **FLMNet: Self-Ensemble Distillation from Masks to Seeds for Single-Tower CTR Prediction** (Yifan Wang, Yifei Du). Under review at ACM Transactions on Information Systems.

FLMNet is a single-tower CTR model. It is trained with a closed-form penalty that stands in for self-ensemble distillation over infinitely many dropout masks, and it can be further distilled from several independently trained seeds. Inference uses one tower and one forward pass.

## Overview

- **Field-local gated tower.** A tower with multiplicative gates conditioned on the unmasked recalibrated input (`fgate`, `fgroups`, `fdepth` in the configs), affine readout, and coordinatewise multiplicative updates, so that the logit mean and variance under random masks have closed forms.
- **Closed-form penalty (FLMNet-CF).** Self-ensemble distillation with $S$ sampled masks regularizes the model through the ambiguity gap over masks. As $S\to\infty$, the intra-tower objective is approximated by a Gaussian surrogate evaluated via 3-point Gauss-Hermite quadrature from the clean logit $\mu$ and the closed-form intra-tower variance $\widehat V = V_{\mathrm{diag}} + V_{\mathrm{off}}$ (masking rate $\rho$). FLMNet-CF adds the linearized field-level variance $V_{\mathrm{fdrop}}$ (parameter $\rho_f$), which penalizes the logit's first-order dependence on individual fields, and evaluates the same penalty at $\widehat V_{\mathrm{total}} = \widehat V + V_{\mathrm{fdrop}}$. Training runs in one deterministic forward pass with no mask sampling:

$$
\mathcal{L} \approx \mathrm{CE}\big(y, \sigma(\mu)\big) + \kappa \Big[ \sum_{i=1}^{n} \nu_i \, \varsigma\big(\mu + \xi_i \sqrt{\widehat V_{\mathrm{total}}}\big) - \varsigma(\mu) \Big],
$$

  where $\varsigma(z)=\log(1+e^z)$ is the softplus, $\xi_i, \nu_i$ are the nodes and weights of $n$-point Gauss-Hermite quadrature ($n = 3$), and $\kappa$ is the penalty strength (`k` in the configs).
- **Cross-seed distillation (FLMNet-KD).** A student is initialized from one FLMNet-CF tower and trained to regress the pooled logit of K = 3 FLMNet-CF towers (itself among them) with an MSE loss. It is evaluated alone, as a single tower.

## Repository layout

```
flmnet/                 Library code
  tower.py              Field-local gated tower and the closed-form penalty
  train.py              Training loop (FuxiCTR-style recipe, EMA, early stopping, distillation)
  datasets.py, data.py  CSV dataset readers (FuxiCTR / BARS preprocessing semantics)
  protocol.py           Protocol checks shared by training and evaluation
  config.py, variant.py Run configuration and recipe-line parsing
  ckpt.py, metrics.py   Checkpoint I/O and AUC / Logloss
configs/                One recipe file per dataset and model: <dataset>_cf.txt, <dataset>_kd.txt
  tag_map.tsv           The ten recipes and the run directory name each one produces
scripts/
  launch.py             Train every run of a recipe file
  dump_teacher.py       Pool K checkpoints into teacher logits for distillation
  make_fork_snapshot.py Prepare the checkpoint a student is initialized from
  reveal_test.py        Evaluate fixed checkpoints on the test split, once each
  verify_data.py        Check dataset files against data/MD5SUMS
supplement/             Online supplement of the paper (PDF and Markdown): experimental details, Supplement S1-S6
data/
  MD5SUMS               Checksums of the dataset files
  dataset_configs/      BARS dataset configs (Avazu_x1, Frappe_x1, KKBox_x1)
  build_avazu_x1r.py    Re-split of Avazu_x1 (validation and test)
  build_ml1m.py         Build the ML-1M train/valid/test files
tests/                  Unit tests (pytest)
```

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/ivanna10240823-rgb/flmnet.git
cd flmnet
pip install -e .          # add ".[dev]" for pytest and ruff
```

Dependencies are numpy (>=1.24), torch (>=2.1), scikit-learn (>=1.3) and pyarrow (>=14). `pip` installs the default PyTorch build; to match your CUDA version, install PyTorch first following https://pytorch.org/get-started/locally/ and then run `pip install -e .`.

## Data preparation

The datasets are not distributed with this repository. Download them from their original sources and follow the original licenses. Put all datasets under one `<root>` directory with the sub-directory names below, which are the names used in `data/MD5SUMS`. Training reads `train.csv` and `valid.csv`; `test.csv` is read only by `scripts/reveal_test.py`.

| Dataset | Directory | Source | Preparation |
|---|---|---|---|
| Criteo | `criteo_x1` | BARS Criteo_x1 (https://github.com/reczoo/BARS) | Extract `train.csv`, `valid.csv`, `test.csv` |
| Avazu | `avazu_x1r` | BARS Avazu_x1 (same site) | Extract into `<root>/avazu_x1`, then re-split (below) |
| KKBox | `kkbox` | BARS KKBox_x1 (same site) | Extract `train.csv`, `valid.csv`, `test.csv` |
| Frappe | `frappe` | BARS Frappe_x1 (same site) | Extract `train.csv`, `valid.csv`, `test.csv` |
| MovieLens-1M | `ml1m` | GroupLens, https://files.grouplens.org/datasets/movielens/ml-1m.zip | Build with `data/build_ml1m.py` (below) |

The BARS dataset configs we use are in `data/dataset_configs/`; the header of each file gives the original URL.

```bash
# Avazu: keep the Avazu_x1 training file, re-split validation and test (seed 20260929)
python data/build_avazu_x1r.py --src <root>/avazu_x1 --dst <root>/avazu_x1r

# MovieLens-1M: checks the zip md5, then writes train/valid/test.csv and MD5SUMS
python data/build_ml1m.py --zip ml-1m.zip --out <root>/ml1m
```

In `avazu_x1r`, `train.csv` is a symbolic link to the original Avazu_x1 file; existing files are not overwritten.

Verify the files before training (exit code 0 means every checksum matches):

```bash
python scripts/verify_data.py --root <root>                      # all known datasets found under <root>
python scripts/verify_data.py --root <root> criteo_x1 avazu_x1r  # selected datasets
python scripts/verify_data.py --data <dir> --dataset frappe      # a single directory
```

By default only `.csv` files are checked; `--all` also checks raw downloads (for example the ML-1M zip, which must then be copied into `<root>/ml1m/`).

## Training

### FLMNet-CF

Each line of a recipe file is one run. The ten recipes are in `configs/`.

| Dataset | Config | L | M | kappa | rho | rho_f | d | Batch size | Stopping | Default seed |
|---|---|---|---|---|---|---|---|---|---|---|
| Criteo | `criteo_cf.txt` | 4 | 5 | 2 | 0.03 | 0.30 | 10 (default) | 4096 (default) | cosine budget, 40 epochs, P=2 | 110000 |
| Avazu | `avazu_cf.txt` | 3 | 5 | 0.25 | 0.05 | 0.10 | 10 | 4096 | cosine budget, 20 epochs, P=2 | 110000 |
| KKBox | `kkbox_cf.txt` | 2 | 5 | 3 | 0.10 | 0.02 | 128 | 10000 | peak LR for 22 epochs, cosine decay over the last 8, no early stopping | 110000 |
| Frappe | `frappe_cf.txt` | 2 | 13 | 1 | 0.10 | 0.05 | 10 | 1024 | FuxiCTR rule, up to 100 epochs | 110008 |
| ML-1M | `ml1m_cf.txt` | 2 | 13 | 1 | 0.10 | 0.02 | 16 | 1024 | FuxiCTR rule, up to 100 epochs | 110000 |

"default" means the value is not written in the recipe and comes from `flmnet/config.py` and `flmnet/protocol.py`. All CF recipes evaluate with an EMA of the weights (`eval_ema`); the horizon differs per dataset and is written in the recipe. The paper reports six seeds per dataset (eight on ML-1M; see Supplement S3, Table S4 of the paper); pass them with `--seeds`.

```bash
python scripts/launch.py --recipe configs/frappe_cf.txt --data <root>/frappe \
    --out runs/frappe_cf --seeds 110008 110009 110010 110011 110012 110013 --device cuda
```

Useful options: `--dry_run` parses the recipe and prints tags and configs without training; `--set KEY=VAL ...` appends tokens to every line (fill placeholders or override keys); `--host_data` keeps the training split in host memory and copies each batch to the device (useful for KKBox and other large datasets).

Output of each run: `runs/<name>/<tag>/run.json` and `ckpt_s<seed>.pt`. `run.json` holds the configuration, the training history and the readings, and a `launch` block with the launch settings. If `eval_ema` is on, the checkpoint stores the EMA weights. A run whose `run.json` already exists is skipped.

### FLMNet-KD

The student is distilled from K = 3 FLMNet-CF towers of the same dataset.

```bash
# 1. Train three CF seeds (see above) and note their checkpoints, e.g. ckpt_s110000.pt, ckpt_s110001.pt, ckpt_s110002.pt

# 2. Dump the teacher logits (pooled over the three checkpoints)
python scripts/dump_teacher.py --data <root>/<dir> --world <dataset> --out zT_k3.pt \
    --ckpt <ckpt1> --ckpt <ckpt2> --ckpt <ckpt3> [--expect-auc X] [--device cuda]

# 3. Make the fork snapshot the student starts from
python scripts/make_fork_snapshot.py --src <cf_ckpt_s<seed>.pt> --dst fork/ckpt_s<seed>_t<step>.pt \
    --best-epoch <best_epoch in run.json> --spe <ceil(n_train / batch_size)>

# 4. Train the student
python scripts/launch.py --recipe configs/<dataset>_kd.txt --data <root>/<dir> --out runs/<dataset>_kd \
    --set teacher=zT_k3.pt fork_from=fork/ckpt_s<seed>_t<step>.pt --seeds <seed>
```

Step 2 writes `zT_k3.pt` (float32, aligned with the training rows) and `zT_k3.json`; each member's validation AUC must be reproduced to within 2e-6, otherwise nothing is written. In step 3, `<step>` is the optimizer step of the fork point (best epoch times steps per epoch). The student recipes use `k=0`, MSE distillation on the teacher logits (`distill=mse`), and `ema=0` (raw weights are evaluated). `<dataset>` and `<dir>` follow the data table above; `--world` takes `criteo_x1`, `avazu_x1r`, `kkbox`, `frappe` or `ml1m`. The student is forked from one of the three teacher members, as in the paper.

## Evaluation

Test data are read by `scripts/reveal_test.py` only, once per checkpoint and without any selection. First write the roster of the checkpoints to be tested, a Markdown file with a single `Test roster` heading followed by a table:

```markdown
## Test roster

| tag | seed | ckpt md5 |
|---|---|---|
| <tag of the run> | 110000 | <md5 of ckpt_s110000.pt> |
```

Then run:

```bash
python scripts/reveal_test.py --roster roster.md --data <root>/<dir> \
    --ckpt <ckpt1> --ckpt <ckpt2> ... --out receipts/ [--ensemble] [--device cuda] [--verify-only]
```

The `--ckpt` files must match the roster exactly. Each checkpoint must first reproduce its recorded validation AUC before test metrics are computed. One receipt per checkpoint is written to `receipts/reveal_<md5>.json`; with `--ensemble`, `reveal_ensemble_<sha256>.json` reports the ensemble that averages the members' logits. An `incomplete` receipt is written before any test computation, and existing receipts are never overwritten, so an interrupted evaluation cannot be re-run in the same directory: use one fresh output directory per evaluation. `--verify-only` performs only the validation check and does not load `test.csv`.

`TEST_READS.md` lists when the test splits were evaluated during the project and what changed in the method afterwards.

## Hardware and runtime

We ran Frappe and ML-1M on a single RTX 3070 (8 GB) with 31 GB of host memory:

| Step | Time |
|---|---|
| Frappe, FLMNet-CF, one seed | about 55-60 s |
| ML-1M, FLMNet-CF, one seed | about 65-70 s |
| Teacher dump (K = 3) | 2-3 s |
| Fork snapshot | 1 s |
| Frappe, FLMNet-KD | 4-5 s |
| Test reveal | 2 s |

Building the KKBox data in memory takes about 14 s and 2.0 GB of RAM. Building Criteo takes about 30 GB of RAM, so 32 GB of host memory is a lower bound for Criteo. On a separate GPU server used for the large datasets, one epoch takes about 172-177 s on Criteo, where a seed stops after 12 epochs (about 35 min), and about 123-149 s on KKBox, where the budget is 30 epochs (about 1 h per seed). Avazu is not benchmarked, and we did not test whether Criteo fits on an 8 GB GPU.

## Reproducibility notes

Seeds fix the initialization and data order, but floating-point results can differ across GPU models, CUDA and PyTorch versions. Expect statistical reproduction (means over seeds within the seed-to-seed noise reported in the paper), not bitwise-identical numbers. The paper reports FLMNet-CF over six seeds (eight on ML-1M) and FLMNet-KD over six students on Criteo and three on the other datasets. `configs/tag_map.tsv` lists the run directory name each recipe produces, and `data/MD5SUMS` pins the dataset files. The test suite runs on CPU: `pytest`.

## Citation

The paper is under review; this entry will be updated.

```bibtex
@article{wang2026flmnet,
  title   = {FLMNet: Self-Ensemble Distillation from Masks to Seeds for Single-Tower CTR Prediction},
  author  = {Wang, Yifan and Du, Yifei},
  journal = {ACM Transactions on Information Systems},
  year    = {2026},
  note    = {Under review}
}
```

## License

Released under the MIT License (see `LICENSE`). Datasets keep their own licenses.

## Acknowledgements

Training recipes, preprocessing semantics and the evaluation protocol follow [FuxiCTR](https://github.com/reczoo/FuxiCTR); datasets, splits, checksums and dataset configs come from [BARS](https://github.com/reczoo/BARS). MovieLens-1M is provided by GroupLens Research. See `NOTICE` for details and licenses.
