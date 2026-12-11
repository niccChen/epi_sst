# EPI-SST model code

This compact package contains the main EPI-SST implementation, Gaussian
training/evaluation entry points, and selected configurations used in the
paper. It contains no precomputed predictions, datasets or checkpoints.
Baseline implementations, plotting, ablation/intervention analysis and the
12-season rolling-evaluation pipeline are not included.

## Setup and data processing

Use Python 3.10+ and install `pip install -r requirements.txt`. Run commands
from this directory. No raw or processed data files are distributed.

`src/data_processing/prepare_epilearn.py` reconstructs the four main benchmarks from the
EpiLearn serialized source files `COVID_hosp_icu.pt`, `COVID_cases_deaths.pt`,
and `Tycho_v1.0.0.pt`. Put them under `data/raw/epilearn/` and run:

```sh
python src/data_processing/prepare_epilearn.py --raw-root data/raw/epilearn --output-dir data
```

`src/data_processing/selection_manifest.yaml` is required metadata, not a dataset. It records
source-file SHA256 hashes, selected features, region cohorts, interpolation,
flat-tail trimming, chronological 70/10/20 splits, training-only normalization
and window construction. Use the recorded raw-file versions for exact input
reconstruction. If an output already exists, the main builder checks exact
tensors, normalization and split boundaries instead of overwriting it.

For the WILI abnormal-season input, put the original ILINet export at
`data/raw/wili/ILINet.csv`, then construct the held-out season and align windows:

```sh
python src/data_processing/build_wili_bundles.py --csv_path data/raw/wili/ILINet.csv --output_dir data/wili_base --context_len 8 --pred_len 4 --holdout_season 2019/20
python src/data_processing/build_wili.py --base_bundle data/wili_base/wili_national_holdout_2019_20_L8_H4_perregion.pt --csv_path data/raw/wili/ILINet.csv --output_path data/wili_aligned_full/wili_national_holdout_2019_20_L8_H4_epifnpaxis_h3_fullaligned.pt --horizon 3
```

The outputs match the paths in the provided model configurations. WILI's
paper case uses 33 aligned h=3 targets from 2019-W40 through 2020-W20. Newer
surveillance exports may contain revisions and need not rebuild identical data.

Main source provenance is EpiLearn (https://github.com/Emory-Melody/EpiLearn),
with WHO hospital admissions, JHU CSSE COVID deaths and Project Tycho Measles/
Mumps surveillance data. WILI comes from CDC ILINet. See the extended paper,
Appendices A--C: https://arxiv.org/abs/2611.20352 . Original provider attribution
and data-use terms apply; obtain raw files from their respective sources.

Builders generate `X/Y_train`, `X/Y_val`, `X/Y_test`, region-ID arrays,
`norm_stats` and `meta`. Surveillance tensors have shape [windows,context,1]
and targets [windows,horizon,1] before the model's feature preparation.

## Selected settings

| Dataset | L | H | Learning rate | lambda_sigma | variance_reg_m | Epoch limit |
|---|---:|---:|---:|---:|---:|---:|
| Hospital admissions | 12 | 8 | 0.001 | 0.0355555555555 | -11.0 | 100 |
| COVID deaths | 12 | 8 | 0.0003 | 0.001 | -0.785 | 100 |
| Measles | 12 | 8 | 0.0005 | 0.5 | -8.25 | 100 |
| Mumps | 12 | 8 | 0.0005 | 0.5 | -6.75 | 100 |
| WILI abnormal-season case | 8 | 4 | 0.002 | 0.010 | -2.0 | 60 |

The paper rounds the Hospital penalty weight to 0.036; the YAML retains the
run value. Main benchmarks use d_model=64, 4 heads, 2 layers, evidence width
32, patch length 4, stride 2, feed-forward multiplier 4, dropout 0.1, batch
size 32, AdamW with zero weight decay, and patience 10 on validation total
loss. WILI uses evidence width 128 (`d_z_ratio=2`), patch length 3, stride 1,
feed-forward multiplier 2, dropout 0.05, and validation MSE for early stopping.
The sigma-head learning-rate ratio is 0.131687242798 times the base rate.

Both settings use K=Kd=6, R bounds [0.1,4], log-R step cap 0.7, incidence and
observation correction caps 0.3, and fixed kernels proportional to
j*exp(-j/2), j=1,...,6. Configurations hold dataset-specific settings; shared
defaults are in `src/episst/training/pipeline_config.py` and the model builder.

## Train and evaluate

```sh
python scripts/train.py --config configs/main/hospital.yaml --run_name hospital_s42 --seed 42
python scripts/evaluate.py --config configs/main/hospital.yaml --run_name hospital_s42 --split test
```

Repeat with seeds 42--46 and the appropriate main YAML. Use seeds 42--44
with `configs/wili/episst_l8_h4_seed42.yaml` for the abnormal-season case.
The command-line seed overrides the YAML seed. `EPISST_DEVICE=cpu` selects
CPU; full paper training used CUDA. By default, do not override the sigma-head
learning-rate ratio or disable recorded feature augmentation.

Training writes `checkpoints/<run_name>/best_model.pt` and `hparams.yaml`.
Test evaluation writes `y_pred.npy`, `y_true.npy`, `y_logvar.npy`, and
`eval_global_normalized.json` in the run directory. These are newly generated
outputs, not arrays distributed in this package.

## Match the paper's scoring scopes

`eval_global_normalized.json` pools ALL forecast horizons. Its global values
are not the Table 1/2 entries directly.

- Table 1: reshape each seed's generated arrays to [windows,8], select Python
  columns `1:8` (h=2:8), and pool all selected windows/horizons for RMSE/MAE.
- Table 2: select Python column 3, 4 or 5 (h=4,5,6) separately, pool windows,
  and compute Gaussian CRPS, CS and LS with the evaluator's definitions.
  Numerical evaluation clips log-variance to [-10,2]; CS averages central
  coverage error at confidence levels 0.01,...,0.99, and LS uses a +/-0.3
  normalized target bin with probability floor 1e-10.
- Compute metrics independently for each seed, then report the mean and
  sample SD (`ddof=1`) over the five seed metrics. Do not average predictions
  across seeds before scoring.

For example, Table 1 point metrics for a single generated run:

```python
import numpy as np
from pathlib import Path
run = Path('checkpoints/hospital_s42')
y = np.load(run / 'y_true.npy').reshape(-1, 8)
mu = np.load(run / 'y_pred.npy').reshape(-1, 8)
error = mu[:, 1:8] - y[:, 1:8]
rmse = np.sqrt(np.mean(error**2))
mae = np.mean(np.abs(error))
```

The default main-table protocol preserves the original Gaussian forecasts.
The historical one-hot feature preparation is retained for compatibility
with the main experiment checkpoints; it is not a learned region embedding.
The supplementary nonnegative-output comparison is not included.

The WILI YAML specifies its trained model only. The generic evaluator scores
in normalized space; it does not reproduce the paper's raw-scale h=3 WILI
figure/metrics directly. Those require inverse normalization and the common
zero-censored observation transform described in the extended paper, which
is outside this compact package. No nonnegative-emission module is included.
