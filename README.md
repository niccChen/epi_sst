# EPI-SST

Code for EPI-SST, including the model, data preprocessing, training, and evaluation.

## Environment

- Linux with an NVIDIA GPU for training; CPU execution is also supported.
- Python 3.10 or newer.
- PyTorch, NumPy, SciPy, pandas, and PyYAML; dependency ranges are listed in `requirements.txt`.

The reference EPI-SST experiments used **one NVIDIA RTX A6000 GPU with 48 GB memory**, Linux 6.8, PyTorch 2.5.1 with CUDA 12.1, and cuDNN 9.1. Use a Python version compatible with the selected PyTorch build; Python 3.11 is suitable for PyTorch 2.5.1.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the following commands from the repository root. The scripts select CUDA when available. Set `EPISST_DEVICE=cpu` to run on CPU.

## Prepare the data

### Four main benchmarks

Obtain the EpiLearn source files `COVID_hosp_icu.pt`, `COVID_cases_deaths.pt`, and `Tycho_v1.0.0.pt`, and place them in `data/raw/epilearn/`.

```bash
python src/data_processing/prepare_epilearn.py \
  --raw-root data/raw/epilearn \
  --output-dir data
```

This builds the Hospital Admissions, COVID Deaths, Measles, and Mumps inputs using the recorded region selection, chronological splits, training-only normalization, and window construction. Source-file hashes and selection settings are in `src/data_processing/selection_manifest.yaml`.

### WILI case study

Place the CDC ILINet export at `data/raw/wili/ILINet.csv`, then run:

```bash
python src/data_processing/build_wili_bundles.py \
  --csv_path data/raw/wili/ILINet.csv \
  --output_dir data/wili_base \
  --context_len 8 --pred_len 4 \
  --holdout_season 2019/20

python src/data_processing/build_wili.py \
  --base_bundle data/wili_base/wili_national_holdout_2019_20_L8_H4_perregion.pt \
  --csv_path data/raw/wili/ILINet.csv \
  --output_path data/wili_aligned_full/wili_national_holdout_2019_20_L8_H4_epifnpaxis_h3_fullaligned.pt \
  --horizon 3
```

Raw data are not included. Use the original source versions to recover the same experimental inputs; later surveillance revisions may change the data. Dataset sources and preprocessing details are described in the [extended paper](https://arxiv.org/abs/2611.20352).

## Train

For example, train the Hospital Admissions model with seed 42:

```bash
python scripts/train.py \
  --config configs/main/hospital.yaml \
  --run_name hospital_s42 \
  --seed 42
```

Use the corresponding configuration for each experiment:

| Experiment | Configuration | Context / horizon | Seeds |
|---|---|---|---|
| Hospital Admissions | `configs/main/hospital.yaml` | 12 / 8 | 42–46 |
| COVID Deaths | `configs/main/deaths.yaml` | 12 / 8 | 42–46 |
| Measles | `configs/main/measles.yaml` | 12 / 8 | 42–46 |
| Mumps | `configs/main/mumps.yaml` | 12 / 8 | 42–46 |
| WILI abnormal season | `configs/wili/episst_l8_h4_seed42.yaml` | 8 / 4 | 42–44 |

The main experiments use AdamW, batch size 32, up to 100 epochs, and early stopping on validation total loss with patience 10. The WILI case study uses up to 60 epochs and early stopping on validation MSE. Model and dataset-specific settings are provided in the YAML files; shared defaults are in `src/episst/training/pipeline_config.py` and the model implementation. The command-line seed overrides the YAML seed.

Each run saves `best_model.pt` and `hparams.yaml` under `checkpoints/<run_name>/`.

## Evaluate

```bash
python scripts/evaluate.py \
  --config configs/main/hospital.yaml \
  --run_name hospital_s42 \
  --split test
```

Evaluation saves the generated predictions, targets, log-variances, and a JSON metric summary in the run directory. No saved prediction arrays or checkpoints are distributed in this repository.

The default JSON summary pools all forecast horizons in normalized space. To match the main tables, score **h=2:8** for Table 1 RMSE/MAE and score **h=4,5,6 separately** for Table 2 CRPS/CS/LS. Compute each seed's metrics first, then report their mean and sample standard deviation (`ddof=1`).

The WILI configuration provides its trained model settings. The paper's raw-scale, three-week-ahead WILI comparison additionally requires inverse normalization and the observation transformation described in the extended paper. Its plotting/scoring pipeline, the 12-season rolling study, baseline implementations, and ablation/intervention analyses are outside this compact repository.
