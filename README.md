# EPI-SST

This is the codebase for our **AAAI-27** paper:

**EPI-SST: Renewal-Structured State-Space Transformers for Epidemic Forecasting**

[Paper and appendix](https://arxiv.org/abs/2611.20352)

The repository provides the EPI-SST model, data preprocessing, training, and evaluation code.

## 1. Set up the environment

Use **Python 3.10+** and install the dependencies:

```bash
git clone https://github.com/niccChen/epi_sst.git
cd epi_sst

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The original experiments ran on **one NVIDIA RTX A6000 GPU with 48 GB memory**, using Linux 6.8, PyTorch 2.5.1, CUDA 12.1, and cuDNN 9.1. Python 3.11 is compatible with this PyTorch version.

The scripts use CUDA when available. For CPU execution, prefix a command with `EPISST_DEVICE=cpu`.

## 2. Data processing

Data preprocessing files are located in `src/data_processing/`:

| File | Purpose |
|---|---|
| `prepare_epilearn.py` | Preprocess Hospital Admissions, COVID Deaths, Measles, and Mumps. |
| `build_wili_bundles.py` | Construct WILI seasonal splits. |
| `build_wili.py` | Generate the aligned WILI forecast windows. |
| `selection_manifest.yaml` | Record source versions, region selection, and preprocessing settings. |

To preprocess the four main datasets, point `--raw-root` to the directory containing the EpiLearn source files (`COVID_hosp_icu.pt`, `COVID_cases_deaths.pt`, and `Tycho_v1.0.0.pt`):

```bash
python src/data_processing/prepare_epilearn.py \
  --raw-root /path/to/epilearn_files \
  --output-dir data
```

<details>
<summary>WILI preprocessing commands</summary>

Replace `/path/to/ILINet.csv` with your CDC ILINet export.

```bash
python src/data_processing/build_wili_bundles.py \
  --csv_path /path/to/ILINet.csv \
  --output_dir data/wili_base \
  --context_len 8 --pred_len 4 \
  --holdout_season 2019/20

python src/data_processing/build_wili.py \
  --base_bundle data/wili_base/wili_national_holdout_2019_20_L8_H4_perregion.pt \
  --csv_path /path/to/ILINet.csv \
  --output_path data/wili_aligned_full/wili_national_holdout_2019_20_L8_H4_epifnpaxis_h3_fullaligned.pt \
  --horizon 3
```

</details>

## 3. Train a model

For Hospital Admissions with seed 42:

```bash
python scripts/train.py \
  --config configs/main/hospital.yaml \
  --run_name hospital_s42 \
  --seed 42
```

To run another dataset, replace the configuration and choose a distinct run name:

| Dataset | Configuration |
|---|---|
| Hospital Admissions | `configs/main/hospital.yaml` |
| COVID Deaths | `configs/main/deaths.yaml` |
| Measles | `configs/main/measles.yaml` |
| Mumps | `configs/main/mumps.yaml` |
| WILI abnormal season | `configs/wili/episst_l8_h4_seed42.yaml` |

Use seeds **42–46** for the main benchmarks and **42–44** for the WILI case study. Set the seed with `--seed`. Training settings are specified in the YAML configurations, with shared defaults in `src/episst/training/pipeline_config.py`.

Training saves:

```text
checkpoints/hospital_s42/
├── best_model.pt
└── hparams.yaml
```

## 4. Evaluate the trained model

Use the same configuration and run name:

```bash
python scripts/evaluate.py \
  --config configs/main/hospital.yaml \
  --run_name hospital_s42 \
  --split test
```

The run directory will contain the generated predictions (`y_pred.npy`), targets (`y_true.npy`), log-variances (`y_logvar.npy`), and `eval_global_normalized.json`.

**For comparison with the paper:**

- **Table 1:** pool predictions over horizons **2–8** for RMSE and MAE.
- **Table 2:** compute CRPS, CS, and LS separately at horizons **4, 5, and 6**.
- Score each seed independently, then report the mean and sample standard deviation (`ddof=1`).

The default JSON summary pools **all** forecast horizons in normalized space; it is not the Table 1/2 summary directly.

The WILI configuration covers model training. Its raw-scale h=3 scoring additionally requires inverse normalization and the observation transformation described in the appendix. The WILI plotting/scoring pipeline, 12-season rolling study, baseline implementations, and ablation/intervention analyses are not included in this repository. No datasets, pretrained weights, or saved prediction arrays are distributed.
