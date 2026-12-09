# kumo-testing

Proof of concept: NVIDIA's open-source tabular foundation model **[Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular)** running inside Snowflake to forecast **30-minute protein demand** for quick-service restaurants.

The scenario: 3,000 restaurants, 6 proteins (bone-in, spicy bone-in, fillet, tenders, spicy tenders, wings), every 30 minutes from 8am to 8pm. Stores are grouped into 45 clusters of similar restaurants. This mirrors a per-cluster XGBoost/LightGBM setup, so Kumo-Tabular can be compared against it.

## How it differs from LightGBM / XGBoost

| | LightGBM / XGBoost | Kumo-Tabular |
| --- | --- | --- |
| Learning | Trained on your data per cluster | Pre-trained by NVIDIA; reads your history at prediction time (in-context learning) |
| "Model" | Trained weights per cluster | Fixed weights (~250 MB, medium, 62M params) + the history passed in |
| Where compute goes | Training | Inference; history sits in GPU memory |

## Repository layout

```
sql/
  01_synthetic_data.sql      Synthetic data: menu items, 3,000 stores, 45 clusters, calendar, promos, 30-min demand
  02_cluster1_features.sql   Cluster 1 feature tables (C01_TEST, C01_FULL): lags, day-of-week averages, train/val split
jobs/
  job_vram_test.py           GPU memory and runtime as context size grows (Cluster 1)
  job_context_test.py        Accuracy at 100k / 500k / 1M history rows: CRPS, wMAPE, noise floor
  job_register_kumo.py       Pull weights from Hugging Face; register a CustomModel wrapper in the Model Registry
  job_log_native.py          Log Kumo-Tabular natively (unbound) to the Model Registry for SPCS GPU serving
  run_batch_native.py        Batch inference: 45 cluster partitions on the A10G pool, output to a stage
  sf.py                      Snowpark session helper (OAuth token from the runtime environment)
reports/
  kumo_overview.html         Setup overview and where everything lives
  kumo_visual_overview.html  Visual architecture walkthrough
  kumo_results.html          Cluster 1 test results
```

## Snowflake objects

Everything lives in `SYNTHETIC_STORE_DATA.KUMO_TESTING` (role `ML_PERF_ROLE`, warehouse `ML_PERF_WH`).

- **Data:** `DEMAND_30MIN`, `STORES`, `STORE_CLUSTERS`, `STORE_MENU`, `MENU_ITEMS`, `CALENDAR`, `PROMOS`, `CROSS_PROMO_EFFECTS`, `C01_TEST`, `C01_FULL`, `UNBOUND_INPUT`
- **Model Registry:** `KUMO_TABULAR` (versions `BASE_MEDIUM`, `NATIVE_MEDIUM`)
- **Test results:** `C01_VRAM_TEST`, `C01_CONTEXT_SIZE_TEST`
- **Batch output:** stage `@BATCH_OUTPUT/native_medium/`
- **Compute pools:** `KUMO_NV_S_POOL` (A10G), `KUMO_L40S_POOL` (L40S, 44 GB), `KUMO_R6K_POOL` / `KUMO_R6K8_POOL` (96 GB), `ML_PERF_CPU_M` (CPU)

## Running it

1. Run `sql/01_synthetic_data.sql`, then `sql/02_cluster1_features.sql`.
2. Run the GPU tests (`job_vram_test.py`, `job_context_test.py`) as ML jobs on a GPU compute pool.
3. Register the model with `job_log_native.py`. It needs Hugging Face access and the `sdm` (NVIDIA structured-data-models) package.
4. Launch batch inference with `run_batch_native.py`.

## Results so far (Cluster 1: 46 stores, forecasting the 3 weeks before 2026-10-01, one A10G)

| History rows | Peak GPU memory | Time per 20k slots | wMAPE (best run) |
| --- | --- | --- | --- |
| 100,000 | 2.5 GB | ~13 s | 47.4% |
| 500,000 | 6.5 GB | ~205 s | 47.5% |
| 1,000,000 | 12.5 GB | ~800 s | 49.3% |

- The noise floor on this data (wMAPE of the true expected demand) is **40.9%**.
- 100k history rows is enough. Going further back crosses into a different season and promo period and doesn't help.
- GPU memory grows linearly (~11 KB per history row). Runtime grows much faster, so time is the real limit.
- The 80% forecast range captures actual demand 75–81% of the time, so the ranges are well calibrated.
- A single A10G (22 GB) is sufficient. The estimate for all 45 clusters over 3 weeks is ~70 minutes.

See `reports/kumo_results.html` for charts.

## Status

The full 45-cluster batch run (`run_batch_native.py`) is in progress. The last attempt failed during the container image build: a corrupt download of `ray[default]==2.56.1`, a platform package, not this code. It is being retried.

All data is synthetic.
