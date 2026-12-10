# kumo-testing

Sizing and performance tests for NVIDIA's open-source tabular foundation model **[Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular)** in Snowflake, forecasting **30-minute protein demand** for quick-service restaurants. GPU (SPCS) and Snowpark-optimized warehouses are compared.

**Scenario.** The data covers 3,000 restaurants, 6 proteins, and 24 half-hour slots a day (8am–8pm). Stores are grouped into **45 clusters** of uneven size, 29–115 stores each. There is **one model per cluster**, and it forecasts every store × protein × slot. This mirrors the customer's current per-cluster tree model. All data is synthetic, including protein interactions: cannibalization, halo effects and shared traffic shocks.

## Key takeaways

- One A10G forecasts all 45 clusters for a full week (2.88M rows, 4 passes) in about 5 minutes.
- On a Snowpark-optimized warehouse the same work is estimated at hours. Adding nodes did not help with 10k + 4k partitions, because concurrency stayed around 16.
- 10k history rows per cluster is enough. Accuracy stopped improving at 5k–10k rows.

## How Kumo-Tabular runs here

| | Tree model (LightGBM / XGBoost) | Kumo-Tabular |
| --- | --- | --- |
| Learning | Trained per cluster | Pre-trained by NVIDIA. It reads history at prediction time (in-context learning), with no training step. |
| What's stored | Trained weights per cluster | One fixed model (~250 MB, "medium", 62M parameters). The history is passed in with each call. |
| Where compute goes | Training | Inference |

- **Native Model Registry support, unbound.** This uses the native adapter in `snowflake-ml-python` 2.12.0. The model is logged unfitted.
  - The input has `FEATURES` (an object), `TARGET` (actuals on history rows, NULL on rows to forecast) and a partition column.
  - Each partition is one call: history rows plus forecast rows.
- **Passes (`num_estimators`).** The default is 8. Run time grows roughly in proportion to the number of passes.
- **Precision.** fp16 on GPU and fp32 on CPU, which is why warehouse memory per row is higher.
- **Regression output.** The forecast is the mean of the model's quantiles; quantiles aren't returned.

## Repository layout

```
sql/
  01_synthetic_data.sql        Synthetic stores, clusters, menu, calendar, promos, 30-min demand (DEMAND_30MIN, ~325M rows)
  02_cluster1_features.sql     Early Cluster 1 feature tables (superseded)
  03_c01_3m_base.sql           3-month-horizon Cluster 1 input (reference runs)
  04_wk_input.sql              7-day inputs for all 45 clusters (main case)
  99_cleanup.sql               Drops obsolete objects
jobs/
  sf.py                        Snowpark session helper (OAuth token from the runtime)
  job_log_native*.py           Log Kumo-Tabular natively (unbound): warehouse 8/1-pass versions, SPCS GPU version
  run_gpu_10k.py, run_gpu_full.py, run_batch_native.py   GPU batch inference (run_batch) from a Hive-partitioned stage
  run_wh_*.py, test_wh_*.py    Warehouse inference tests (mv.run, partitioned)
  job_gpu_pass_timing*.py      GPU time and memory by number of passes
  job_vram_test.py, job_context_test.py, job_register_kumo.py   Early custom-model tests (large-context GPU memory reference)
  create_context_datasets.py   Per-cluster history snapshots as Snowflake Datasets (datasets since dropped)
  submit.py                    Submit a script as an ML Job with the required pins
  job_wk_gpu*.py, test_wk_wh_*.py   7-day sizing: GPU, warehouse single partition, concurrency, wave, node scaling
  build_report.py              Rebuild reports/kumo_results.html from the result tables
reports/
  kumo_overview.html          How it works and where everything lives
  kumo_results.html           Sizing results (built by jobs/build_report.py from kumo_results.template.html)
```

## Results

The full results are in `reports/kumo_results.html`, rebuilt from the result tables by `jobs/build_report.py`. The setup is described in `reports/kumo_overview.html`.

### Main case: 7-day horizon, 10k history per cluster

**All 45 clusters (2.88M forecast rows, 4 passes):**

| Compute | Partitions | Wall time | Peak memory |
| --- | --- | --- | --- |
| 1x A10G, one partition per cluster | 45 | **5.2 min** | 9.1 GB (largest cluster: 10k + 110k rows) |
| 1x A10G, 4k-row chunks | 742 | 18.3 min | 1.6 GB |
| Snowpark-optimized X-Large, 4k-row chunks (estimated from one 64-partition wave) | 742 | ~5.6 h at 1 pass, ~22 h at 4 passes | 6.9 GB per partition |

**One partition (Cluster 1):**

| History + forecast rows | Passes | A10G | Snowpark-optimized Medium | Warehouse memory |
| --- | --- | --- | --- | --- |
| 2.5k + 1k | 1 | 0.12 s | 68 s | 4.8 GB |
| 10k + 4k | 1 | 0.38 s | 439 s | 6.7 GB |
| 10k + 4k | 4 | 1.45 s | 1,720 s | 6.7 GB |
| 10k + 4k | 8 | 2.8 s | skipped (> 50 min table function limit) | — |

**Warehouse concurrency.** Effective concurrency = partitions × average model time per partition ÷ wall time.
- **Memory isn't the limit.** Every partition uses about 4.6 GB before any rows, and peaked at 4.8–6.9 GB. 32 partitions per node fit in 256 GB.
- **Concurrency is the limit.**
  - Medium (32 runtimes): about 3.5–7.9 partitions ran at once.
  - Large and X-Large with 10k + 4k partitions: about 16 at once, so **adding nodes didn't speed it up**.
  - X-Large with small 2.5k + 1k partitions: 27–30 at 1 pass, 21–25 at 4 passes.
  - The cause wasn't investigated; the results record the behavior only.
- Each partition must finish within the 50-minute table function limit.

**Accuracy check (secondary):**
- All 45 clusters, Oct 1–7 2026: wMAPE **51.9%** against a noise floor of 43.7%. The noise floor is the wMAPE of the true expected demand in the synthetic data.
- History beyond 5k–10k rows didn't improve accuracy.

### Reference: earlier GPU-only runs (larger than needed)

These show how memory and time grow with rows and passes.

**One partition, 10k history + 20k forecast rows:**

| Compute | 1 pass | 8 passes |
| --- | --- | --- |
| 1x A10G, warm (`GPU_NV_S`) | 0.78 s (1.8 GB) | 5.3 s (4.1 GB) |
| Snowpark-optimized Medium (`MEMORY_16X`) | 871 s | Timed out at 50 min (table function limit) |


**History and passes (Cluster 1, 3-month-horizon inputs, 1 partition):**
- GPU memory stayed ≤2.2 GB up to 50k history + 5k forecast rows at 8 passes. Accuracy stopped improving past 5k–10k history rows.
- Earlier custom-model runs (`C01_VRAM_TEST`): GPU memory grew about linearly, from 2.1 GB at 50k history rows to 6.5 GB at 496k. Time grew much faster, from 12 s to 201 s.

## Sizing guidance

- **Use the GPU for this workload.** One A10G runs all 45 clusters for a full week in about 5 minutes.
- **History:** 10k rows per cluster. This matches typical TabArena training-set sizes (median ~4.3k rows for regression).
- **Passes:** run time grows roughly in proportion to passes on both platforms. 4 is a reasonable default.
- **Warehouse memory:** partitions × peak memory per partition must fit the node (256 GB with `MEMORY_16X`). At these sizes, 32 per node fit.
- **Warehouse concurrency is the real limit.** Partitions running at once stayed below the 32 runtimes per node, and a bigger warehouse didn't help for 10k + 4k partitions. Measure effective concurrency before choosing a size.
- **Split large partitions.** Split each cluster's forecast rows into chunks so every partition finishes within the 50-minute table function limit. Each chunk carries the cluster's history.
- **One query.** Leave `MAX_CONCURRENCY_LEVEL` at 1, since one PREDICT call runs the whole job.

## Snowflake objects (`SYNTHETIC_STORE_DATA.KUMO_TESTING`)

- **Data:** `DEMAND_30MIN`, `STORES`, `STORE_CLUSTERS`, `STORE_MENU`, `MENU_ITEMS`, `CALENDAR`, `PROMOS`, `CROSS_PROMO_EFFECTS`
- **7-day inputs (`sql/04_wk_input.sql`):** `WK_BASE`, `WK_INPUT` (45 partitions), `WK_INPUT_4K` (742 chunks), `WK_SINGLE`
- **Models:**
  - `KUMO_TABULAR`, warehouse versions `NATIVE_MEDIUM_WH_1PASS`, `NATIVE_MEDIUM_WH_4PASS` (default) and `NATIVE_MEDIUM_WH` (8 passes)
  - `KUMO_TABULAR_GPU/NATIVE_MEDIUM` (SPCS)
- **Results:**
  - Main: `WK_GPU_SIZING`, `WK_WH_SIZING`, `WK_WH_TIMING`, `WK_GPU_TIMING`, `WK_GPU_PRED`
  - Reference: `P1_TIMING`, `P1_WH_TIMING`, `GPU_PASS_TIMING`, `WH_PASS_TIMING`, `C01_VRAM_TEST`
- **Compute:**
  - `KUMO_NV_S_POOL` (1x A10G)
  - `KUMO_SPO_WH2` (Snowpark-optimized, resized to X-Large for node scaling)
  - `KUMO_SPO_WH3` (Snowpark-optimized Medium)
  - `ML_PERF_CPU_M` (model logging)

## Running it

1. Run `sql/01_synthetic_data.sql`, then `sql/04_wk_input.sql`.
2. Log the model versions with `jobs/job_log_native_wh*.py` (warehouse) and `jobs/job_log_native_gpu.py` (SPCS) as ML Jobs, using `jobs/submit.py <script> <pool>`. That helper pins `snowflake-ml-python==2.12.0` and `structured-data-models`, because the default job image's `snowflake-ml-python` lacks the Kumo adapter. Submit one job at a time on a single-node GPU pool; two jobs that overlapped on the same node failed to install `sdm`.
3. GPU sizing: `jobs/job_wk_gpu.py` (45 clusters) and `jobs/job_wk_gpu_sizing.py` (single partition).
4. Warehouse sizing:
   - `jobs/test_wk_wh_sizing.py` (single partition and concurrency, smallest first)
   - `jobs/test_wk_wh_wave.py` (one wave)
   - `jobs/test_wk_wh_nodes.py` (node scaling)
5. Report: `jobs/build_report.py` writes `reports/kumo_results.html` from `reports/kumo_results.template.html`.

`sql/03_c01_3m_base.sql`, `jobs/job_p1_gpu_grid.py`, `jobs/test_p1_wh_grid.py` and `jobs/job_p234_gpu.py` are the earlier 3-month-horizon sizing runs. Their input tables were dropped (`sql/99_cleanup.sql`), but their results are kept as reference.

All data is synthetic.
