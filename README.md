# kumo-testing

Sizing and performance tests for NVIDIA's open-source tabular foundation model **[Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular)** in Snowflake, forecasting **30-minute protein demand** for quick-service restaurants. GPU (SPCS) and Snowpark-optimized warehouses are compared.

**Scenario.** The data covers 3,000 restaurants, 6 proteins, and 24 half-hour slots a day (8am–8pm). Stores are grouped into **45 clusters** of uneven size, 29–115 stores each. There is **one model per cluster**, and it forecasts every store × protein × slot. This mirrors the customer's current per-cluster tree model. All data is synthetic, including protein interactions: cannibalization, halo effects and shared traffic shocks.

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
  02_cluster1_features.sql     Early Cluster 1 feature tables (superseded by the unbound inputs)
jobs/
  sf.py                        Snowpark session helper (OAuth token from the runtime)
  job_log_native*.py           Log Kumo-Tabular natively (unbound): warehouse 8/1-pass versions, SPCS GPU version
  run_gpu_10k.py, run_gpu_full.py, run_batch_native.py   GPU batch inference (run_batch) from a Hive-partitioned stage
  run_wh_*.py, test_wh_*.py    Warehouse inference tests (mv.run, partitioned)
  job_gpu_pass_timing*.py      GPU time and memory by number of passes
  job_vram_test.py, job_context_test.py, job_register_kumo.py   Early custom-model tests (large-context GPU memory reference)
  create_context_datasets.py   Per-cluster history snapshots as Snowflake Datasets
reports/
  kumo_overview.html, kumo_visual_overview.html, kumo_results.html
```

## Results

### GPU vs warehouse, one partition (10k history + 20k forecast rows)

| Compute | 1 pass | 8 passes |
| --- | --- | --- |
| 1x A10G, warm (`GPU_NV_S`) | 0.78 s (1.8 GB) | 5.3 s (4.1 GB) |
| Snowpark-optimized Medium (`MEMORY_16X`) | 871 s | Timed out at 50 min (table function limit) |

### Single-partition sizing (A10G)

These runs used benchmark-like sizes (TabArena regression median: ~4.3k training rows).
- **Accuracy:** it stops improving at **5k–10k history rows**; 25k and 50k rows add time only.
- **Memory:** peak GPU memory was ≤2.2 GB, even at 50k + 5k rows with 8 passes.
- **Time at 10k + 2k rows:** 0.31 s at 1 pass, 1.2 s at 4 passes, 2.2 s at 8 passes.

Warehouse runs on a Snowpark-optimized Medium at the same sizes, 1 pass:

| History + forecast rows | Time | Peak Python memory |
| --- | --- | --- |
| 2.5k + 0.5k | 59 s | 4.6 GB |
| 5k + 2k | 148 s | not recorded |
| 10k + 2k | 360 s | not recorded |

That's about 300–1,000× slower than the GPU. Peak Python memory per partition comes from `GET_QUERY_OPERATOR_STATS` → `max_python_process_memory_usage`.

### 7-day horizon, all 45 clusters

This setup matches the customer's model: a 7-day horizon, with history from weeks −1 to −9 and −49 to −54 sampled to 10k rows per cluster.

| Run | Partitions | Forecast rows | Time | Peak memory |
| --- | --- | --- | --- | --- |
| 1x A10G, 4 passes, one partition per cluster | 45 | 2.88M | **313 s** | 9.1 GB (largest cluster: 10k + 110k rows) |

### Warehouse sizing guidance

- **Memory sets concurrency.** A node runs up to 32 Python runtimes (one per vCPU on a Snowpark-optimized Medium). Partitions × peak memory per partition must fit the node's memory (256 GB with `MEMORY_16X`).
- **Even small partitions are heavy.** At ~5 GB per partition, 32 at once is about 150 GB.
- **Scale nodes to the partition count.** Add warehouse nodes until total runtimes ≥ partitions, so the run finishes in one wave (a Large has 64 runtimes).
- **Split large partitions.** Split big forecast sets into chunks; each chunk carries the cluster's history.
- **One query.** `MAX_CONCURRENCY_LEVEL` stays at 1, because a single PREDICT table function call runs the whole job.

## Snowflake objects (`SYNTHETIC_STORE_DATA.KUMO_TESTING`)

- **Data:** `DEMAND_30MIN`, `STORES`, `STORE_CLUSTERS`, `STORE_MENU`, `MENU_ITEMS`, `CALENDAR`, `PROMOS`, `CROSS_PROMO_EFFECTS`
- **7-day inputs:** `WK_BASE`, `WK_INPUT` (45 partitions), `WK_INPUT_4K` (742 chunks of 4k forecast rows), `WK_SINGLE`
- **Models:**
  - `KUMO_TABULAR`, warehouse versions `NATIVE_MEDIUM_WH` (8 passes), `NATIVE_MEDIUM_WH_4PASS` (default) and `NATIVE_MEDIUM_WH_1PASS`
  - `KUMO_TABULAR_GPU`, version `NATIVE_MEDIUM` (SPCS GPU)
- **Results:** `GPU_PASS_TIMING`, `WH_PASS_TIMING`, `P1_TIMING`, `P1_WH_TIMING`, `C01_VRAM_TEST`, `WK_GPU_TIMING`, `WK_GPU_PRED`, `WK_WH_TIMING`, `WK_WH_SIZING`, `WK_GPU_SIZING`
- **Compute:**
  - GPU pool `KUMO_NV_S_POOL` (1x A10G)
  - Warehouses `KUMO_SPO_WH2` (Snowpark-optimized Large) and `KUMO_SPO_WH3` (Snowpark-optimized Medium)
  - CPU pool `ML_PERF_CPU_M` for model logging

## Running it

1. Run `sql/01_synthetic_data.sql` to build the data.
2. Log the model with the `jobs/job_log_native*.py` scripts as ML Jobs. Pin `snowflake-ml-python==2.12.0` and `structured-data-models>=0.3,<1`, because the default job image ships an older `snowflake-ml-python` without the Kumo adapter.
3. GPU: run the timing jobs on the A10G pool, or use `run_batch` from a Hive-partitioned stage (`run_gpu_10k.py`).
4. Warehouse: use `mv.run(..., partition_column=..., params={"target_column": "TARGET"})` on a Snowpark-optimized warehouse.

## Not in this commit

The newest scripts and results haven't been copied to the workspace folder yet:
- 7-day sizing, the warehouse wave and concurrency tests, the 4-pass model logging script, the 7-day input SQL, and the `submit.py` helper.
- The HTML reports, which still show earlier results.

The 742-chunk GPU run and the warehouse wave, concurrency and node-scaling tests were still running at the time of this commit.
