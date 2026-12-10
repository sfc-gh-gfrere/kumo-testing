"""7-day sizing on A10G, native KumoTabularEstimator, 4 passes. Scope: all 45 clusters, as-of 2026-10-01, forecast Oct 1-7.

Run A: 45 partitions, one per cluster: 10k history + the cluster's full week of forecast rows (28.6k-110k).
Run B: the warehouse layout: each cluster's forecast split into ~4k-row chunks, each chunk with the cluster's 10k history.
Untimed warm-up first. Records seconds and peak GPU memory per partition. Writes WK_GPU_TIMING and WK_GPU_PRED."""
import json, subprocess, time
import numpy as np, pandas as pd, torch, sdm
from snowflake.snowpark import Session
from snowflake.ml.model._packager.model_handlers.tabular_foundation_model_adapters.kumo import KumoTabularEstimator

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
s = Session.builder.getOrCreate(); s.use_warehouse("ML_PERF_WH")
df = s.sql("SELECT FEATURES, TARGET, PARTITION_KEY, ROLE, STORE_ID, COMMODITY, CAL_DATE, SLOT, ACTUAL, EXPECTED_PIECES "
           "FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_INPUT").to_pandas()
X = pd.DataFrame([json.loads(v) if isinstance(v, str) else v for v in df.pop("FEATURES")])
for c in X.columns:
    if c not in ("STORE_ID", "COMMODITY"):
        X[c] = pd.to_numeric(X[c]).astype(float)
module = sdm.models.KumoTabular(task="regression", size="medium", device="cuda")

def predict(hi, qi, passes=4):
    est = KumoTabularEstimator(module, task="regression", size="medium", num_estimators=passes)
    est.fit(X.loc[hi].reset_index(drop=True), df.loc[hi, "TARGET"].astype(float).values)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    p = np.asarray(est.predict(X.loc[qi].reset_index(drop=True)), dtype=float); torch.cuda.synchronize()
    return p, time.time() - t0, torch.cuda.max_memory_allocated() / 1e9

idx = {k: (g.index[g.ROLE == "HISTORY"], g.index[g.ROLE == "FORECAST"]) for k, g in df.groupby("PARTITION_KEY")}
h0, f0 = idx["C01"]; predict(h0, f0[:4000]); predict(h0, f0); print("warm-up done", flush=True)

timing, preds = [], []
for run, chunk in [("A: 1 partition per cluster", None), ("B: 4k-row chunks", 4000)]:
    t_all = time.time()
    for k, (hi, fi) in sorted(idx.items()):
        parts = [fi] if chunk is None else [fi[i:i + chunk] for i in range(0, len(fi), chunk)]
        for j, qi in enumerate(parts):
            p, sec, mem = predict(hi, qi)
            timing.append(dict(RUN=run, PARTITION=f"{k}" if chunk is None else f"{k}_{j}", CLUSTER=k, HISTORY_ROWS=len(hi),
                               FORECAST_ROWS=len(qi), PASSES=4, SECONDS=round(sec, 3), PEAK_MEM_GB=round(mem, 2), COMPUTE="A10G"))
            if chunk is None:
                preds.append(pd.DataFrame({"PARTITION_KEY": k, "STORE_ID": df.loc[qi, "STORE_ID"].values, "COMMODITY": df.loc[qi, "COMMODITY"].values,
                    "CAL_DATE": df.loc[qi, "CAL_DATE"].values, "SLOT": df.loc[qi, "SLOT"].values.astype(int), "PREDICTION": p,
                    "ACTUAL": df.loc[qi, "ACTUAL"].values.astype(float), "EXPECTED_PIECES": df.loc[qi, "EXPECTED_PIECES"].values.astype(float)}))
        print(timing[-1], flush=True)
    t = pd.DataFrame([r for r in timing if r["RUN"] == run])
    print(f"TOTAL {run}: partitions={len(t)} forecast_rows={t.FORECAST_ROWS.sum()} seconds={time.time()-t_all:.1f} "
          f"max_mem={t.PEAK_MEM_GB.max()} GB", flush=True)
s.create_dataframe(pd.DataFrame(timing)).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_GPU_TIMING", mode="overwrite")
out = pd.concat(preds); out["CAL_DATE"] = pd.to_datetime(out["CAL_DATE"]).dt.date
s.write_pandas(out, "WK_GPU_PRED", database="SYNTHETIC_STORE_DATA", schema="KUMO_TESTING", auto_create_table=True, overwrite=True)
print("DONE", flush=True)
