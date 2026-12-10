"""GPU per-pass timing: one cluster (C01) on A10G. Row sizes and passes set by N_HIST / N_FC / PASSES below.

Uses Snowflake's native Kumo adapter (KumoTabularEstimator) so precision and scoring match the registry handler.
Runs one untimed warm-up pass first (CUDA init / kernel compile), then times passes = 1 and 8, three repeats each,
with CUDA sync, and records peak VRAM."""
import json, subprocess, time
import pandas as pd, torch, sdm
from snowflake.snowpark import Session
from snowflake.ml.model._packager.model_handlers.tabular_foundation_model_adapters.kumo import KumoTabularEstimator

N_HIST, N_FC, PASSES = 1000, 500, [1, 4, 8]  # "community average" sizes
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
s = Session.builder.getOrCreate(); s.use_warehouse("ML_PERF_WH")
T = "SYNTHETIC_STORE_DATA.KUMO_TESTING.UNBOUND_INPUT_10K"
df = s.sql(f"(SELECT FEATURES::OBJECT FEATURES, TARGET, ROLE FROM {T} WHERE PARTITION_KEY='C01' AND ROLE='HISTORY' ORDER BY RANDOM(5) LIMIT {N_HIST}) UNION ALL "
           f"(SELECT FEATURES::OBJECT FEATURES, TARGET, ROLE FROM {T} WHERE PARTITION_KEY='C01' AND ROLE='FORECAST' ORDER BY RANDOM(5) LIMIT {N_FC})").to_pandas()
feats = pd.DataFrame([json.loads(v) if isinstance(v, str) else v for v in df["FEATURES"]])
hist, fc = df["ROLE"] == "HISTORY", df["ROLE"] == "FORECAST"
print("history", int(hist.sum()), "forecast", int(fc.sum()), flush=True)

module = sdm.models.KumoTabular(task="regression", size="medium", device="cuda")
Xh, yh, Xq = feats[hist].reset_index(drop=True), df.loc[hist, "TARGET"].astype(float).values, feats[fc].reset_index(drop=True)
warm = KumoTabularEstimator(module, task="regression", size="medium", num_estimators=1)
warm.fit(Xh, yh); warm.predict(Xq); torch.cuda.synchronize()
print("warm-up done", flush=True)

rows = []
for passes, rep in [(p, r) for p in PASSES for r in range(1, 4)]:
    est = KumoTabularEstimator(module, task="regression", size="medium", num_estimators=passes)
    est.fit(Xh, yh)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.time(); pred = est.predict(Xq); torch.cuda.synchronize(); sec = time.time() - t0
    r = dict(cluster="C01", history_rows=int(hist.sum()), forecast_rows=int(fc.sum()), passes=passes, repeat=rep, seconds=round(sec, 2),
             seconds_per_pass=round(sec / passes, 2), peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), gpu="A10G")
    print(r, flush=True); rows.append(r)
s.create_dataframe(pd.DataFrame(rows)).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.GPU_PASS_TIMING", mode="append")
print("DONE", flush=True)
