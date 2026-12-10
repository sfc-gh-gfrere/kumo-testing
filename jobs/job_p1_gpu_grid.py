"""Phase 1 GPU grid: one partition (C01, 3-month horizon), A10G, native KumoTabularEstimator (fp16 autocast on CUDA).

Scope: 1 partition. History {2.5k,5k,10k,25k,50k} x forecast chunk {500,2k,5k} x passes {1,4,8} x history sampling
{UNIFORM across the 46-store cluster, WEIGHTED 70% toward the chunk's 5 stores}. Untimed warm-up first.
Point forecasts only (adapter returns the mean), so MAE (= CRPS of a point forecast) and wMAPE are reported."""
import json, subprocess, time
import numpy as np, pandas as pd, torch, sdm
from snowflake.snowpark import Session
from snowflake.ml.model._packager.model_handlers.tabular_foundation_model_adapters.kumo import KumoTabularEstimator

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
s = Session.builder.getOrCreate(); s.use_warehouse("ML_PERF_WH")
df = s.sql("SELECT FEATURES, TARGET, ROLE, H_UNIFORM, H_WEIGHTED, F_RANK, ACTUAL, EXPECTED_PIECES "
           "FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.C01_3M_P1").to_pandas()
feats = pd.DataFrame([json.loads(v) if isinstance(v, str) else v for v in df.pop("FEATURES")])
for c in feats.columns:
    if c not in ("STORE_ID", "COMMODITY"):
        feats[c] = pd.to_numeric(feats[c])
module = sdm.models.KumoTabular(task="regression", size="medium", device="cuda")

def run(h, f, passes, sampling):
    hm = df[f"H_{sampling}"] <= h
    fm = df["F_RANK"] <= f
    est = KumoTabularEstimator(module, task="regression", size="medium", num_estimators=passes)
    est.fit(feats[hm].reset_index(drop=True), df.loc[hm, "TARGET"].astype(float).values)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.time(); p = est.predict(feats[fm].reset_index(drop=True)); torch.cuda.synchronize(); sec = time.time() - t0
    a, e = df.loc[fm, "ACTUAL"].values.astype(float), df.loc[fm, "EXPECTED_PIECES"].values.astype(float)
    p = np.asarray(p, dtype=float)
    return dict(PARTITION="C01_P1", HISTORY_ROWS=h, FORECAST_ROWS=f, PASSES=passes, SAMPLING=sampling, COMPUTE="A10G (KUMO_NV_S_POOL)",
                SECONDS=round(sec, 3), PEAK_MEM_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                MAE=round(np.abs(p - a).mean(), 4), WMAPE=round(np.abs(p - a).sum() / a.sum(), 4),
                BIAS=round((p - a).sum() / a.sum(), 4), FLOOR_WMAPE=round(np.abs(e - a).sum() / a.sum(), 4))

run(2500, 500, 1, "UNIFORM"); run(50000, 5000, 1, "UNIFORM"); print("warm-up done", flush=True)
rows = []
for sampling in ["UNIFORM", "WEIGHTED"]:
    for h in [2500, 5000, 10000, 25000, 50000]:
        for f in [500, 2000, 5000]:
            for passes in [1, 4, 8]:
                r = run(h, f, passes, sampling); print(r, flush=True); rows.append(r)
s.create_dataframe(pd.DataFrame(rows)).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.P1_TIMING", mode="overwrite")
print("DONE", flush=True)
