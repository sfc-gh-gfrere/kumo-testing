"""7-day GPU single-partition sizing on A10G (matches the warehouse T1 grid). Scope: 1 partition (C01, WK_SINGLE).
History {2.5k,5k,10k} x forecast {1k,4k} x passes {1,4,8}, 3 repeats each (median kept), untimed warm-up first.
Records seconds and peak GPU memory. Writes WK_GPU_SIZING."""
import json, subprocess, time
import numpy as np, pandas as pd, torch, sdm
from snowflake.snowpark import Session
from snowflake.ml.model._packager.model_handlers.tabular_foundation_model_adapters.kumo import KumoTabularEstimator

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
s = Session.builder.getOrCreate(); s.use_warehouse("ML_PERF_WH")
df = s.sql("SELECT FEATURES, TARGET, ROLE, RNK FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_SINGLE").to_pandas()
X = pd.DataFrame([json.loads(v) if isinstance(v, str) else v for v in df.pop("FEATURES")])
for c in X.columns:
    if c not in ("STORE_ID", "COMMODITY"):
        X[c] = pd.to_numeric(X[c]).astype(float)
module = sdm.models.KumoTabular(task="regression", size="medium", device="cuda")

def run(h, f, passes):
    hm, fm = (df.ROLE == "HISTORY") & (df.RNK <= h), (df.ROLE == "FORECAST") & (df.RNK <= f)
    est = KumoTabularEstimator(module, task="regression", size="medium", num_estimators=passes)
    est.fit(X[hm].reset_index(drop=True), df.loc[hm, "TARGET"].astype(float).values)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.time(); est.predict(X[fm].reset_index(drop=True)); torch.cuda.synchronize()
    return time.time() - t0, torch.cuda.max_memory_allocated() / 1e9

run(2500, 1000, 1); run(10000, 4000, 8); print("warm-up done", flush=True)
rows = []
for passes in [1, 4, 8]:
    for h in [2500, 5000, 10000]:
        for f in [1000, 4000]:
            r = [run(h, f, passes) for _ in range(3)]
            rows.append(dict(TEST="T1 single partition", PARTITIONS=1, HISTORY_ROWS=h, FORECAST_ROWS=f, PASSES=passes, COMPUTE="A10G",
                             SECONDS=round(float(np.median([x[0] for x in r])), 3), PEAK_MEM_GB=round(max(x[1] for x in r), 2)))
            print(rows[-1], flush=True)
s.create_dataframe(pd.DataFrame(rows)).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_GPU_SIZING", mode="overwrite")
print("DONE", flush=True)
