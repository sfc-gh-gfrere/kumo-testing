"""GPU Phases 2-4 on A10G, native KumoTabularEstimator, 4 passes. Scope: cluster C01 only (46 stores), 3-month horizon.

Partitions: each store's 3-month forecast rows (~12.6k) split into 7 chunks (~1.8k rows) -> ~322 partitions covering all C01
forecast rows. Each partition gets 10k history rows, sampled two ways:
  UNIFORM  - uniform over the cluster's history pool
  WEIGHTED - 7k from the partition's own store + 3k from the rest of the cluster
Phase 2 = the first 32 partitions (timed as a block). Phase 3 = all partitions (full cluster). The GPU runs partitions
sequentially. Phase 4 = per store x protein models for 5 stores (history = that store x protein only), compared with the
cluster model on the same rows. History pool = rows with all features populated (Sep 2025 - Jul 2026)."""
import subprocess, time
import numpy as np, pandas as pd, torch, sdm
from snowflake.snowpark import Session
from snowflake.ml.model._packager.model_handlers.tabular_foundation_model_adapters.kumo import KumoTabularEstimator

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
s = Session.builder.getOrCreate(); s.use_warehouse("ML_PERF_WH")
FCOLS = ["STORE_ID", "COMMODITY", "SLOT", "DOW", "DOY", "IS_HOLIDAY", "IS_EVENT_DAY", "IS_PROMO", "LAG_364D", "DOW_AVG_8W_L91"]
df = s.sql(f"SELECT {','.join(FCOLS)}, ROLE, CAL_DATE, PIECES_SOLD, EXPECTED_PIECES FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.C01_3M_BASE "
           "WHERE (ROLE='HISTORY' AND LAG_364D IS NOT NULL AND DOW_AVG_8W_L91 IS NOT NULL) OR ROLE='FORECAST'").to_pandas()
for c in FCOLS[2:]:
    df[c] = pd.to_numeric(df[c]).astype(float)
H, F = df[df.ROLE == "HISTORY"].reset_index(drop=True), df[df.ROLE == "FORECAST"].reset_index(drop=True)
print("history pool", len(H), "forecast", len(F), flush=True)
rng = np.random.default_rng(42)
F["CHUNK"] = F.groupby("STORE_ID").cumcount().values % 7  # interleaved so each chunk spans the full 3 months
F = F.sample(frac=1, random_state=1).reset_index(drop=True)
parts = sorted(F.groupby(["STORE_ID", "CHUNK"]).groups.items(), key=lambda kv: kv[0])
print("partitions", len(parts), flush=True)
module = sdm.models.KumoTabular(task="regression", size="medium", device="cuda")

def predict(hist, q, passes=4):
    est = KumoTabularEstimator(module, task="regression", size="medium", num_estimators=passes)
    est.fit(hist[FCOLS].reset_index(drop=True), hist["PIECES_SOLD"].astype(float).values)
    return np.asarray(est.predict(q[FCOLS].reset_index(drop=True)), dtype=float)

def hist_for(store, sampling, n=10000):
    if sampling == "UNIFORM":
        return H.iloc[rng.choice(len(H), n, replace=False)]
    own, rest = H[H.STORE_ID == store], H[H.STORE_ID != store]
    k = min(7000, len(own))
    return pd.concat([own.iloc[rng.choice(len(own), k, replace=False)], rest.iloc[rng.choice(len(rest), n - k, replace=False)]])

predict(H.iloc[:10000], F.iloc[:2000]); torch.cuda.synchronize(); print("warm-up done", flush=True)
timing, preds = [], []
for sampling in ["UNIFORM", "WEIGHTED"]:
    torch.cuda.reset_peak_memory_stats(); t_all = time.time(); prep = 0.0; t32 = None
    for i, ((store, chunk), idx) in enumerate(parts):
        t0 = time.time(); hist = hist_for(store, sampling); prep += time.time() - t0
        q = F.loc[idx]; p = predict(hist, q)
        preds.append(pd.DataFrame({"SAMPLING": sampling, "MODEL": "CLUSTER", "STORE_ID": q.STORE_ID.values, "COMMODITY": q.COMMODITY.values,
                                   "CAL_DATE": q.CAL_DATE.values, "SLOT": q.SLOT.values.astype(int), "PREDICTION": p,
                                   "ACTUAL": q.PIECES_SOLD.values.astype(float), "EXPECTED_PIECES": q.EXPECTED_PIECES.values.astype(float)}))
        if i == 31:
            torch.cuda.synchronize(); t32 = time.time() - t_all
            timing.append(dict(PHASE="2: 32 partitions", SAMPLING=sampling, PARTITIONS=32, HISTORY_ROWS=10000,
                               FORECAST_ROWS=int(sum(len(ix) for _, ix in parts[:32])), PASSES=4, SECONDS=round(t32, 1)))
            print(timing[-1], flush=True)
    torch.cuda.synchronize(); tot = time.time() - t_all
    timing.append(dict(PHASE="3: full cluster C01", SAMPLING=sampling, PARTITIONS=len(parts), HISTORY_ROWS=10000,
                       FORECAST_ROWS=len(F), PASSES=4, SECONDS=round(tot, 1), SAMPLING_SECONDS=round(prep, 1),
                       PEAK_MEM_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2)))
    print(timing[-1], flush=True)

stores = sorted(F.STORE_ID.unique())[:5]
t_all = time.time(); n = 0
for store in stores:
    for com in sorted(F[F.STORE_ID == store].COMMODITY.unique()):
        hist = H[(H.STORE_ID == store) & (H.COMMODITY == com)]
        q = F[(F.STORE_ID == store) & (F.COMMODITY == com)]
        p = predict(hist.iloc[-10000:], q); n += 1
        preds.append(pd.DataFrame({"SAMPLING": "OWN_STORE_PROTEIN", "MODEL": "STORE_PROTEIN", "STORE_ID": q.STORE_ID.values,
                                   "COMMODITY": q.COMMODITY.values, "CAL_DATE": q.CAL_DATE.values, "SLOT": q.SLOT.values.astype(int),
                                   "PREDICTION": p, "ACTUAL": q.PIECES_SOLD.values.astype(float),
                                   "EXPECTED_PIECES": q.EXPECTED_PIECES.values.astype(float)}))
torch.cuda.synchronize()
timing.append(dict(PHASE="4: per store x protein (5 stores)", SAMPLING="OWN_STORE_PROTEIN", PARTITIONS=n, HISTORY_ROWS=int(len(hist)),
                   FORECAST_ROWS=int(F.STORE_ID.isin(stores).sum()), PASSES=4, SECONDS=round(time.time() - t_all, 1)))
print(timing[-1], flush=True)
s.create_dataframe(pd.DataFrame(timing)).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.P234_GPU_TIMING", mode="overwrite")
out = pd.concat(preds); out["CAL_DATE"] = pd.to_datetime(out["CAL_DATE"]).dt.date
s.write_pandas(out, "P234_GPU_PRED", database="SYNTHETIC_STORE_DATA", schema="KUMO_TESTING", auto_create_table=True, overwrite=True)
print("DONE", flush=True)
