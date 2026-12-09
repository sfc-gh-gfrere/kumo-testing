"""Context-size accuracy test: Kumo-Tabular on Cluster 1, recent-first history at 100k / 500k / 1M rows.
Reports peak VRAM, time, CRPS, wMAPE, and the noise floor (wMAPE of true expected demand)."""
import subprocess, time
import numpy as np, pandas as pd, torch, sdm
from snowflake.snowpark import Session

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
dev = torch.device("cuda")
session = Session.builder.getOrCreate()
session.use_warehouse("ML_PERF_WH")

FEATS = ["STORE_ID", "COMMODITY", "SLOT", "DOW", "IS_HOLIDAY", "IS_EVENT_DAY", "IS_PROMO", "LAG_21D", "LAG_28D", "DOW_AVG_8W"]
df = session.table("SYNTHETIC_STORE_DATA.KUMO_TESTING.C01_FULL").to_pandas()
for c in ["SLOT", "DOW", "IS_HOLIDAY", "IS_EVENT_DAY", "IS_PROMO"]:
    df[c] = df[c].astype("int64")
for c in ["LAG_21D", "LAG_28D", "DOW_AVG_8W", "PIECES_SOLD", "EXPECTED_PIECES"]:
    df[c] = df[c].astype("float64")
hist = df[df.SPLIT == "HIST"].sort_values("CAL_DATE", ascending=False)  # most recent first
val = df[df.SPLIT == "VAL"]
q = val.sample(20_000, random_state=0)
y = q.PIECES_SOLD.values
floor_wmape = float(np.abs(y - q.EXPECTED_PIECES.values).sum() / y.sum())
print("hist", len(hist), "val", len(val), "noise-floor wMAPE", round(floor_wmape, 3), flush=True)

model = sdm.models.KumoTabular(task="regression", size="medium", device=dev)
cols = FEATS + ["PIECES_SOLD"]
stypes = sdm.infer_stypes(df[cols], overrides={"STORE_ID": "categorical", "COMMODITY": "categorical", "PIECES_SOLD": "numerical"})
levels = np.arange(1, 1000) / 1000.0

rows = []
for n_ctx in [100_000, 500_000, 1_000_000]:
    ctx = hist.head(n_ctx)
    t = sdm.TableTensor.from_pandas(df=pd.concat([ctx[cols], q[cols]]), stypes=stypes, device=dev)
    for seed in [0, 1]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(x_context=t[:n_ctx].drop_columns("PIECES_SOLD"), y_context=t[:n_ctx, "PIECES_SOLD"],
                        x_query=t[n_ctx:].drop_columns("PIECES_SOLD"), num_estimators=1,
                        generator=torch.Generator(device=dev).manual_seed(seed))
        torch.cuda.synchronize()
        Q = out.numerical.float().clamp(min=0).cpu().numpy()  # [20k, 999]
        diff = y[:, None] - Q
        crps = float((2 * np.maximum(levels * diff, (levels - 1) * diff)).mean())  # mean pinball x2 over quantiles
        p50 = Q[:, 499]
        r = dict(context_rows=n_ctx, seed=seed, peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                 seconds=round(time.time() - t0, 1), crps=round(crps, 4),
                 wmape_q500=round(float(np.abs(y - p50).sum() / y.sum()), 4), noise_floor_wmape=round(floor_wmape, 4),
                 cover_80=round(float(((y >= Q[:, 99]) & (y <= Q[:, 899])).mean()), 3))
        print(r, flush=True); rows.append(r)
    del t

session.create_dataframe(pd.DataFrame(rows)).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.C01_CONTEXT_SIZE_TEST", mode="overwrite")
print("DONE", flush=True)
