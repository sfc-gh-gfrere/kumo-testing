"""VRAM test: Kumo-Tabular (medium) with Cluster 1 history as context, increasing context size."""
import subprocess, time
import numpy as np, pandas as pd, torch, sdm
from snowflake.snowpark import Session

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
dev = torch.device("cuda")

session = Session.builder.getOrCreate()
session.use_warehouse("ML_PERF_WH")
df = session.table("SYNTHETIC_STORE_DATA.KUMO_TESTING.C01_TEST").to_pandas()
FEATS = ["STORE_ID", "COMMODITY", "SLOT", "DOW", "IS_HOLIDAY", "IS_EVENT_DAY", "IS_PROMO", "LAG_21D", "LAG_28D", "DOW_AVG_8W"]
df = df[FEATS + ["PIECES_SOLD", "SPLIT"]]
for c in ["SLOT", "DOW", "IS_HOLIDAY", "IS_EVENT_DAY", "IS_PROMO"]:
    df[c] = df[c].astype("int64")
for c in ["LAG_21D", "LAG_28D", "DOW_AVG_8W", "PIECES_SOLD"]:
    df[c] = df[c].astype("float64")
train, val = df[df.SPLIT == "TRAIN"].drop(columns="SPLIT"), df[df.SPLIT == "VAL"].drop(columns="SPLIT")
print("train", len(train), "val", len(val), flush=True)

# Model pulled directly from Hugging Face (nvidia/Kumo-Tabular)
model = sdm.models.KumoTabular(task="regression", size="medium", device=dev)
print("weights loaded, VRAM GB:", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)

stypes = sdm.infer_stypes(df.drop(columns="SPLIT"), overrides={"STORE_ID": "categorical", "COMMODITY": "categorical", "PIECES_SOLD": "numerical"})
QUERY_N = 20_000
q = val.sample(QUERY_N, random_state=0)
rows = []
for n_ctx in [50_000, 100_000, 200_000, 350_000, len(train)]:
    ctx = train.sample(min(n_ctx, len(train)), random_state=0)
    both = pd.concat([ctx, q])
    t = sdm.TableTensor.from_pandas(df=both, stypes=stypes, device=dev)
    n = len(ctx)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.time()
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(x_context=t[:n].drop_columns("PIECES_SOLD"), y_context=t[:n, "PIECES_SOLD"],
                        x_query=t[n:].drop_columns("PIECES_SOLD"), num_estimators=1)
        torch.cuda.synchronize()
        p50 = out.numerical[:, 499].float().clamp(min=0).cpu().numpy()
        wmape = float(np.abs(q.PIECES_SOLD.values - p50).sum() / q.PIECES_SOLD.sum())
        r = dict(context_rows=n, query_rows=QUERY_N, peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                 seconds=round(time.time() - t0, 1), wmape_q500=round(wmape, 3), status="OK")
    except torch.cuda.OutOfMemoryError:
        r = dict(context_rows=n, query_rows=QUERY_N, peak_vram_gb=None, seconds=None, wmape_q500=None, status="OOM")
    print(r, flush=True); rows.append(r)
    del t
    if r["status"] == "OOM":
        break

session.create_dataframe(pd.DataFrame(rows)).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.C01_VRAM_TEST", mode="overwrite")
print("DONE", flush=True)
