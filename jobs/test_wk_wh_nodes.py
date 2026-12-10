"""7-day warehouse node scaling on KUMO_SPO_WH2 resized to Snowpark-optimized X-LARGE (4 nodes x 32 runtimes, MEMORY_16X).

Compare with the Large wave (WK_WH_TIMING: 64 chunks of 10k + 4k rows, 1 pass, 1773 s, avg 437 s model time per partition).
Runs (smallest projected first), with an untimed warm-up per model version:
  1 pass:   64 and 128 real chunk partitions from WK_INPUT_4K (10k history + <=4k forecast)
  4 passes: 64 and 128 copies of a small partition from WK_SINGLE (2.5k history + 1k forecast)
Skips a run if projected time (from the measured effective concurrency) > LIMIT.
Effective concurrency = partitions x avg model seconds / wall seconds. Appends to WK_WH_TIMING."""
import time
from sf import session
from snowflake.ml.registry import Registry

LIMIT = 2700
WH, COMPUTE = "KUMO_SPO_WH2", "KUMO_SPO_WH2 (SPO XLARGE, 4 nodes, 128 runtimes)"
s = session(); s.use_warehouse(WH)
m = Registry(session=s, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING").get_model("KUMO_TABULAR")
VERSIONS = {1: "NATIVE_MEDIUM_WH_1PASS", 4: "NATIVE_MEDIUM_WH_4PASS"}
COLS = ["RUN", "PARTITIONS", "PARTITIONS_SEEN", "HISTORY_ROWS", "FORECAST_ROWS", "PASSES", "COMPUTE", "SECONDS",
        "MODEL_SECONDS_AVG", "PEAK_MEM_GB_MAX_PARTITION", "QUERY_ID"]

def chunks(n):
    T = "SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_INPUT_4K"
    keys = f"SELECT DISTINCT CHUNK_KEY FROM {T} ORDER BY 1 LIMIT {n}"
    return s.sql(f"SELECT FEATURES, TARGET, CHUNK_KEY PARTITION_KEY FROM {T} WHERE CHUNK_KEY IN ({keys})"), 10000, 4000

def copies(n, h=2500, f=1000):
    return s.sql(f"""SELECT t.FEATURES, t.TARGET, 'P'||LPAD(g.N,3,'0') PARTITION_KEY FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_SINGLE t
        CROSS JOIN (SELECT SEQ4() N FROM TABLE(GENERATOR(ROWCOUNT=>{n}))) g
        WHERE (t.ROLE='HISTORY' AND t.RNK<={h}) OR (t.ROLE='FORECAST' AND t.RNK<={f})"""), h, f

def call(passes, df):
    return m.version(VERSIONS[passes]).run(df, function_name="predict", partition_column="PARTITION_KEY", params={"target_column": "TARGET"})

for p in VERSIONS:
    t0 = time.time(); call(p, copies(1, 5, 5)[0]).count(); print(f"warm-up {VERSIONS[p]}: {time.time()-t0:.0f}s", flush=True)

eff = {}
# 64 chunk partitions at 1 pass already recorded (1747 s, effective concurrency 15.9); resume with small partitions
plan = [("1 pass, small partitions", 1, copies, 64, 57), ("1 pass, small partitions", 1, copies, 128, 57),
        ("4 passes, small partitions", 4, copies, 64, 4 * 57), ("4 passes, small partitions", 4, copies, 128, 4 * 57)]
eff[1] = eff[4] = 16
for label, passes, src, n, model_est in plan:
    c = eff.get(passes, 64)  # assume 64 concurrent until measured
    proj = model_est * n / c
    if proj > LIMIT:
        print(f"SKIP {label} n={n} projected={proj:.0f}s", flush=True); continue
    df, h, f = src(n)
    t0 = time.time()
    try:
        call(passes, df).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_WH_PRED_TMP", mode="overwrite")
        qid = s.sql("SELECT LAST_QUERY_ID()").collect()[0][0]; status = "OK"
    except Exception as e:
        qid, status = None, str(e)[:150]
    sec = time.time() - t0
    mem = model = parts = None
    if qid:
        st = s.sql(f"""SELECT OPERATOR_STATISTICS:extension_functions:max_python_process_memory_usage::NUMBER M,
            OPERATOR_STATISTICS:extension_functions:python_udtf_end_partition_execution_time::NUMBER T,
            OPERATOR_STATISTICS:extension_functions:python_udtf_end_partition_invocations::NUMBER P
            FROM TABLE(GET_QUERY_OPERATOR_STATS('{qid}')) WHERE OPERATOR_TYPE='UserDefinedTableFunction'""").collect()
        if st:
            mem = round(max(r["M"] or 0 for r in st) / 1e9, 2); parts = sum(r["P"] or 0 for r in st)
            model = round(sum(r["T"] or 0 for r in st) / 1000 / parts, 1) if parts else None
            if model:
                eff[passes] = n * model / sec
    row = [f"7-day node scaling: {label}" + ("" if status == "OK" else f" [{status}]"), n, parts, h, f * n if src is copies else s.sql(f"SELECT COUNT(*) FROM ({df.queries['queries'][-1]}) WHERE TARGET IS NULL").collect()[0][0],
           passes, COMPUTE, round(sec, 1), model, mem, qid]
    print("RESULT", row, f"effective_concurrency={eff.get(passes, 0):.1f}", flush=True)
    s.create_dataframe([row], schema=COLS).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_WH_TIMING", mode="append")
print("DONE", flush=True)
