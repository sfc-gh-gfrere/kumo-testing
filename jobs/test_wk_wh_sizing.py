"""7-day warehouse sizing on KUMO_SPO_WH3 (Snowpark-optimized MEDIUM, 1 node, 32 Python runtimes by default, MEMORY_16X 256GB).

T1 single partition (C01, WK_SINGLE): history {2.5k,5k,10k} x forecast {1k,4k} x passes {1,4,8}, smallest first.
   Skips a cell if projected time (scaled from the nearest smaller run) > LIMIT.
T4 concurrency: the same partition copied N times under different keys, N in {8,16,32}, 1 pass, smallest partition size first.
   Before each step: projected memory = N x single-partition peak; skip if > MEM_CAP_GB or a previous step for that size failed.
Every run: untimed warm-up per model version first; wall time, avg model time per partition and peak Python process memory
(GET_QUERY_OPERATOR_STATS). Appends to WK_WH_SIZING."""
import time
from sf import session
from snowflake.ml.registry import Registry

LIMIT, MEM_CAP_GB = 2400, 200
s = session(); s.use_warehouse("KUMO_SPO_WH3")
m = Registry(session=s, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING").get_model("KUMO_TABULAR")
VERSIONS = {1: "NATIVE_MEDIUM_WH_1PASS", 4: "NATIVE_MEDIUM_WH_4PASS", 8: "NATIVE_MEDIUM_WH"}
T = "SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_SINGLE"
COLS = ["TEST", "PARTITIONS", "HISTORY_ROWS", "FORECAST_ROWS", "PASSES", "COMPUTE", "STATUS", "SECONDS",
        "MODEL_SECONDS_AVG", "PEAK_MEM_GB", "QUERY_ID"]

def X(h, f, n=1):
    return s.sql(f"""SELECT t.FEATURES, t.TARGET, 'P'||LPAD(g.N,2,'0') PARTITION_KEY FROM {T} t
        CROSS JOIN (SELECT SEQ4() N FROM TABLE(GENERATOR(ROWCOUNT=>{n}))) g
        WHERE (t.ROLE='HISTORY' AND t.RNK<={h}) OR (t.ROLE='FORECAST' AND t.RNK<={f})""")

warmed = set()
def run(test, h, f, passes, n=1):
    mv = m.version(VERSIONS[passes])
    call = lambda df: mv.run(df, function_name="predict", partition_column="PARTITION_KEY", params={"target_column": "TARGET"})
    if passes not in warmed:
        t0 = time.time(); call(X(5, 5)).count(); warmed.add(passes); print(f"warm-up {VERSIONS[passes]}: {time.time()-t0:.0f}s", flush=True)
    t0 = time.time(); status, qid = "OK", None
    try:
        call(X(h, f, n)).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_WH_PRED_TMP", mode="overwrite")
        qid = s.sql("SELECT LAST_QUERY_ID()").collect()[0][0]
    except Exception as e:
        status = ("OOM: " if "memory" in str(e).lower() else "FAIL: ") + str(e)[:150]
    sec = time.time() - t0
    mem = model = None
    if qid:
        st = s.sql(f"""SELECT OPERATOR_STATISTICS:extension_functions:max_python_process_memory_usage::NUMBER M,
            OPERATOR_STATISTICS:extension_functions:python_udtf_end_partition_execution_time::NUMBER T,
            OPERATOR_STATISTICS:extension_functions:python_udtf_end_partition_invocations::NUMBER P
            FROM TABLE(GET_QUERY_OPERATOR_STATS('{qid}')) WHERE OPERATOR_TYPE='UserDefinedTableFunction'""").collect()
        if st:
            mem = round(max(r["M"] or 0 for r in st) / 1e9, 2)
            p = sum(r["P"] or 0 for r in st)
            model = round(sum(r["T"] or 0 for r in st) / 1000 / p, 1) if p else None
    row = [test, n, h, f, passes, "KUMO_SPO_WH3 (SPO MEDIUM, 32 runtimes)", status, round(sec, 1), model, mem, qid]
    print("RESULT", row, flush=True)
    s.create_dataframe([row], schema=COLS).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_WH_SIZING", mode="append")
    return status, sec, mem

# T1: single partition, smallest first, 1 pass -> 4 -> 8
cells = [(2500, 1000), (2500, 4000), (5000, 1000), (5000, 4000), (10000, 1000), (10000, 4000)]
single = {}
for passes in [1, 4, 8]:
    for h, f in cells:
        one = single.get((h, f, 1))
        proj = one[1] * passes if one else 2 * max([v[1] for (hh, ff, p), v in single.items() if p == 1] or [0])
        if proj > LIMIT:
            print(f"SKIP single passes={passes} hist={h} fc={f} projected={proj:.0f}s", flush=True); continue
        st, sec, mem = run("T1 single partition", h, f, passes)
        single[(h, f, passes)] = (st, sec, mem)
        if st != "OK":
            break

# T4: concurrency, 1 pass, smallest partition size first, 8 -> 16 -> 32 partitions
for h, f in [(2500, 1000), (5000, 1000), (10000, 1000), (10000, 4000)]:
    peak = (single.get((h, f, 1)) or (None, None, None))[2]
    for n in [8, 16, 32]:
        if peak and n * peak > MEM_CAP_GB:
            print(f"SKIP concurrency n={n} hist={h} fc={f} projected_mem={n*peak:.0f}GB", flush=True); break
        st, sec, mem = run("T4 concurrency", h, f, 1, n)
        if st != "OK":
            break
print("DONE", flush=True)
