"""7-day warehouse sizing: one full wave on KUMO_SPO_WH2 (Snowpark-optimized LARGE = 2 nodes x 32 Python runtimes, MEMORY_16X).

Scope: 64 of the 742 chunk partitions (WK_INPUT_4K, the first 64 by key: clusters C01-C0x), each 10k history + <=4k forecast rows.
1 pass, then 4 passes. Default runtimes per node (32) untouched. An untimed warm-up call per model version comes first.
Per query from GET_QUERY_OPERATOR_STATS: peak Python process memory (= largest partition), model time per partition.
Appends to WK_WH_TIMING."""
import time
from sf import session
from snowflake.ml.registry import Registry

s = session(); s.use_warehouse("KUMO_SPO_WH2")
m = Registry(session=s, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING").get_model("KUMO_TABULAR")
T = "SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_INPUT_4K"
KEYS = f"SELECT DISTINCT CHUNK_KEY FROM {T} ORDER BY 1 LIMIT 64"
X = s.sql(f"SELECT FEATURES, TARGET, CHUNK_KEY FROM {T} WHERE CHUNK_KEY IN ({KEYS})")
W = s.sql(f"(SELECT FEATURES, TARGET, CHUNK_KEY FROM {T} WHERE CHUNK_KEY='C01_00' AND ROLE='HISTORY' LIMIT 5) UNION ALL "
          f"(SELECT FEATURES, TARGET, CHUNK_KEY FROM {T} WHERE CHUNK_KEY='C01_00' AND ROLE='FORECAST' LIMIT 5)")
n_fc = s.sql(f"SELECT COUNT(*) FROM {T} WHERE ROLE='FORECAST' AND CHUNK_KEY IN ({KEYS})").collect()[0][0]

for passes, v in [(1, "NATIVE_MEDIUM_WH_1PASS"), (4, "NATIVE_MEDIUM_WH_4PASS")]:
    mv = m.version(v)
    run = lambda df: mv.run(df, function_name="predict", partition_column="CHUNK_KEY", params={"target_column": "TARGET"})
    t0 = time.time(); run(W).count(); print(f"warm-up {v}: {time.time()-t0:.0f}s", flush=True)
    t0 = time.time(); run(X).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_WH_PRED_TMP", mode="overwrite")
    sec = time.time() - t0
    qid = s.sql("SELECT LAST_QUERY_ID()").collect()[0][0]
    st = s.sql(f"""SELECT OPERATOR_STATISTICS:extension_functions:max_python_process_memory_usage::NUMBER M,
        OPERATOR_STATISTICS:extension_functions:python_udtf_end_partition_execution_time::NUMBER T,
        OPERATOR_STATISTICS:extension_functions:python_udtf_end_partition_invocations::NUMBER P
        FROM TABLE(GET_QUERY_OPERATOR_STATS('{qid}')) WHERE OPERATOR_TYPE='UserDefinedTableFunction'""").collect()
    mem = round(max(r["M"] or 0 for r in st) / 1e9, 2) if st else None
    parts = sum(r["P"] or 0 for r in st) if st else None
    model_avg = round(sum(r["T"] or 0 for r in st) / 1000 / parts, 1) if parts else None
    row = ["7-day, one wave", 64, parts, 10000, n_fc, passes, "KUMO_SPO_WH2 (SPO LARGE, 64 runtimes)", round(sec, 1), model_avg, mem, qid]
    print("RESULT", row, flush=True)
    s.create_dataframe([row], schema=["RUN", "PARTITIONS", "PARTITIONS_SEEN", "HISTORY_ROWS", "FORECAST_ROWS", "PASSES", "COMPUTE",
                                      "SECONDS", "MODEL_SECONDS_AVG", "PEAK_MEM_GB_MAX_PARTITION", "QUERY_ID"]) \
     .write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WK_WH_TIMING", mode="append")
print("DONE", flush=True)
