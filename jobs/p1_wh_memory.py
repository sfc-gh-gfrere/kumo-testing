"""Backfill warehouse peak memory per run from GET_QUERY_OPERATOR_STATS (UDTF extension_functions).

For each successful CTAS into P1_WH_PRED_TMP on KUMO_SPO_WH2 (one per timed run), record:
  max_python_process_memory_usage -> PEAK_MEM_GB (peak of the largest Python process = per-partition peak)
  python_udtf_end_partition_execution_time -> MODEL_SECONDS (time inside the model for the partition)
and match it to the P1_WH_TIMING row with the nearest SECONDS. Writes P1_WH_MEMORY (overwrite)."""
from sf import session

s = session()
qs = s.sql("""SELECT QUERY_ID, TOTAL_ELAPSED_TIME/1000 SEC FROM TABLE(INFORMATION_SCHEMA.QUERY_HISTORY_BY_WAREHOUSE(
    WAREHOUSE_NAME=>'KUMO_SPO_WH2', RESULT_LIMIT=>1000)) WHERE QUERY_TEXT ILIKE 'CREATE%P1_WH_PRED_TMP%' AND EXECUTION_STATUS='SUCCESS'""").collect()
runs = s.sql("SELECT HISTORY_ROWS, FORECAST_ROWS, PASSES, SECONDS FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.P1_WH_TIMING").collect()
rows = []
for qid, sec in qs:
    st = s.sql(f"""SELECT OPERATOR_STATISTICS:extension_functions:max_python_process_memory_usage::NUMBER M,
        OPERATOR_STATISTICS:extension_functions:python_udtf_end_partition_execution_time::NUMBER T,
        OPERATOR_STATISTICS:extension_functions:python_udtf_end_partition_invocations::NUMBER P
        FROM TABLE(GET_QUERY_OPERATOR_STATS('{qid}')) WHERE OPERATOR_TYPE='UserDefinedTableFunction'""").collect()
    if not st:
        continue
    r = min(runs, key=lambda x: abs(float(x["SECONDS"]) - float(sec)))
    rows.append([r["HISTORY_ROWS"], r["FORECAST_ROWS"], r["PASSES"], int(st[0]["P"] or 0), round(float(sec), 1),
                 round((st[0]["T"] or 0) / 1000, 1), round((st[0]["M"] or 0) / 1e9, 2), qid])
s.create_dataframe(rows, schema=["HISTORY_ROWS", "FORECAST_ROWS", "PASSES", "PARTITIONS", "QUERY_SECONDS", "MODEL_SECONDS",
                                 "PEAK_MEM_GB", "QUERY_ID"]).write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.P1_WH_MEMORY", mode="overwrite")
for r in sorted(rows):
    print(r[:7])
