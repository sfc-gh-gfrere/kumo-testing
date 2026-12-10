"""Warehouse 1-pass timing: KUMO_TABULAR / NATIVE_MEDIUM_WH_1PASS on KUMO_SPO_WH2
(Snowpark-optimized Medium, MEMORY_16X, MAX_CONCURRENCY_LEVEL=1).
Scope: 1 cluster (C01), 10k history + 20k forecast rows, 1 pass. An untimed warm-up call
(5 history + 5 forecast rows) runs first so warehouse resume and package/model load are excluded."""
import time
from sf import session
from snowflake.ml.registry import Registry

s = session(); s.use_warehouse("KUMO_SPO_WH2")
mv = Registry(session=s, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING").get_model("KUMO_TABULAR").version("NATIVE_MEDIUM_WH_1PASS")
T = "SYNTHETIC_STORE_DATA.KUMO_TESTING.UNBOUND_INPUT_10K"
q = lambda n_h, n_f: s.sql(f"(SELECT FEATURES,TARGET,PARTITION_KEY FROM {T} WHERE PARTITION_KEY='C01' AND ROLE='HISTORY' LIMIT {n_h}) UNION ALL "
                          f"(SELECT FEATURES,TARGET,PARTITION_KEY FROM {T} WHERE PARTITION_KEY='C01' AND ROLE='FORECAST' ORDER BY RANDOM(3) LIMIT {n_f})")
run = lambda X: mv.run(X, function_name="predict", partition_column="PARTITION_KEY", params={"target_column": "TARGET"}).count()

t0 = time.time(); run(q(5, 5)); print(f"warm-up (5+5 rows): {time.time()-t0:.0f}s", flush=True)
t0 = time.time(); n = run(q(10000, 20000)); sec = time.time() - t0
print(f"RESULT C01 10k hist + 20k fc, 1 pass, KUMO_SPO_WH2: rows={n} seconds={sec:.1f}", flush=True)
s.create_dataframe([["C01", 10000, 20000, 1, "KUMO_SPO_WH2 (SPO Medium, MCL=1)", round(sec, 1)]],
                   schema=["CLUSTER", "HISTORY_ROWS", "FORECAST_ROWS", "PASSES", "COMPUTE", "SECONDS"]) \
 .write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WH_PASS_TIMING", mode="append")
