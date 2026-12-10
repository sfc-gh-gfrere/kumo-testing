"""Warehouse memory test: one cluster (C01) with 10k history and increasing forecast rows on KUMO_SPO_WH."""
import time
from sf import session
from snowflake.ml.registry import Registry
s = session(); s.use_warehouse("KUMO_SPO_WH")
mv = Registry(session=s, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING").get_model("KUMO_TABULAR").version("NATIVE_MEDIUM_WH")
T = "SYNTHETIC_STORE_DATA.KUMO_TESTING.UNBOUND_INPUT_10K"
for n_fc in [20000]:
    X = s.sql(f"(SELECT FEATURES,TARGET,PARTITION_KEY FROM {T} WHERE PARTITION_KEY='C01' AND ROLE='HISTORY') UNION ALL "
              f"(SELECT FEATURES,TARGET,PARTITION_KEY FROM {T} WHERE PARTITION_KEY='C01' AND ROLE='FORECAST' ORDER BY RANDOM(3) LIMIT {n_fc})")
    t0 = time.time()
    try:
        n = mv.run(X, function_name="predict", partition_column="PARTITION_KEY", params={"target_column": "TARGET"}).count()
        print(f"C01 10k hist + {n_fc} fc: OK rows={n} sec={time.time()-t0:.0f}", flush=True)
    except Exception as e:
        print(f"C01 10k hist + {n_fc} fc: FAIL sec={time.time()-t0:.0f} {str(e)[-110:]}", flush=True); break
