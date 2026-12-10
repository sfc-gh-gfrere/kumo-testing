"""Small warehouse test: native unbound Kumo-Tabular on Cluster 1 (2,000 history + 200 forecast rows)."""
import time
from sf import session
from snowflake.ml.registry import Registry

s = session(); s.use_warehouse("ML_PERF_WH")
mv = Registry(session=s, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING").get_model("KUMO_TABULAR").version("NATIVE_MEDIUM_WH")
X = s.table("SYNTHETIC_STORE_DATA.KUMO_TESTING.UNBOUND_SMALL").select("FEATURES", "TARGET", "PARTITION_KEY")
t0 = time.time()
r = mv.run(X, function_name="predict", partition_column="PARTITION_KEY", params={"target_column": "TARGET"}).cache_result()
print("rows", r.count(), "seconds", round(time.time() - t0, 1))
r.write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WH_SMALL_PRED", mode="overwrite")
r.show(3)
