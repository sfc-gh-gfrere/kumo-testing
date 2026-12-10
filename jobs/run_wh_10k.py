"""Full warehouse run: native unbound Kumo-Tabular, 45 cluster partitions (10k history + 20k forecast rows each)."""
import time
from sf import session
from snowflake.ml.registry import Registry

s = session(); s.use_warehouse("KUMO_SPO_WH")
mv = Registry(session=s, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING").get_model("KUMO_TABULAR").version("NATIVE_MEDIUM_WH")
X = s.table("SYNTHETIC_STORE_DATA.KUMO_TESTING.UNBOUND_INPUT_10K").select("FEATURES", "TARGET", "PARTITION_KEY")
t0 = time.time()
r = mv.run(X, function_name="predict", partition_column="PARTITION_KEY", params={"target_column": "TARGET"})
r.write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WH_10K_PRED", mode="overwrite")
print("seconds", round(time.time() - t0, 1), "rows", s.table("SYNTHETIC_STORE_DATA.KUMO_TESTING.WH_10K_PRED").count())
