"""Log NVIDIA Kumo-Tabular natively (unbound) to the Snowflake Model Registry."""
import pandas as pd
import sdm
from snowflake.ml.model._packager.model_handlers.tabular_foundation_model_adapters.kumo import KumoTabularEstimator
from snowflake.snowpark import Session
from snowflake.ml.registry import Registry

session = Session.builder.getOrCreate()
session.use_warehouse("ML_PERF_WH")
session.use_schema("SYNTHETIC_STORE_DATA.KUMO_TESTING")

# Unfitted module -> served unbound. Weights download from Hugging Face (nvidia/Kumo-Tabular) and are bundled.
module = sdm.models.KumoTabular(task="regression", size="medium", device="cpu")
# 1-pass variant: Snowflake's native Kumo estimator wrapper, unfitted (still unbound), num_estimators=1.
model = KumoTabularEstimator(module, task="regression", size="medium", num_estimators=1)

# Small sample (FEATURES + TARGET) for the registry smoke test and type refinement:
# >= 2 labeled rows and >= 1 null-target row.
s = session.sql("""
  (SELECT FEATURES, TARGET FROM UNBOUND_INPUT WHERE PARTITION_KEY='C01' AND ROLE='HISTORY' LIMIT 200)
  UNION ALL
  (SELECT FEATURES, TARGET FROM UNBOUND_INPUT WHERE PARTITION_KEY='C01' AND ROLE='FORECAST' LIMIT 20)""").to_pandas()
import json
s["FEATURES"] = s["FEATURES"].apply(lambda v: json.loads(v) if isinstance(v, str) else v)
s["TARGET"] = s["TARGET"].astype("float64")
print(s.head(3), flush=True)

reg = Registry(session=session, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING")
mv = reg.log_model(
    model,
    model_name="KUMO_TABULAR",
    version_name="NATIVE_MEDIUM_WH_1PASS",
    sample_input_data=s,
    target_platforms=["WAREHOUSE"],
    artifact_repository_map={"pip": "snowflake.snowpark.pypi_shared_repository"},
    options={"enable_explainability": False, "cuda_version": None},
    comment="nvidia/Kumo-Tabular medium regressor, native unbound, warehouse, 1 pass (context passed at inference, partitioned by cluster)",
)
print("REGISTERED", mv.fully_qualified_model_name, mv.version_name, flush=True)
for fn in mv.show_functions():
    print(fn["name"], fn["target_method_function_type"], fn["is_partitioned"], flush=True)
