"""Small GPU run_batch test: isolated GPU model KUMO_TABULAR_GPU on Cluster 1 (2,000 history + 200 forecast rows)."""
from sf import session
from snowflake.ml.registry import Registry
from snowflake.ml.model.batch_inference import InputSpec, OutputSpec, ResourcesSpec, SaveMode

s = session(); s.use_warehouse("ML_PERF_WH")
mv = Registry(session=s, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING").get_model("KUMO_TABULAR_GPU").version("NATIVE_MEDIUM")
X = s.table("SYNTHETIC_STORE_DATA.KUMO_TESTING.UNBOUND_SMALL").select("FEATURES", "TARGET", "PARTITION_KEY")
j = mv.run_batch(X, compute_pool="KUMO_NV_S_POOL", function_name="predict",
    input_spec=InputSpec(partition_column="PARTITION_KEY", params={"target_column": "TARGET"}),
    output_spec=OutputSpec(stage_location="@SYNTHETIC_STORE_DATA.KUMO_TESTING.BATCH_OUTPUT/gpu_small/", mode=SaveMode.OVERWRITE),
    resources_spec=ResourcesSpec(gpu_requests="1"))
print(j.id)
