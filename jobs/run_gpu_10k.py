"""Full GPU run: KUMO_TABULAR_GPU (native unbound) on A10G, 45 cluster partitions (10k history + 20k forecast rows) from a Hive-partitioned stage input.

Input is written with COPY INTO ... PARTITION BY ('PARTITION_KEY=' || PARTITION_KEY) because run_batch on a table
writes partition folders it can't discover (job exits at 'Discovering partition directories')."""
from sf import session
from snowflake.ml.registry import Registry
from snowflake.ml.model.batch_inference import InputSpec, OutputSpec, ResourcesSpec, SaveMode

s = session(); s.use_warehouse("ML_PERF_WH")
mv = Registry(session=s, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING").get_model("KUMO_TABULAR_GPU").version("NATIVE_MEDIUM")
j = mv.run_batch(input_stage_location="@SYNTHETIC_STORE_DATA.KUMO_TESTING.BATCH_OUTPUT/gpu_10k_input/",
    compute_pool="KUMO_NV_S_POOL", function_name="predict",
    input_spec=InputSpec(partition_column="PARTITION_KEY", params={"target_column": "TARGET"}),
    output_spec=OutputSpec(stage_location="@SYNTHETIC_STORE_DATA.KUMO_TESTING.BATCH_OUTPUT/gpu_10k/", mode=SaveMode.OVERWRITE),
    resources_spec=ResourcesSpec(gpu_requests="1"))
print(j.id)
