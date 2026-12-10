"""Create one versioned Snowflake Dataset per cluster holding its history (context) rows: C01_CONTEXT..C45_CONTEXT @ AS_OF_2026_10_01."""
from sf import session
from snowflake.ml import dataset

s = session()
VERSION = "AS_OF_2026_10_01"
for i in range(1, 46):
    key = f"C{i:02d}"
    df = s.sql(f"SELECT FEATURES::OBJECT FEATURES, TARGET, PARTITION_KEY FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.UNBOUND_INPUT_10K "
                f"WHERE ROLE = 'HISTORY' AND PARTITION_KEY = '{key}'")  # MAP has no Parquet type; OBJECT does
    ds = dataset.create_from_dataframe(s, f"SYNTHETIC_STORE_DATA.KUMO_TESTING.{key}_CONTEXT", VERSION, input_dataframe=df,
                                       comment=f"Cluster {key} Kumo-Tabular context: 10k history rows (TARGET = actuals), as of 2026-10-01")
    print(ds.fully_qualified_name, VERSION, flush=True)
