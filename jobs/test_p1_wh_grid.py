"""Phase 1 warehouse grid: one partition (C01, 3-month horizon) on KUMO_SPO_WH2 (Snowpark-optimized Medium, MEMORY_16X).

Scope: 1 partition, UNIFORM history sampling. History {2.5k,5k,10k} x forecast chunk {500,2k} (TabArena-like sizes; median regression train set ~4.3k rows).
1 pass on every cell from smallest up, skipping cells projected > LIMIT s (quadratic extrapolation, worst case);
then 4 and 8 passes on cells where passes x 1-pass time < LIMIT. Each model version gets an untimed warm-up call
(warehouse resume + package/model load excluded). Appends to P1_WH_TIMING."""
import time
import numpy as np
from sf import session
from snowflake.ml.registry import Registry

LIMIT = 2400
s = session(); s.use_warehouse("KUMO_SPO_WH2")
m = Registry(session=s, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING").get_model("KUMO_TABULAR")
VERSIONS = {1: "NATIVE_MEDIUM_WH_1PASS", 4: "NATIVE_MEDIUM_WH_4PASS", 8: "NATIVE_MEDIUM_WH"}
T = "SYNTHETIC_STORE_DATA.KUMO_TESTING.C01_3M_P1"
X = lambda h, f: s.sql(f"SELECT FEATURES, TARGET, PARTITION_KEY FROM {T} WHERE H_UNIFORM<={h} OR F_RANK<={f}")

warmed = set()
def warm(passes):
    if passes in warmed: return
    while True:
        try: mv = m.version(VERSIONS[passes]); break
        except Exception: print(f"waiting for {VERSIONS[passes]}", flush=True); time.sleep(60)
    t0 = time.time(); mv.run(X(5, 5), function_name="predict", partition_column="PARTITION_KEY", params={"target_column": "TARGET"}).count()
    print(f"warm-up {VERSIONS[passes]}: {time.time()-t0:.0f}s", flush=True); warmed.add(passes)

def run(passes, h, f):
    warm(passes); mv = m.version(VERSIONS[passes])
    t0 = time.time()
    out = mv.run(X(h, f), function_name="predict", partition_column="PARTITION_KEY", params={"target_column": "TARGET"})
    out.write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.P1_WH_PRED_TMP", mode="overwrite")
    sec = time.time() - t0
    met = s.sql(f"""SELECT AVG(ABS(p.PREDICTION-t.ACTUAL)) MAE, SUM(ABS(p.PREDICTION-t.ACTUAL))/SUM(t.ACTUAL) WMAPE,
        SUM(p.PREDICTION-t.ACTUAL)/SUM(t.ACTUAL) BIAS, SUM(ABS(t.EXPECTED_PIECES-t.ACTUAL))/SUM(t.ACTUAL) FLOOR_WMAPE, COUNT(*) N
      FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.P1_WH_PRED_TMP p JOIN {T} t ON t.ROLE='FORECAST' AND t.F_RANK<={f}
       AND t.STORE_ID=p.OUTPUT_FEATURES:STORE_ID::STRING AND t.COMMODITY=p.OUTPUT_FEATURES:COMMODITY::STRING
       AND t.DOY=p.OUTPUT_FEATURES:DOY::INT AND t.SLOT=p.OUTPUT_FEATURES:SLOT::INT""").collect()[0]
    r = [["C01_P1", h, f, passes, "UNIFORM", "KUMO_SPO_WH2 (SPO Medium, MEMORY_16X)", round(sec, 1), None,
          round(met["MAE"], 4), round(met["WMAPE"], 4), round(met["BIAS"], 4), round(met["FLOOR_WMAPE"], 4)]]
    s.create_dataframe(r, schema=["PARTITION", "HISTORY_ROWS", "FORECAST_ROWS", "PASSES", "SAMPLING", "COMPUTE", "SECONDS",
                                  "PEAK_MEM_GB", "MAE", "WMAPE", "BIAS", "FLOOR_WMAPE"]) \
     .write.save_as_table("SYNTHETIC_STORE_DATA.KUMO_TESTING.P1_WH_TIMING", mode="append")
    print(f"RESULT passes={passes} hist={h} fc={f} seconds={sec:.1f} matched={met['N']} wmape={met['WMAPE']:.3f}", flush=True)
    return sec

CELLS = [(h, f) for h in [2500, 5000, 10000] for f in [500, 2000]]
prev = s.sql("SELECT HISTORY_ROWS, FORECAST_ROWS, SECONDS FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.P1_WH_TIMING WHERE PASSES=1").collect()
one = {(r[0], r[1]): r[2] for r in prev if (r[0], r[1]) in CELLS}
for h, f in CELLS:
    if (h, f) not in one: one[(h, f)] = run(1, h, f)
for passes in [4, 8]:
    for (h, f), t in sorted(one.items(), key=lambda kv: kv[1]):
        if passes * t > LIMIT:
            print(f"SKIP passes={passes} hist={h} fc={f} projected={passes*t:.0f}s", flush=True); continue
        run(passes, h, f)
print("DONE", flush=True)
