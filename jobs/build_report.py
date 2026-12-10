"""Build reports/kumo_results.html from the result tables (data embedded, Chart.js via loadLibs)."""
import json, os, sys
from sf import session

s = session()
q = lambda sql: [r.as_dict() for r in s.sql(sql).collect()]
D = {
    "gpu_single": q("SELECT HISTORY_ROWS H, FORECAST_ROWS F, PASSES P, SECONDS S, PEAK_MEM_GB M FROM WK_GPU_SIZING ORDER BY P,H,F"),
    "wh_single": q("SELECT HISTORY_ROWS H, FORECAST_ROWS F, PASSES P, SECONDS S, MODEL_SECONDS_AVG MS, PEAK_MEM_GB M, STATUS FROM WK_WH_SIZING "
                   "WHERE TEST LIKE 'T1%' ORDER BY P,H,F"),
    "wh_conc": q("SELECT PARTITIONS N, HISTORY_ROWS H, FORECAST_ROWS F, PASSES P, SECONDS S, MODEL_SECONDS_AVG MS, PEAK_MEM_GB M, STATUS "
                 "FROM WK_WH_SIZING WHERE TEST LIKE 'T4%' ORDER BY H,F,N"),
    "wh_nodes": q("SELECT RUN, PARTITIONS N, HISTORY_ROWS H, PASSES P, COMPUTE C, SECONDS S, MODEL_SECONDS_AVG MS, PEAK_MEM_GB_MAX_PARTITION M "
                  "FROM WK_WH_TIMING ORDER BY C, P, H, N"),
    "gpu_45": q("SELECT RUN, COUNT(*) N, SUM(FORECAST_ROWS) F, ROUND(SUM(SECONDS),1) S, MAX(PEAK_MEM_GB) M, MIN(FORECAST_ROWS) FMIN, "
                "MAX(FORECAST_ROWS) FMAX FROM WK_GPU_TIMING GROUP BY 1 ORDER BY 1"),
    "acc": q("SELECT ROUND(SUM(ABS(PREDICTION-ACTUAL))/SUM(ACTUAL),3) WMAPE, ROUND(SUM(ABS(EXPECTED_PIECES-ACTUAL))/SUM(ACTUAL),3) FLOOR, "
             "ROUND(SUM(PREDICTION-ACTUAL)/SUM(ACTUAL),3) BIAS, COUNT(*) ROWS_ FROM WK_GPU_PRED"),
    "acc_protein": q("SELECT COMMODITY, ROUND(SUM(ABS(PREDICTION-ACTUAL))/SUM(ACTUAL),3) WMAPE, "
                     "ROUND(SUM(ABS(EXPECTED_PIECES-ACTUAL))/SUM(ACTUAL),3) FLOOR FROM WK_GPU_PRED GROUP BY 1 ORDER BY 1"),
    "vram_ref": q('SELECT "context_rows" H, "query_rows" F, "peak_vram_gb" M, "seconds" S FROM C01_VRAM_TEST ORDER BY 1'),
    "pass_ref": q('SELECT "passes" P, MEDIAN("seconds") S, MAX("peak_vram_gb") M, MAX("history_rows") H, MAX("forecast_rows") F '
                  'FROM GPU_PASS_TIMING WHERE "history_rows"=10000 GROUP BY 1 ORDER BY 1'),
}
for v in D.values():
    for r in v:
        for k, x in r.items():
            if hasattr(x, "__float__") and not isinstance(x, (int, float)):
                r[k] = float(x)
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")
tpl = open(os.path.join(R, "kumo_results.template.html")).read()
open(os.path.join(R, "kumo_results.html"), "w").write(tpl.replace("/*DATA*/null", json.dumps(D, default=str)))
print({k: len(v) for k, v in D.items()})
