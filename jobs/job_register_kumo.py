"""Pull nvidia/Kumo-Tabular from Hugging Face and register it in the Snowflake Model Registry (CPU job)."""
import pandas as pd, torch, sdm
from huggingface_hub import hf_hub_download
from snowflake.snowpark import Session
from snowflake.ml.model import custom_model
from snowflake.ml.registry import Registry

SIZE, REV = "medium", "v1.0.1"
weights = hf_hub_download("nvidia/Kumo-Tabular", f"{SIZE}/regressor.pt", revision=REV)
print("pulled from Hugging Face:", weights, flush=True)

FEATURES = ["STORE_ID", "COMMODITY", "SLOT", "DOW", "IS_HOLIDAY", "IS_EVENT_DAY", "IS_PROMO", "LAG_21D", "LAG_28D", "DOW_AVG_8W"]
QUANTILES = ["q100", "q500", "q600", "q900"]


class KumoTabularForecaster(custom_model.CustomModel):
    """Kumo-Tabular in-context regressor. Rows with IS_CONTEXT=1 are history (with PIECES_SOLD);
    rows with IS_CONTEXT=0 are forecast. Returns quantiles for the forecast rows."""

    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = sdm.models.KumoTabular(task="regression", size=SIZE, pretrained=False, device=self.device)
        state = torch.load(self.context["weights"], map_location=self.device, weights_only=True)
        list(self.model.models.values())[0].load_state_dict(state, assign=True)
        self.model.eval()

    @custom_model.inference_api
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reset_index(drop=True)
        df = X[FEATURES + ["PIECES_SOLD"]].copy()
        stypes = sdm.infer_stypes(df, overrides={"STORE_ID": "categorical", "COMMODITY": "categorical", "PIECES_SOLD": "numerical"})
        t = sdm.TableTensor.from_pandas(df=df, stypes=stypes, device=self.device)
        is_ctx = torch.tensor(X["IS_CONTEXT"].values == 1)
        ci, qi = is_ctx.nonzero().squeeze(1), (~is_ctx).nonzero().squeeze(1)
        with torch.no_grad(), torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            out = self.model(x_context=t[ci].drop_columns("PIECES_SOLD"), y_context=t[ci, "PIECES_SOLD"],
                             x_query=t[qi].drop_columns("PIECES_SOLD"), num_estimators=1)
        q = pd.DataFrame(out.numerical.float().cpu().numpy(), columns=[f"q{i:03d}" for i in range(1, 1000)])[QUANTILES].clip(lower=0)
        q.insert(0, "ROW_ID", X.loc[qi.numpy(), "ROW_ID"].values)
        return q


session = Session.builder.getOrCreate()
session.use_warehouse("ML_PERF_WH")
# Small sanity sample from Cluster 1 (2,000 history rows + 200 forecast rows)
s = session.sql("""
  (SELECT 1 IS_CONTEXT, * EXCLUDE (CAL_DATE, SPLIT) FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.C01_TEST WHERE SPLIT='TRAIN' AND LAG_28D IS NOT NULL LIMIT 2000)
  UNION ALL
  (SELECT 0, * EXCLUDE (CAL_DATE, SPLIT) FROM SYNTHETIC_STORE_DATA.KUMO_TESTING.C01_TEST WHERE SPLIT='VAL' LIMIT 200)""").to_pandas()
s.insert(0, "ROW_ID", range(len(s)))
for c in ["SLOT", "DOW", "IS_HOLIDAY", "IS_EVENT_DAY", "IS_PROMO", "IS_CONTEXT", "ROW_ID"]:
    s[c] = s[c].astype("int64")
for c in ["LAG_21D", "LAG_28D", "DOW_AVG_8W", "PIECES_SOLD"]:
    s[c] = s[c].astype("float64")
s = s[["ROW_ID", "IS_CONTEXT"] + FEATURES + ["PIECES_SOLD"]]

m = KumoTabularForecaster(custom_model.ModelContext(artifacts={"weights": weights}))
pred = m.predict(s)
print("sanity predict:\n", pred.head(), flush=True)
from snowflake.ml.model import model_signature
sig = model_signature.infer_signature(input_data=s, output_data=pred)

reg = Registry(session=session, database_name="SYNTHETIC_STORE_DATA", schema_name="KUMO_TESTING")
mv = reg.log_model(m, model_name="KUMO_TABULAR", version_name="BASE_MEDIUM",
                   signatures={"predict": sig}, pip_requirements=["structured-data-models==0.3.0"],
                   target_platforms=["SNOWPARK_CONTAINER_SERVICES"],
                   comment="nvidia/Kumo-Tabular v1.0.1 medium regressor (foundation model, no context bundled)")
print("REGISTERED", mv.fully_qualified_model_name, mv.version_name, flush=True)
