import json
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

st.set_page_config(page_title="Sri Lanka Vehicle Price Predictor", layout="wide")
st.title("Sri Lanka Used Vehicle Price Predictor")
st.caption("CM4371 ML Project | CatBoost Regressor trained on ikman.lk listings")

@st.cache_resource
def load_assets():
    model = CatBoostRegressor()
    model.load_model("models/catboost_vehicle_price.cbm")
    with open("models/metadata.json") as f:
        meta = json.load(f)
    return model, meta

model, meta = load_assets()

tab_pred, tab_perf, tab_shap = st.tabs(["Price Prediction", "Model Performance", "SHAP Explainability"])

with tab_pred:
    st.subheader("Enter Vehicle Details")
    inputs = {}
    cols = st.columns(2)
    for idx, feat in enumerate(meta["features"]):
        with cols[idx % 2]:
            if feat in meta["cat_cols"]:
                inputs[feat] = st.selectbox(feat, meta["cat_values"][feat])
            else:
                r = meta["num_ranges"][feat]
                inputs[feat] = st.number_input(
                    feat,
                    min_value=float(r["min"]),
                    max_value=float(r["max"]),
                    value=float(r["median"])
                )

    asking_price = st.number_input("Optional: Ad Asking Price (LKR) to check deal fairness", min_value=0.0, value=0.0, step=100_000.0)

    if st.button("Predict Fair Market Price", type="primary"):
        row = pd.DataFrame([inputs])[meta["features"]]
        pred = float(model.predict(row)[0])
        mae = meta["metrics"]["catboost_test"]["MAE"]

        st.success(f"Estimated Market Price: **Rs. {pred:,.0f}**")
        st.info(f"Expected Range (±Test MAE): Rs. {max(0, pred - mae):,.0f} – Rs. {pred + mae:,.0f}")

        if asking_price > 0:
            diff = asking_price - pred
            if diff < -mae:
                st.write("**Deal Check:** Likely Underpriced / Good Deal")
            elif diff > mae:
                st.write("**Deal Check:** Likely Overpriced")
            else:
                st.write("**Deal Check:** Fair Market Price")

with tab_perf:
    st.subheader("Test Set Comparison: CatBoost vs Baseline Linear Regression")
    m = meta["metrics"]
    st.table(pd.DataFrame([
        {"Model": "Linear Regression (Baseline)", **m["linear_regression_test"]},
        {"Model": "CatBoost (Train)", **m["catboost_train"]},
        {"Model": "CatBoost (Validation)", **m["catboost_val"]},
        {"Model": "CatBoost (Test)", **m["catboost_test"]},
    ]))
    st.image("outputs/plots/actual_vs_predicted.png", caption="Actual vs Predicted Price")
    st.image("outputs/plots/residuals.png", caption="Residuals Distribution")

with tab_shap:
    st.subheader("Global Feature Importance (SHAP)")
    st.image("outputs/plots/shap_summary.png", caption="SHAP Summary Plot")