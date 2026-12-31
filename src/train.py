import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
import shap

from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("data/cleaned_vehicles.csv")
TARGET = "Price"
X = df.drop(columns=[TARGET])
y = df[TARGET]

cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

# 70 / 15 / 15 split
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.1765, random_state=42)

def eval_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"RMSE": float(rmse), "MAE": float(mae), "R2": float(r2)}

# 1. Baseline: Linear Regression
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
lr_pipe = Pipeline([("prep", preprocessor), ("model", LinearRegression())])
lr_pipe.fit(X_train, y_train)
lr_test_metrics = eval_metrics(y_test, lr_pipe.predict(X_test))
print("Baseline Linear Regression (Test):", lr_test_metrics)

# 2. Main Model: CatBoost Regressor tuned with Optuna
def objective(trial):
    params = {
        "iterations": trial.suggest_int("iterations", 300, 1200, step=100),
        "depth": trial.suggest_int("depth", 4, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        "random_seed": 42,
        "loss_function": "RMSE",
        "verbose": 0,
    }
    model = CatBoostRegressor(**params)
    model.fit(X_train, y_train, cat_features=cat_cols, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=False)
    preds = model.predict(X_val)
    return np.sqrt(mean_squared_error(y_val, preds))

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=15)
best_params = study.best_params
print("Best CatBoost params:", best_params)

best_model = CatBoostRegressor(**best_params, random_seed=42, loss_function="RMSE", verbose=0)
best_model.fit(X_train, y_train, cat_features=cat_cols, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=False)

cb_train_metrics = eval_metrics(y_train, best_model.predict(X_train))
cb_val_metrics = eval_metrics(y_val, best_model.predict(X_val))
cb_test_preds = best_model.predict(X_test)
cb_test_metrics = eval_metrics(y_test, cb_test_preds)
print("CatBoost (Test):", cb_test_metrics)

# Save model & metadata for Streamlit app
best_model.save_model("models/catboost_vehicle_price.cbm")
metadata = {
    "features": X.columns.tolist(),
    "cat_cols": cat_cols,
    "num_cols": num_cols,
    "cat_values": {c: sorted(X[c].unique().tolist()) for c in cat_cols},
    "num_ranges": {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())} for c in num_cols},
    "best_params": best_params,
    "metrics": {
        "linear_regression_test": lr_test_metrics,
        "catboost_train": cb_train_metrics,
        "catboost_val": cb_val_metrics,
        "catboost_test": cb_test_metrics,
    }
}
with open("models/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# Save Actual vs Predicted Plot
plt.figure(figsize=(7, 5))
plt.scatter(y_test, cb_test_preds, alpha=0.5)
lims = [min(y_test.min(), cb_test_preds.min()), max(y_test.max(), cb_test_preds.max())]
plt.plot(lims, lims, "r--")
plt.xlabel("Actual Price (LKR)")
plt.ylabel("Predicted Price (LKR)")
plt.title("Actual vs Predicted Vehicle Price (CatBoost)")
plt.tight_layout()
plt.savefig("outputs/plots/actual_vs_predicted.png", dpi=150)
plt.close()

# Save Residual Plot
residuals = y_test - cb_test_preds
plt.figure(figsize=(7, 5))
plt.hist(residuals, bins=30, edgecolor="black")
plt.xlabel("Residual (Actual - Predicted LKR)")
plt.ylabel("Count")
plt.title("Residuals Distribution (CatBoost Test Set)")
plt.tight_layout()
plt.savefig("outputs/plots/residuals.png", dpi=150)
plt.close()

# Save SHAP Summary Plot
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig("outputs/plots/shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

print("Training, evaluation, and SHAP plots saved successfully!")