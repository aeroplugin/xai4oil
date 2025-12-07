import os
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import joblib
import sys
import json
import random
import platform

cpu_cores = os.cpu_count()
os.environ["OMP_NUM_THREADS"] = str(cpu_cores)
os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_cores)
os.environ["MKL_NUM_THREADS"] = str(cpu_cores)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_cores)
os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_cores)
os.environ["XGB_NUM_THREADS"] = str(cpu_cores)
print(f"[Apple Silicon] Using {cpu_cores} CPU threads.")

import shap
from lime.lime_tabular import LimeTabularExplainer

from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from statsmodels.tsa.arima.model import ARIMA
from fredapi import Fred

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except:
        pass


RANDOM_STATE = 42
set_seed(RANDOM_STATE)

load_dotenv()
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

OUT_DIR = "outputs"
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

def save_fig(fig, name, dpi=200):
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    logging.info(f"Saved figure: {path}")


def evaluate(name, preds, y, index=None):
    rmse = np.sqrt(mean_squared_error(y, preds))
    mae = mean_absolute_error(y, preds)
    r2 = r2_score(y, preds)
    logging.info(f"{name} → RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

    metrics_path = os.path.join(OUT_DIR, "metrics.csv")
    df = pd.DataFrame([{"model": name, "rmse": rmse, "mae": mae, "r2": r2}])
    if os.path.exists(metrics_path):
        df.to_csv(metrics_path, mode="a", header=False, index=False)
    else:
        df.to_csv(metrics_path, index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(12,4))
    if index is None: index = y.index
    ax.plot(index, y, label="Actual")
    ax.plot(index, preds, label="Predicted")
    ax.set_title(f"{name} Predictions vs Actual")
    ax.legend()
    save_fig(fig, f"{name.replace(' ', '_')}.png")

    return rmse, mae, r2

def download_fred(start, end):
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))

    series = {
        "WTI": "DCOILWTICO",
        "Brent": "POILBREUSDM",
        "HenryHub": "DHHNGSP",
        "Gold": "IR14270",
        "VIX": "VIXCLS",
        "SP500": "SP500",
        "DollarIndex": "DTWEXBGS",
        "TNX": "GS10",
        "CPI": "CPIAUCSL",
    }

    df = pd.DataFrame()
    for name, code in series.items():
        s = fred.get_series(code).loc[start:end]
        df[name] = s
        logging.info(f"Downloaded {name} ({code}): {len(s)} pts")

    df = df.ffill().bfill().sort_index()
    return df


def add_features(df):
    for col in df.columns:
        s = df[col]
        df[f"{col}_lag1"] = s.shift(1)
        df[f"{col}_roll3"] = s.shift(1).rolling(3).mean()
        df[f"{col}_roll_std"] = s.shift(1).rolling(3).std()
        df[f"{col}_diff1"] = s.shift(1) - s.shift(2)

    df["WTI_HH_ratio"] = df["WTI_lag1"] / df["HenryHub_lag1"]
    df["month"] = df.index.month
    df["dow"] = df.index.dayofweek

    df = df.dropna()
    return df

def nested_cv_and_train(X, y, holdout_days=252):
    hold_n = min(holdout_days, len(X)//5)

    X_train, X_hold = X.iloc[:-hold_n], X.iloc[-hold_n:]
    y_train, y_hold = y.iloc[:-hold_n], y.iloc[-hold_n:]

    rf_params_base = dict(n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1)

    xgb_params = dict(
        n_estimators=400,
        learning_rate=0.05,
        random_state=RANDOM_STATE,
        tree_method="hist",
        n_jobs=os.cpu_count(),
        device="cpu"
    )

    tscv_outer = TimeSeriesSplit(n_splits=3)
    tscv_inner = TimeSeriesSplit(n_splits=5)

    optuna_best = None
    outer_scores = []

    if OPTUNA_AVAILABLE:
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 600),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
            }
            model = RandomForestRegressor(**params)

            scores = []
            for tr_idx, va_idx in tscv_inner.split(X_train):
                Xtr, Xva = X_train.iloc[tr_idx], X_train.iloc[va_idx]
                ytr, yva = y_train.iloc[tr_idx], y_train.iloc[va_idx]
                model.fit(Xtr, ytr)
                preds = model.predict(Xva)
                scores.append(np.sqrt(mean_squared_error(yva, preds)))
            return np.mean(scores)

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=20, n_jobs=os.cpu_count())
        optuna_best = study.best_params
        logging.info(f"Optuna best: {optuna_best}")

    params_final = optuna_best if optuna_best else rf_params_base

    for fold, (tr_idx, va_idx) in enumerate(tscv_outer.split(X_train)):
        model = RandomForestRegressor(**params_final)
        model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        preds = model.predict(X_train.iloc[va_idx])
        fold_rmse = np.sqrt(mean_squared_error(y_train.iloc[va_idx], preds))
        outer_scores.append(fold_rmse)
        logging.info(f"Outer Fold {fold+1} RMSE={fold_rmse:.4f}")

    rf_final = RandomForestRegressor(**params_final)
    rf_final.fit(X_train, y_train)

    xgb_final = XGBRegressor(**xgb_params)
    xgb_final.fit(X_train, y_train)

    os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
    joblib.dump(rf_final, f"{OUT_DIR}/models/rf_final.pkl")
    joblib.dump(xgb_final, f"{OUT_DIR}/models/xgb_final.pkl")

    return rf_final, xgb_final, X_train, y_train, X_hold, y_hold

def arima_predict(y_train, steps):
    try:
        model = ARIMA(y_train, order=(5,1,0))
        fit = model.fit()
        return fit.forecast(steps)
    except:
        return np.full(steps, np.nan)


def prophet_predict(y_train, steps):
    if not PROPHET_AVAILABLE:
        return np.full(steps, np.nan)
    df = pd.DataFrame({"ds": y_train.index, "y": y_train.values})
    m = Prophet()
    m.fit(df)
    future = m.make_future_dataframe(periods=steps, freq="D")
    fc = m.predict(future)
    return fc["yhat"].iloc[-steps:].values

def shap_analysis(model, X_test):
    sample = X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE)
    explainer = shap.Explainer(model, sample)
    shap_vals = explainer(sample)

    shap.plots.beeswarm(shap_vals, show=False)
    save_fig(plt.gcf(), "shap_summary.png")

    imp = np.abs(shap_vals.values).mean(axis=0)
    df = pd.DataFrame({"feature": sample.columns, "mean_abs_shap": imp})
    df = df.sort_values("mean_abs_shap", ascending=False)
    df.to_csv(f"{OUT_DIR}/shap_importance.csv", index=False)

    return df


def lime_analysis(model, X_train, X_hold):
    explainer = LimeTabularExplainer(np.array(X_train),
                                     feature_names=X_train.columns.tolist(),
                                     mode="regression")
    for i in range(3):
        inst = X_hold.iloc[i].values
        exp = explainer.explain_instance(inst, model.predict, num_features=10)
        with open(f"{OUT_DIR}/lime_{i}.txt", "w") as f:
            f.write(str(exp.as_list()))

def main():
    start = "2013-01-01"
    end = "2025-01-01"
    holdout_days = 252

    df = download_fred(start, end)
    df = add_features(df)

    X = df.drop(columns=["WTI"])
    y = df["WTI"]

    rf, xgb, X_train, y_train, X_hold, y_hold = nested_cv_and_train(X, y, holdout_days)

    evaluate("RF_holdout", rf.predict(X_hold), y_hold, index=y_hold.index)
    evaluate("XGB_holdout", xgb.predict(X_hold), y_hold, index=y_hold.index)

    evaluate("ARIMA_holdout", arima_predict(y_train, len(y_hold)), y_hold, index=y_hold.index)
    evaluate("Prophet_holdout", prophet_predict(y_train, len(y_hold)), y_hold, index=y_hold.index)

    shap_analysis(rf, X_hold)
    lime_analysis(rf, X_train, X_hold)

    logging.info("Final script completed successfully.")


if __name__ == "__main__":
    main()
