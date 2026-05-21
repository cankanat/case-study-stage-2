from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.abs(y_true) > 1e-6
    if not mask.any():
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def _mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray,
          season: int = 12) -> float:
    if len(y_train) <= season:
        return np.nan
    naive_err = np.mean(np.abs(y_train[season:] - y_train[:-season]))
    if naive_err < 1e-9:
        return np.nan
    return float(np.mean(np.abs(y_true - y_pred)) / naive_err)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray,
             y_train: np.ndarray | None = None) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = _safe_mape(y_true, y_pred)
    out = {"MAE": mae, "RMSE": rmse, "MAPE": mape}
    if y_train is not None:
        out["MASE"] = _mase(y_true, y_pred, y_train)
    return out


def build_features(
    series: pd.DataFrame,
    target: str = "brut_kutu",
    mf_col: str | None = "mf_oran",
) -> pd.DataFrame:
    df = series.sort_values("tarih").reset_index(drop=True).copy()
    df["y"] = df[target]
    df["ay"] = df["tarih"].dt.month
    df["ay_sin"] = np.sin(2 * np.pi * df["ay"] / 12)
    df["ay_cos"] = np.cos(2 * np.pi * df["ay"] / 12)
    df["trend"] = np.arange(len(df))

    for lag in (1, 2, 3, 6, 12):
        df[f"lag{lag}"] = df["y"].shift(lag)
    for w in (3, 6, 12):
        df[f"roll{w}_mean"] = df["y"].shift(1).rolling(w).mean()

    if mf_col is not None and mf_col in df.columns:
        for lag in (1, 2, 12):
            df[f"mf_lag{lag}"] = df[mf_col].shift(lag)

    return df

                
def seasonal_naive_forecast(train: pd.Series, horizon: int = 1, season: int = 12) -> np.ndarray:
    out = []
    history = list(train.values)
    for _ in range(horizon):
        out.append(history[-season] if len(history) >= season else history[-1])
        history.append(out[-1])
    return np.array(out)


def fit_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_cols: Sequence[str],
    seed: int = 42,
):
    import lightgbm as lgb

    model = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=15,
        min_data_in_leaf=5,
        feature_fraction=0.9,
        bagging_fraction=0.9,
        bagging_freq=3,
        random_state=seed,
        verbose=-1,
    )
    model.fit(X_train[list(feature_cols)], y_train)
    return model

@dataclass
class WalkForwardResult:
    pazar: str
    urun: str
    truth: pd.Series
    naive: pd.Series
    lgbm: pd.Series
    lgbm_no_mf: pd.Series


def walk_forward_one(
    series: pd.DataFrame,
    test_h: int = 12,
    target: str = "brut_kutu",
) -> WalkForwardResult:
    feat_full = build_features(series, target=target, mf_col="mf_oran")

    base_cols = [
        "ay", "ay_sin", "ay_cos", "trend",
        "lag1", "lag2", "lag3", "lag6", "lag12",
        "roll3_mean", "roll6_mean", "roll12_mean",
    ]
    mf_cols = ["mf_lag1", "mf_lag2", "mf_lag12"]

    n = len(feat_full)
    if n - test_h < 24:
        test_h = max(1, n - 24)

    idx_test = range(n - test_h, n)
    truth, naive_pred, lgbm_pred, lgbm_no_mf_pred = [], [], [], []
    tarih_test = []

    for i in idx_test:
        train = feat_full.iloc[:i].dropna(subset=base_cols + ["y"])
        if len(train) < 18:
            continue
        row = feat_full.iloc[i:i+1]
        if row["y"].isna().any():
            continue

        # Seasonal naive
        y_hist = feat_full.iloc[:i]["y"]
        naive_pred.append(seasonal_naive_forecast(y_hist, horizon=1, season=12)[0])

        # LightGBM with MF
        train_mf = train.dropna(subset=mf_cols)
        if len(train_mf) >= 18 and not row[mf_cols].isna().any().any():
            m = fit_lgbm(train_mf, train_mf["y"].values, base_cols + mf_cols)
            lgbm_pred.append(float(m.predict(row[base_cols + mf_cols])[0]))
        else:
            lgbm_pred.append(np.nan)

        # LightGBM without MF (ablasyon)
        m2 = fit_lgbm(train, train["y"].values, base_cols)
        lgbm_no_mf_pred.append(float(m2.predict(row[base_cols])[0]))

        truth.append(float(row["y"].iloc[0]))
        tarih_test.append(row["tarih"].iloc[0])

    idx = pd.DatetimeIndex(tarih_test)
    return WalkForwardResult(
        pazar=series["pazar"].iloc[0],
        urun=series["urun"].iloc[0],
        truth=pd.Series(truth, index=idx, name="truth"),
        naive=pd.Series(naive_pred, index=idx, name="naive"),
        lgbm=pd.Series(lgbm_pred, index=idx, name="lgbm"),
        lgbm_no_mf=pd.Series(lgbm_no_mf_pred, index=idx, name="lgbm_no_mf"),
    )


def evaluate_all(
    df_long: pd.DataFrame,
    test_h: int = 12,
) -> tuple[pd.DataFrame, list[WalkForwardResult]]:
    s1 = df_long[df_long["sirket"] == "Şirket 1"].copy()
    results: list[WalkForwardResult] = []
    rows = []
    for (pazar, urun), grp in s1.groupby(["pazar", "urun"]):
        grp_valid = grp.dropna(subset=["brut_kutu"]).sort_values("tarih")
        if len(grp_valid) < 36:
            continue
        res = walk_forward_one(grp_valid, test_h=test_h)
        if len(res.truth) == 0:
            continue
        results.append(res)
        train_full = grp_valid["brut_kutu"].values[:-len(res.truth)] if len(res.truth) else None

        for name, pred in [("Seasonal Naive", res.naive),
                           ("LightGBM (MF dahil)", res.lgbm),
                           ("LightGBM (MF hariç)", res.lgbm_no_mf)]:
            common = res.truth.index.intersection(pred.dropna().index)
            if len(common) == 0:
                continue
            m = _metrics(res.truth.loc[common].values, pred.loc[common].values,
                         y_train=train_full)
            rows.append({"pazar": pazar, "urun": urun, "model": name, **m})
    metrics_df = pd.DataFrame(rows)
    return metrics_df, results
