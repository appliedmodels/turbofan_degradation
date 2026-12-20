# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %pip install tensorflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import os
import numpy as np
import pandas as pd
import importlib.util

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# COMMAND ----------

base = "/Volumes/workspace/turbofan_degradation/sourcedata/"
base_output = "/Volumes/workspace/turbofan_degradation/outputfiles/"

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS workspace.turbofan_degradation;

# COMMAND ----------

"""
C-MAPSS turbofan degradation data — flat-file loader.

Reads the raw C-MAPSS text files (space-separated, no header)
and returns tidy pandas DataFrames with the RUL label attached.

All raw data is read through load_raw below.
"""
# --- column names ---------------------------------------------------------

SETTING_COLS = [f"setting_{i}" for i in (1, 2, 3)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTING_COLS + SENSOR_COLS

# --- core loader ----------------------------------------------------------

def load_raw(subset: str, data_dir: str, kind: str = "train") -> pd.DataFrame:
    """
    Load one C-MAPSS subset into a DataFrame.

    subset   : "FD001" .. "FD004"
    data_dir : folder containing train_FD00X.txt / test_FD00X.txt /
               RUL_FD00X.txt
    kind     : "train" or "test"
    """
    fname = f"{kind}_{subset}.txt"
    path = os.path.join(data_dir, fname)
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=COLUMNS,
    )
    if kind == "train":
        df = attach_rul(df)
    else:
        df = attach_rul(df, rul_file=os.path.join(data_dir, f"RUL_{subset}.txt"))
    return df


def attach_rul(df: pd.DataFrame, rul_file: str | None = None) -> pd.DataFrame:
    """
    Compute the Remaining Useful Life per row.

    train : RUL = max cycle of the unit - current cycle  (true run-to-failure)
    test  : rul_file provides the unit-level remaining RUL at the last
            observed cycle (the test series are truncated short of failure).
    """
    df = df.copy()
    if rul_file is None:
        last = df.groupby("unit")["cycle"].transform("max")
        df["RUL"] = last - df["cycle"]
    else:
        unit_rul = pd.read_csv(rul_file, header=None, names=["RUL"])
        unit_rul.insert(0, "unit", np.arange(1, len(unit_rul) + 1))
        # join on the last observed cycle of each test unit
        idx = df.groupby("unit")["cycle"].idxmax()
        df["RUL"] = np.nan
        df.loc[idx, "RUL"] = unit_rul.set_index("unit")["RUL"].reindex(
            df.loc[idx, "unit"]
        ).to_numpy()
        # remaining rows of the same unit keep a NaN: the true RUL is known
        # only at the final observed cycle
    return df


# --- modelling frame ------------------------------------------------------
# The limit of 125 is justified in the separate RUL cap notebook.
def piecewise_rul(df: pd.DataFrame, cap: int = 125) -> pd.DataFrame:
    """
    Right-censor the target: every RUL above the cap is set to the cap.
    Far from failure the sensors hardly change, so the exact RUL cannot
    be derived from them. The value 125 was measured on FD001.
    """
    df = df.copy()
    df["RUL_capped"] = df["RUL"].clip(upper=cap)
    return df


def load_data(load_id: int, data_dir: str):   

    print("Loading data for load_id = ", load_id)

    tr = load_raw("FD00" + str(load_id), data_dir, kind="train")
    te = load_raw("FD00" + str(load_id), data_dir, kind="test")

    print("train shape:", tr.shape)
    print("units:", tr["unit"].nunique())
    print("RUL at last cycle per unit — should all be 0:")
    last = tr[tr["cycle"] == tr.groupby("unit")["cycle"].transform("max")]
    print(last["RUL"].unique())
    print("per-unit cycle counts (min/median/max):",
          tr.groupby("unit")["cycle"].max().min(),
          tr.groupby("unit")["cycle"].max().median(),
          tr.groupby("unit")["cycle"].max().max())
    print("test RUL non-null rows (one per unit):", te["RUL"].notna().sum())
    print("===============================================")
    return tr, te


# --- quick sanity check -----------------------------------------------------

if __name__ == "__main__":
    tr_fd001, te_fd001 = load_data(1, base)
    

# COMMAND ----------

# Write the FD001 training data to the Delta table telemetry_fd001.
#
# Steps: load the raw NASA file, add the target column RUL_capped (limited
# to 125), select the sensors and save the result.
#
# Sensor selection: constant sensors carry no signal and are left out. The
# others are kept only if |Spearman correlation with RUL| >= 0.5. In FD001
# this keeps 12 of the 21 sensors; of the non-constant ones, sensor_9 and
# sensor_14 fall below the threshold.
#
# Re-running this cell replaces the table with a fresh copy; the raw files
# in the volume are never modified.

for load_id in [1]:
    table = f"workspace.turbofan_degradation.telemetry_fd00{load_id}"

    # Drop the existing table first so the new version is created from
    # scratch with only the selected columns.
    spark.sql(f"DROP TABLE IF EXISTS {table}")
    
    print("Selecting columns for data set = ", load_id)

    df = load_raw("FD00" + str(load_id), base, kind="train")
    df = piecewise_rul(df)                      # adds RUL_capped

    sensor_cols = [c for c in df.columns
                   if c.startswith("sensor_") and df[c].nunique() > 1]
    corr = df[sensor_cols].corrwith(df["RUL"], method="spearman")
    keep_sensors = list(corr[corr.abs() >= 0.5].index)

    out = df[["unit", "cycle"] + SETTING_COLS + ["RUL", "RUL_capped"] + keep_sensors]
    spark.createDataFrame(out).write \
        .mode("overwrite") \
        .saveAsTable("workspace.turbofan_degradation.telemetry_fd00" + str(load_id))
        
    print(corr)
    print(keep_sensors)
    print("===============================================")

# COMMAND ----------

# load the windowing module by explicit path
spec = importlib.util.spec_from_file_location(
    "rul_windowing", os.path.join(os.getcwd(), "rul_windowing.py"))
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)

# COMMAND ----------

# Tests for rul_windowing, on made-up data

def _fake(n_units=10, seed=0, test=False):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        life = int(rng.integers(20, 80))
        for c in range(1, life + 1):
            rows.append([u, c, life - c, *rng.normal(size=3)])
    df = pd.DataFrame(rows, columns=["unit", "cycle", "RUL", "s1", "s2", "s3"])
    if test:   # test files: true RUL only on the last cycle
        last = df.groupby("unit")["cycle"].transform("max") == df["cycle"]
        df.loc[~last, "RUL"] = np.nan
        df.loc[last, "RUL"] = 7.0
    return df


F = ["s1", "s2", "s3"]


def test_no_engine_in_both_train_and_val():
    tr, va = rw.split_engines(np.arange(1, 101), val_frac=0.2, seed=3)
    assert len(set(tr) & set(va)) == 0
    assert len(tr) + len(va) == 100 and len(va) == 20


def test_window_target_is_rul_at_last_cycle_and_capped():
    df = _fake()
    X, y_cap, y_raw, units = rw.make_train_windows(df, F, w=10, cap=30)
    g = df[df["unit"] == 1].sort_values("cycle")
    # first window of unit 1 ends at cycle 10
    assert np.allclose(X[0], g[F].to_numpy()[:10])
    assert y_raw[0] == g["RUL"].iloc[9]
    assert y_cap.max() <= 30 and np.all(y_cap == np.minimum(y_raw, 30))


def test_window_count():
    df = _fake()
    w = 10
    X, *_ = rw.make_train_windows(df, F, w=w)
    expected = sum(max(0, n - w + 1) for n in df.groupby("unit").size())
    assert len(X) == expected


def test_test_windows_last_cycles_and_padding():
    df = _fake(test=True)
    short = int(df.groupby("unit").size().min())
    w = short + 5
    X, y, units, padded = rw.make_test_windows(df, F, w=w, pad="edge")
    assert len(X) == df["unit"].nunique() and np.all(y == 7.0)
    u = padded[0]
    g = df[df["unit"] == u].sort_values("cycle")[F].to_numpy()
    assert np.allclose(X[list(units).index(u)][-len(g):], g)       # real data at the end
    assert np.allclose(X[list(units).index(u)][0], g[0])            # edge padding at the front
    X2, *_ = rw.make_test_windows(df, F, w=w, pad="drop")
    assert len(X2) == df["unit"].nunique() - len(padded)


def test_scaler_fitted_on_training_engines_only():
    tr_df, te_df = _fake(seed=1), _fake(seed=2, test=True)
    out = rw.prepare(tr_df, te_df, F, w=10, seed=0)
    tr_rows = tr_df[tr_df["unit"].isin(out["meta"]["train_units"])]
    assert np.allclose(out["meta"]["scaler_mean"], tr_rows[F].mean().to_numpy())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)

# COMMAND ----------

"""LSTM model definition for the turbofan degradation project.

Slots into the existing notebook pipeline:
- rul_windowing.prepare(...) returns data with keys:
    data["train"]["X"], data["train"]["y"]      (y = capped RUL, cap=125)
    data["val"]["X"],   data["val"]["y"]
    data["test"]["X"],  data["test"]["y_raw"]   (true RUL, one window per engine)
- X shape: (n_windows, 30, 15), float32: 12 sensors + 3 settings
- Split is per ENGINE (no engine in both train and val), and
  fit() shuffles only within the training set.

Plain Keras, no wrappers: every layer, hyperparameter and metric is
visible and documented as a modelling decision.
"""

# ----------------------------------------------------------------------
# 1. The model: fully explicit
# ----------------------------------------------------------------------
# Decisions:
# - Two stacked LSTMs: the first (return_sequences=True) learns a
#   per-cycle representation, the second compresses the window.
# - Linear output head: RUL is a regression target in cycles.
# - Loss = MSE on the CAPPED target: matches the training label
#   (RUL_capped, cap=125). Evaluation uses the true (uncapped) RUL.
# - Dropout (30%) after the dense layer, together with early stopping,
#   limits overfitting.

def build_lstm_model(input_shape, lstm_units=(96, 48), learning_rate=1e-3):
    """input_shape = (window_size, n_features), e.g. (30, 15)."""
    inputs = keras.Input(shape=input_shape)

    x = layers.LSTM(lstm_units[0], return_sequences=True)(inputs)
    x = layers.LSTM(lstm_units[1])(x)

    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1)(x)   # predicted RUL, capped regime

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=[keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model


# ----------------------------------------------------------------------
# 2. Training
# ----------------------------------------------------------------------
# EarlyStopping restores the best weights, so the model in memory after
# fit() is the best-validation epoch, not the last one.

def train_lstm(model, data, epochs=60, batch_size=256):
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_rmse", patience=8, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_rmse", factor=0.5, patience=4, min_lr=1e-5
        ),
    ]
    history = model.fit(
        data["train"]["X"], data["train"]["y"],
        validation_data=(data["val"]["X"], data["val"]["y"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    return history


# ----------------------------------------------------------------------
# 3. Evaluation
# ----------------------------------------------------------------------
# Two numbers:
# - RMSE against the TRUE (uncapped) test RUL, predictions clipped at 125
#   (the model never sees targets above 125, so it cannot honestly
#    predict higher; clipping puts it back in the true scale's regime).
# - NASA score: asymmetric, late predictions cost exponentially more.

def nasa_score(y_true, y_pred):
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def evaluate_lstm(model, data, cap=125):
    # test targets live under "y_raw" in rw.prepare: the true RUL,
    # which was never capped. Train/val have "y" (capped) and "y_raw".
    y_true = np.asarray(data["test"]["y_raw"], dtype=np.float32)
    y_pred = model.predict(data["test"]["X"], verbose=0).ravel()
    y_pred_clipped = np.clip(y_pred, None, cap)
    rmse = float(np.sqrt(np.mean((y_pred_clipped - y_true) ** 2)))
    return {"rmse": rmse, "nasa_score": nasa_score(y_true, y_pred_clipped)}


# ----------------------------------------------------------------------
# 4. Simpler models for comparison
# ----------------------------------------------------------------------
# - Mean: predict the mean capped training RUL for every engine.
# - Linear regression: one regression on the last cycle of each window,
#   with the same variables and the same limit of 125 as the LSTM.

def evaluate_baseline_mean(data):
    y_true = np.asarray(data["test"]["y_raw"], dtype=np.float32)
    y_pred = np.full_like(y_true, float(np.mean(data["train"]["y"])))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    return {"rmse": rmse, "nasa_score": nasa_score(y_true, y_pred)}


def predict_regression(data, cap=125):
    reg = LinearRegression().fit(data["train"]["X"][:, -1, :], data["train"]["y"])
    return np.clip(reg.predict(data["test"]["X"][:, -1, :]), None, cap)


def evaluate_regression(data, cap=125):
    y_true = np.asarray(data["test"]["y_raw"], dtype=np.float32)
    y_pred = predict_regression(data, cap)
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    return {"rmse": rmse, "nasa_score": nasa_score(y_true, y_pred)}


# COMMAND ----------

# training data: the FD001 table (12 sensors, 3 settings, RUL)
train_df = spark.table("workspace.turbofan_degradation.telemetry_fd001").toPandas()
sensors = [c for c in train_df.columns if c.startswith("sensor_")]
features = sensors + SETTING_COLS

# test data: raw NASA files, true RUL on the last cycle of each engine
te = load_raw("FD001", base, kind="test")

# what we need to know
print("shortest test series:", rw.shortest_series(te))
data = rw.prepare(train_df, te, features, w=30, cap=125)
print("train:", data["train"]["X"].shape)
print("val:  ", data["val"]["X"].shape)
print("test: ", data["test"]["X"].shape)
print("padded test engines:", data["meta"]["test_padded_units"])

# ----------------------------------------------------------------------
# 5. Run cell - train LSTM
# ----------------------------------------------------------------------
if __name__ == "__main__":
    keras.utils.set_random_seed(0)
    model = build_lstm_model(input_shape=data["train"]["X"].shape[1:])
    model.summary()

    train_lstm(model, data)

    print("mean:      ", evaluate_baseline_mean(data))
    print("regression:", evaluate_regression(data))
    print("lstm:      ", evaluate_lstm(model, data))

# COMMAND ----------

"""Evaluation of the LSTM on the 100 FD001 test engines."""

# --- predictions ----------------------------------------------------------

def get_predictions(model, data, cap=125):
    """Predicted (clipped) and true RUL per test engine, plus engine ids."""
    y_true = np.asarray(data["test"]["y_raw"], dtype=np.float32)
    y_pred = np.clip(model.predict(data["test"]["X"], verbose=0).ravel(), None, cap)
    units = np.asarray(data["test"]["units"])
    return units, y_true, y_pred


# --- the figure -----------------------------------------------------------

def plot_evaluation(model, data, cap=125):
    units, y_true, y_pred = get_predictions(model, data, cap)
    err = y_pred - y_true                       # >0 = too optimistic (predicted too late)
    rmse = float(np.sqrt(np.mean(err ** 2)))

    fig, ax1 = plt.subplots(figsize=(6.5, 6))

    # README plot: predicted vs true ---------------------------------------
    # Points on the diagonal are perfect. Above it the prediction is too
    # late, below it too early. The shaded band shows predictions that are
    # up to 13 cycles too late.
    lim = [0, max(y_true.max(), y_pred.max()) * 1.05]
    ax1.fill_between(lim, lim, [l + 13 for l in lim], alpha=0.12, color="tab:red",
                     label="up to 13 cycles too late")
    ax1.plot(lim, lim, "k--", lw=1, label="perfect prediction")
    ax1.scatter(y_true, y_pred, s=28, color="tab:blue", edgecolor="k", lw=0.3,
                label="test engine")
    ax1.set_xlabel("true RUL (cycles)")
    ax1.set_ylabel("predicted RUL (cycles)")
    ax1.set_title(f"Predicted vs true RUL  |  RMSE = {rmse:.1f}")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.set_xlim(lim); ax1.set_ylim(lim)

    fig.tight_layout()
    return fig


# --- run cell ---------------------------------------------------------------

if __name__ == "__main__":
    fig = plot_evaluation(model, data)
    fig.savefig(base_output + "lstm_predictions.png", dpi=150, bbox_inches="tight")
    plt.show()

    # the five engines with the largest LSTM error
    units, y_true, y_pred = get_predictions(model, data)
    y_reg = predict_regression(data)
    err = y_pred - y_true
    worst = np.argsort(-np.abs(err))[:5]
    print("worst engines (unit, true, lstm, error, regression):")
    for i in worst:
        print(f"  unit {units[i]:3d}:  true {y_true[i]:6.1f}  "
              f"lstm {y_pred[i]:6.1f}  err {err[i]:+6.1f}  regression {y_reg[i]:6.1f}")

# COMMAND ----------

# error by distance from failure (table in the README)
units, y_true, y_lstm = get_predictions(model, data)
err = y_lstm - y_true
for lo, hi in [(0, 25), (25, 50), (50, 125), (125, 200)]:
    m = (y_true > lo) & (y_true <= hi)
    print(f"RUL {lo}-{hi}: {m.sum()} engines, RMSE {np.sqrt(np.mean(err[m]**2)):.1f}, "
          f"largest error {np.abs(err[m]).max():.1f}")

# COMMAND ----------

# Check: does the sensor selection change if only the 80 training engines
# are used? True = the same 12 sensors.
d = load_raw("FD001", base)
d = d[d["unit"].isin(data["meta"]["train_units"])]
s = [c for c in SENSOR_COLS if d[c].nunique() > 1]
corr = d[s].corrwith(d["RUL"], method="spearman").abs()
print(sorted(corr[corr >= 0.5].index) == sorted(sensors))
