"""
Windowing, engine split and scaling for the C-MAPSS RUL model.
 
Contract
    In : DataFrames as returned by load_raw / the telemetry tables
         (columns unit, cycle, RUL, sensor_...).
    Out: numpy arrays ready for Keras
         X : (n_windows, w, n_features)  float32
         y : (n_windows,)                float32, capped RUL at the window's last cycle
 
Decisions (each one a parameter, so it can be assessed later)
    w        window length; upper bound = shortest test series unless padding
    cap      RUL cap (125, from the detectability analysis)
    stride   step between consecutive training windows (1 = every cycle)
    pad      how test engines shorter than w are handled: "edge" repeats the
             first observed cycle at the front, "drop" leaves the engine out
    val_frac share of TRAINING ENGINES held out for validation (split by engine,
             never by window: overlapping windows of one engine would leak)
Scaling is fitted on the rows of the training engines only and applied
unchanged to validation and test.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
 
 
# --- facts that constrain the choices ----------------------------------------
 
def shortest_series(df: pd.DataFrame) -> int:
    """Length (in cycles) of the shortest engine series."""
    return int(df.groupby("unit")["cycle"].count().min())
 
 
# --- engine split -----------------------------------------------------------
 
def split_engines(units, val_frac: float = 0.2, seed: int = 0):
    """Random split of engine ids into train / validation (by engine)."""
    units = np.sort(np.unique(units))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(units)
    n_val = int(round(val_frac * len(units)))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])
 
 
# --- scaling ----------------------------------------------------------------
 
def fit_scaler(df: pd.DataFrame, features: list[str]) -> StandardScaler:
    """Fit on the rows given - pass training engines only."""
    return StandardScaler().fit(df[features].to_numpy(float))
 
 
def apply_scaler(df: pd.DataFrame, features: list[str], scaler: StandardScaler) -> pd.DataFrame:
    out = df.copy()
    out[features] = scaler.transform(df[features].to_numpy(float))
    return out
 
 
# --- windows ----------------------------------------------------------------
 
def make_train_windows(df: pd.DataFrame, features: list[str], w: int,
                       cap: int = 125, stride: int = 1):
    """
    All windows of length w per engine (step = stride).  Target = RUL at the
    window's last cycle, clipped at cap.  Engines shorter than w give no window.
    Returns X, y_capped, y_raw, units.
    """
    X, y_cap, y_raw, units = [], [], [], []
    for u, g in df.sort_values(["unit", "cycle"]).groupby("unit"):
        a = g[features].to_numpy(np.float32)
        rul = g["RUL"].to_numpy(np.float32)
        for end in range(w, len(g) + 1, stride):
            X.append(a[end - w:end])
            y_raw.append(rul[end - 1])
            units.append(u)
    X = np.stack(X).astype(np.float32)
    y_raw = np.array(y_raw, dtype=np.float32)
    y_cap = np.minimum(y_raw, cap).astype(np.float32)
    return X, y_cap, y_raw, np.array(units)
 
 
def make_test_windows(df: pd.DataFrame, features: list[str], w: int,
                      pad: str = "edge"):
    """
    One window per test engine: its last w cycles, where the true RUL is known.
    Target = UNCLIPPED true RUL (the evaluation protocol scores against it).
    Returns X, y_raw, units, padded_units.
    """
    if pad not in ("edge", "drop"):
        raise ValueError("pad must be 'edge' or 'drop'")
    X, y, units, padded = [], [], [], []
    for u, g in df.sort_values(["unit", "cycle"]).groupby("unit"):
        a = g[features].to_numpy(np.float32)
        true_rul = g["RUL"].iloc[-1]
        if np.isnan(true_rul):
            raise ValueError(f"unit {u}: no true RUL on the last cycle")
        if len(a) < w:
            if pad == "drop":
                continue
            a = np.vstack([np.repeat(a[:1], w - len(a), axis=0), a])
            padded.append(u)
        X.append(a[-w:])
        y.append(true_rul)
        units.append(u)
    return (np.stack(X).astype(np.float32), np.array(y, dtype=np.float32),
            np.array(units), np.array(padded))
 
 
# --- everything in one call -----------------------------------------------------
 
def prepare(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str],
            w: int, cap: int = 125, stride: int = 1, val_frac: float = 0.2,
            pad: str = "edge", seed: int = 0) -> dict:
    """Split by engine, scale on training engines, window all three sets."""
    tr_units, va_units = split_engines(train_df["unit"], val_frac, seed)
    tr = train_df[train_df["unit"].isin(tr_units)]
    va = train_df[train_df["unit"].isin(va_units)]
 
    scaler = fit_scaler(tr, features)
    tr, va, te = (apply_scaler(d, features, scaler) for d in (tr, va, test_df))
 
    X_tr, y_tr, y_tr_raw, u_tr = make_train_windows(tr, features, w, cap, stride)
    X_va, y_va, y_va_raw, u_va = make_train_windows(va, features, w, cap, stride)
    X_te, y_te, u_te, padded = make_test_windows(te, features, w, pad)
 
    return {
        "train": {"X": X_tr, "y": y_tr, "y_raw": y_tr_raw, "units": u_tr},
        "val":   {"X": X_va, "y": y_va, "y_raw": y_va_raw, "units": u_va},
        "test":  {"X": X_te, "y_raw": y_te, "units": u_te},
        "meta": {"features": list(features), "w": w, "cap": cap, "stride": stride,
                 "val_frac": val_frac, "pad": pad, "seed": seed,
                 "train_units": tr_units.tolist(), "val_units": va_units.tolist(),
                 "test_padded_units": padded.tolist(),
                 "shortest_test_series": shortest_series(test_df),
                 "scaler_mean": scaler.mean_.tolist(),
                 "scaler_scale": scaler.scale_.tolist()},
    }
 