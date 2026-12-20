# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# =============================================================================
# Turbofan engine degradation (FD001): how to choose the RUL limit
# =============================================================================
#
# THE PROBLEM
#   "Remaining useful life" (RUL) is the number of cycles an engine has left
#   before failure. Far from failure the sensors hardly change, so they can
#   hardly tell RUL 150 from RUL 200. The RUL is therefore right-censored:
#   every value above a limit is set to that limit. This notebook measures
#   which limit the FD001 data supports.
#
# WHAT WE MEASURE
#   For every distance r from failure: can a logistic regression tell sensor
#   readings at RUL = r from readings at RUL = r + 20? The result is an AUC:
#       AUC = 1.0  -> perfectly distinguishable
#       AUC = 0.5  -> pure chance
#   Where the AUC falls to 0.5, this model no longer sees a difference of
#   20 cycles. The horizon is the largest r for which the lower edge of the
#   95% band is above 0.5, at r itself and at every smaller r.
#
# HOW WE KEEP THE MEASUREMENT HONEST
#   - 5-fold cross-validation, split by engine: every engine is scored by a
#     model that was not trained on it. Splitting by row would leak, because
#     consecutive rows of one engine are nearly identical.
#   - The same 5 groups are used for every r.
#   - A bootstrap over engines (500 resamples) gives a 95% band.
#
# INPUT
#   The table telemetry_fd001, created by the LSTM notebook. It contains the
#   12 sensors with |Spearman correlation with RUL| >= 0.5.
# =============================================================================
import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


VERSIONS = {"numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__}


# --- SMOOTHING ---------------------------------------------------------------

def add_rolling_means(df: pd.DataFrame, sensors: list[str], w: int) -> pd.DataFrame:
    """Replace each sensor value by the average of the last w cycles of the
    same engine. This removes cycle-to-cycle noise, and mimics the fact that
    the LSTM also gets to see a short history.

    The first w-1 cycles of each engine have no full window and are dropped.
    Side effect: averaging over a trailing window shifts every curve to
    lower r by up to about w/2 cycles. The robustness check below shows
    how much this matters.
    """
    out = df.sort_values(["unit", "cycle"]).copy()
    out[sensors] = (out.groupby("unit")[sensors]
                       .transform(lambda s: s.rolling(w, min_periods=w).mean()))
    return out.dropna(subset=sensors).reset_index(drop=True)


# --- DIVIDING THE ENGINES INTO 5 GROUPS --------------------------------------

def engine_folds(units: np.ndarray, k_folds: int, seed: int):
    """Split the engines into k_folds groups. One fixed split is made ONCE
    and reused for every r, so all points of the AUC curve are comparable.

    scikit-learn >= 1.6 can shuffle engines before splitting (better
    balance); older versions fall back to a fixed split by engine number.
    Either way, whole engines stay together in one group (no leakage).
    """
    try:
        gkf = GroupKFold(n_splits=k_folds, shuffle=True, random_state=seed)
        shuffled = True
    except TypeError:
        gkf = GroupKFold(n_splits=k_folds)
        shuffled = False
    folds = [units[te] for _, te in gkf.split(units, groups=units)]
    return folds, shuffled


# --- AUC, SAFE WHEN A COMPARISON HAS ONLY ONE SIDE ---------------------------

def auc(scores: np.ndarray, y: np.ndarray) -> float:
    """AUC; if the data happens to contain only positives or only negatives
    (possible in a bootstrap resample), return NaN instead of crashing."""
    if len(y) == 0 or y.min() == y.max():
        return np.nan
    return roc_auc_score(y, scores)


# --- HONEST SCORES FOR ONE COMPARISON ----------------------------------------

def oof_scores(pos: pd.DataFrame, neg: pd.DataFrame, sensors: list[str],
               folds: list[np.ndarray], lam: float):
    """Train a logistic regression to separate the two groups (pos -> 1,
    neg -> 0) and score every row with a model that did NOT train on its
    engine ("out-of-fold"). This is the honest score used for the AUC.

    Details:
      - The scaler (mean/standard deviation per sensor) is fitted on the
        training engines only; using all rows would leak test information.
      - class_weight="balanced": the two groups often have very different
        sizes; this stops the model from ignoring the smaller one.
      - lam is the strength of the L2 penalty (ridge): larger lam = simpler
        model. C = 1/lam is just how scikit-learn writes it.
    """
    data = pd.concat([pos.assign(y=1), neg.assign(y=0)], ignore_index=True)
    X = data[sensors].to_numpy(float)
    y = data["y"].to_numpy(int)
    units = data["unit"].to_numpy()

    oof = np.full(len(y), np.nan)
    for test_units in folds:                     # 5 rounds of cross-validation
        te = np.isin(units, test_units)          # rows of the held-out engines
        tr = ~te                                 # rows of the training engines
        if te.sum() == 0 or tr.sum() == 0 or y[tr].min() == y[tr].max():
            continue                             # nothing to train or test here
        scaler = StandardScaler().fit(X[tr])    # training engines only
        # C = 1/lam: objective 0.5*lam*||w||^2 + sum of weighted log-losses
        model = LogisticRegression(C=1.0 / lam, class_weight="balanced", max_iter=1000)
        model.fit(scaler.transform(X[tr]), y[tr])
        oof[te] = model.decision_function(scaler.transform(X[te]))

    ok = ~np.isnan(oof)                          # engines not in any fold are lost
    return oof[ok], y[ok], units[ok]


# --- BOOTSTRAP: RESAMPLE ENGINES, RECOMPUTE THE WHOLE CURVE -------------------

def bootstrap_curves(per_r: list[tuple], universe: np.ndarray,
                     n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Estimate the uncertainty of the whole AUC curve by bootstrapping
    over engines: draw 100 engines with replacement (some twice, some not
    at all), recompute the AUC at every r for that resample, repeat n_boot
    times. The result is a matrix of n_boot complete curves, one per row.

    One and the same engine draw is applied to every r, so each bootstrap
    draw is one plausible complete curve.

    What this uncertainty does and does not cover: it covers "we only saw
    100 engines, a different sample of engines would give a different
    curve". It does NOT cover "a refitted model would give different
    scores" (the scores stay fixed). It is an evaluation uncertainty, not
    a model uncertainty.
    """
    # For each r: for every engine, remember which rows belong to it.
    lookups = []
    for scores, y, units in per_r:
        lookups.append({u: np.flatnonzero(units == u) for u in np.unique(units)})

    M = np.full((n_boot, len(per_r)), np.nan)
    for b in range(n_boot):
        # draw: the engines picked, counts: how often each was picked
        draw, counts = np.unique(rng.choice(universe, size=len(universe), replace=True),
                                 return_counts=True)
        for j, ((scores, y, _), lk) in enumerate(zip(per_r, lookups)):
            # all rows of each picked engine, repeated as often as it was drawn
            parts = [np.tile(lk[u], c) for u, c in zip(draw, counts) if u in lk]
            if parts:
                idx = np.concatenate(parts)
                M[b, j] = auc(scores[idx], y[idx])
    return M


# --- SUMMARY PER r ------------------------------------------------------------

def _summarise(r_grid, per_r, M):
    """One row per r: the AUC, its 95% bootstrap band, and how much data
    went into it (positives, negatives, engines)."""
    rows = []
    for j, (r, (scores, y, units)) in enumerate(zip(r_grid, per_r)):
        rows.append({"r": int(r), "auc": auc(scores, y),
                     "lo": np.nanpercentile(M[:, j], 2.5),
                     "hi": np.nanpercentile(M[:, j], 97.5),
                     "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                     "n_engines": len(np.unique(units))})
    return pd.DataFrame(rows)


# --- HORIZON ------------------------------------------------------------------

def find_horizon(res: pd.DataFrame):
    """The largest r for which the model is still clearly better than chance:
    the lower edge of the 95% band is above 0.5 at r and at every smaller r.
    Returns None if this already fails at the first r."""
    above = (res["lo"] > 0.5).to_numpy()
    first_fail = np.argmin(above) if not above.all() else len(above)
    return int(res["r"].iloc[first_fail - 1]) if first_fail > 0 else None


# --- WINDOWS AT r  vs  WINDOWS AT r + delta ----------------------------------

def local_contrast_curve(df: pd.DataFrame, sensors: list[str],
                         w: int = 10, delta: int = 20,
                         r_grid: np.ndarray | None = None, half_band: int = 2,
                         min_engines: int = 20, k_folds: int = 5, lam: float = 1.0,
                         n_boot: int = 500, seed: int = 0):
    """AUC(r) for "windows at RUL = r" versus "windows at RUL = r + delta".
    Answers: does the signal still change measurably over delta cycles at
    distance r from failure? Where it does not, this model cannot resolve
    the RUL to within delta, which supports a limit there.

    Uses every engine that lives at least until r + delta + half_band. The r-grid simply stops where fewer
    than min_engines engines survive that long (near the end, only the
    long-lived engines remain, which would make comparisons unfair).
    """
    rng = np.random.default_rng(seed)
    feat = add_rolling_means(df, sensors, w)
    all_units = np.sort(feat["unit"].unique())
    folds, shuffled = engine_folds(all_units, k_folds, seed)

    # Longest usable RUL per engine after smoothing
    max_rul = feat.groupby("unit")["RUL"].max()
    if r_grid is None:
        r_grid = np.arange(0, 400, 5)

    kept_r, per_r = [], []
    for r in r_grid:
        units_r = max_rul[max_rul >= r + delta + half_band].index.to_numpy()
        if len(units_r) < min_engines:
            break                                   # grid ends where data runs out
        f = feat[feat["unit"].isin(units_r)]
        pos = f[(f["RUL"] - r).abs() <= half_band]
        neg = f[(f["RUL"] - (r + delta)).abs() <= half_band]
        kept_r.append(r)
        per_r.append(oof_scores(pos, neg, sensors, folds, lam))

    kept_r = np.array(kept_r)
    M = bootstrap_curves(per_r, all_units, n_boot, rng)
    res = _summarise(kept_r, per_r, M)

    info = {"measure": f"local contrast (delta = {delta})",
            "engines_total": df["unit"].nunique(),
            "engines_at_top_of_grid": int(res["n_engines"].iloc[-1]),
            "w": w, "delta": delta, "half_band": half_band,
            "min_engines": min_engines, "k_folds": k_folds, "lam": lam,
            "n_boot": n_boot, "seed": seed, "fold_shuffle": shuffled,
            "horizon": find_horizon(res), "versions": VERSIONS}
    return res, info, M


# --- PLOT -------------------------------------------------------------------

def plot_curve(res: pd.DataFrame, info: dict, ylabel: str, title: str = ""):
    """AUC against r: line = the estimate, shaded band = 95% bootstrap band.
    The dashed line at 0.5 is pure chance."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(res["r"], res["lo"], res["hi"], color="#2a6fdb", alpha=0.18,
                    linewidth=0, label="AUC, 95% bootstrap band (engines)")
    ax.plot(res["r"], res["auc"], color="#2a6fdb", linewidth=2, label="AUC (out-of-fold)")
    ax.axhline(0.5, color="#888888", linewidth=1, linestyle="--")
    ax.set_xlabel("Remaining useful life r (cycles)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.4, 1.02)
    ax.set_title(title or info["measure"], fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    return fig


# COMMAND ----------

# RESULT: readings at r against readings at r + 20
if __name__ == "__main__" and "spark" in globals():
    df = spark.table("workspace.turbofan_degradation.telemetry_fd001").toPandas()
    sensors = [c for c in df.columns if c.startswith("sensor_")]

    res_b, info_b, M_b = local_contrast_curve(df, sensors, delta=20)
    print(info_b)
    display(res_b)
    plot_curve(res_b, info_b, "AUC: windows at r vs r + 20",
               title="Can the sensors still see a difference of 20 cycles?")
    plt.show()

# COMMAND ----------

# ROBUSTNESS CHECK
# How much does the horizon move with the smoothing window w and the size of
# the contrast delta? A larger delta is easier to detect, so some shift with
# delta is expected. Only 200 bootstrap draws per setting, to keep this fast.
if __name__ == "__main__" and "spark" in globals():
    rows = []
    for delta in (10, 20, 30):
        for w in (5, 10, 20):
            _, inf, _ = local_contrast_curve(df, sensors, w=w, delta=delta, n_boot=500)
            rows.append({"delta": delta, "w": w, "horizon": inf["horizon"],
                         "engines_at_top_of_grid": inf["engines_at_top_of_grid"]})
    display(pd.DataFrame(rows))

# COMMAND ----------

# MAGIC %md
# MAGIC ### The RUL limit on FD001: summary
# MAGIC
# MAGIC **Question.** From which remaining useful life (RUL) onwards do the sensors no longer show a difference of 20 cycles?
# MAGIC
# MAGIC **Method.** FD001 training data, 12 selected sensors, smoothed with a 10-cycle trailing mean per engine. A logistic regression compares readings at RUL = r with readings at RUL = r + 20. It is scored with 5-fold cross-validation, split by engine, and the 95% bands come from a bootstrap over engines. 84 to 100 engines are used, up to r = 130.
# MAGIC
# MAGIC **Result.** The lower bound of the AUC stays above 0.5 up to r = 115. From r = 125 on, the AUC is about 0.5: this model can no longer tell r from r + 20.
# MAGIC
# MAGIC **Conclusion.** The limit is set at **125** cycles. This is a modelling choice based on this experiment, not a physical boundary.
# MAGIC
# MAGIC **Limitations.**
# MAGIC - The result depends on the size of the contrast: a difference larger than 20 cycles is easier to detect.
# MAGIC - The smoothing shifts the curve to lower r by up to about 5 cycles.
# MAGIC - Only a logistic regression was tested. Another model may still find information above 125.
# MAGIC - A separate comparison with engines at least 200 cycles from failure, not included here, still showed a weak difference at r = 170.
# MAGIC - The bootstrap covers which engines were observed, not the refitting of the model. One random seed was used.
# MAGIC - The limit has not been tested against other limits in the LSTM.
