"""
Task 3 - Linear Regression (AI & ML Internship)
Diamond price prediction: simple + multiple linear regression, with
assumption diagnostics, multicollinearity analysis and a log-log improvement.

Usage:  python linear_regression.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

SEED = 42
ROOT = Path(__file__).parent
RES = ROOT  # flat layout: outputs are saved next to the script
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})


# ------------------------------------------------------------------ 1. data
def load_clean(path):
    raw = pd.read_csv(path)
    log = {"raw_rows": len(raw)}

    df = raw.drop_duplicates()
    log["duplicates_removed"] = len(raw) - len(df)

    # physically impossible: zero dimensions; extreme data-entry outliers
    bad = (df[["x", "y", "z"]] == 0).any(axis=1) | (df["y"] > 20) | (df["z"] > 10)
    log["invalid_rows_removed"] = int(bad.sum())
    df = df[~bad].reset_index(drop=True)
    log["missing_values"] = int(df.isna().sum().sum())
    log["clean_rows"] = len(df)
    return df, log


def encode(df, dims=True):
    """One-hot encode cut/color/clarity (baselines: Fair, D, I1 = worst grade)."""
    cats = {
        "cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
        "color": ["J", "I", "H", "G", "F", "E", "D"],       # J worst -> D best
        "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
    }
    X = df.drop(columns=["price"]).copy()
    for c, order in cats.items():
        X[c] = pd.Categorical(X[c], categories=order)
    X = pd.get_dummies(X, columns=list(cats), drop_first=True, dtype=int)
    if not dims:
        X = X.drop(columns=["x", "y", "z"])
    return X


def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def vif(X):
    out = []
    for c in X.columns:
        o = X.drop(columns=[c])
        r2 = LinearRegression().fit(o, X[c]).score(o, X[c])
        out.append((c, np.inf if r2 >= 1 else 1 / (1 - r2)))
    return pd.DataFrame(out, columns=["feature", "VIF"]).sort_values("VIF", ascending=False)


# --------------------------------------------------------------------- main
df, clean_log = load_clean(ROOT / "diamonds.csv")
print("Cleaning:", clean_log)

# EDA plots
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].hist(df["price"], bins=60); ax[0].set(title="Price (right-skewed)", xlabel="USD")
ax[1].hist(np.log(df["price"]), bins=60, color="tab:green"); ax[1].set(title="log(Price) (near-symmetric)", xlabel="log USD")
ax[2].scatter(df["carat"], df["price"], s=2, alpha=0.2)
ax[2].set(title="Price vs Carat (curved, fanning out)", xlabel="carat", ylabel="price")
fig.tight_layout(); fig.savefig(RES / "01_eda.png"); plt.close(fig)

num = df.select_dtypes("number")
corr = num.corr()
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im); ax.set_title("Correlation matrix"); ax.grid(False)
fig.tight_layout(); fig.savefig(RES / "02_correlation.png"); plt.close(fig)

# ---------------------------------------------------------------- 2. split
y = df["price"]
X_all = encode(df, dims=True)
X_red = encode(df, dims=False)
idx_tr, idx_te = train_test_split(df.index, test_size=0.2, random_state=SEED)
y_tr, y_te = y[idx_tr], y[idx_te]
print(f"Train {len(idx_tr)} | Test {len(idx_te)}")

rows, coefs = [], {}

# ---------------------------------------------- 3a. simple regression
m1 = LinearRegression().fit(df.loc[idx_tr, ["carat"]], y_tr)
p1 = m1.predict(df.loc[idx_te, ["carat"]])
rows.append(("1. Simple: price ~ carat", metrics(y_te, p1)))

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df.loc[idx_te, "carat"], y_te, s=3, alpha=0.25, label="Test data")
xs = np.linspace(0, df["carat"].max(), 100)
ax.plot(xs, m1.predict(pd.DataFrame({"carat": xs})), "r", lw=2,
        label=f"price = {m1.intercept_:,.0f} + {m1.coef_[0]:,.0f} x carat")
ax.set(xlabel="carat", ylabel="price (USD)", title="Simple Linear Regression: Price vs Carat")
ax.legend(); fig.tight_layout(); fig.savefig(RES / "03_simple_regression_line.png"); plt.close(fig)

# ---------------------------------------------- 3b. multiple regression
m2 = LinearRegression().fit(X_all.loc[idx_tr], y_tr)
p2 = m2.predict(X_all.loc[idx_te])
rows.append(("2. Multiple: all features (incl. x, y, z)", metrics(y_te, p2)))
coefs["multiple_all"] = pd.Series(m2.coef_, X_all.columns)

# multicollinearity
vif_all = vif(X_all.loc[idx_tr])
vif_all.to_csv(RES / "vif_all_features.csv", index=False)
m3 = LinearRegression().fit(X_red.loc[idx_tr], y_tr)
p3 = m3.predict(X_red.loc[idx_te])
rows.append(("3. Multiple: dropped x, y, z (high VIF)", metrics(y_te, p3)))
vif_red = vif(X_red.loc[idx_tr])
vif_red.to_csv(RES / "vif_reduced_features.csv", index=False)

# ---------------------------------------------- 3c. log-log multiple regression
X_log = X_red.copy()
X_log["carat"] = np.log(X_log["carat"])
m4 = LinearRegression().fit(X_log.loc[idx_tr], np.log(y_tr))
log_pred_te = m4.predict(X_log.loc[idx_te])
resid_tr = np.log(y_tr) - m4.predict(X_log.loc[idx_tr])
smear = np.mean(np.exp(resid_tr))                     # Duan smearing correction
p4 = np.exp(log_pred_te) * smear
m4_metrics = metrics(y_te, p4)
m4_metrics["R2_log_space"] = r2_score(np.log(y_te), log_pred_te)
rows.append(("4. Log-log multiple: log(price) ~ log(carat) + cut, color, clarity, depth, table", m4_metrics))

# cross-validation on the final model
# shuffle=True is essential: the raw file is sorted, so unshuffled folds are not representative
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv = cross_val_score(LinearRegression(), X_log, np.log(y), cv=kf, scoring="r2")
cv_base = cross_val_score(LinearRegression(), X_red, y, cv=kf, scoring="r2")

# ------------------------------------------------- diagnostics (before vs after)
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
for r, (name, fit, res) in enumerate([
        ("Model 3 (price)", p3, y_te.values - p3),
        ("Model 4 (log price)", log_pred_te, np.log(y_te.values) - log_pred_te)]):
    ax[r, 0].scatter(fit, res, s=2, alpha=0.2); ax[r, 0].axhline(0, color="r")
    ax[r, 0].set(title=f"{name}: residuals vs fitted", xlabel="fitted", ylabel="residual")
    stats.probplot(res, dist="norm", plot=ax[r, 1]); ax[r, 1].set_title(f"{name}: Q-Q plot")
    ax[r, 2].hist(res, bins=60); ax[r, 2].set(title=f"{name}: residual distribution")
fig.tight_layout(); fig.savefig(RES / "04_assumption_diagnostics.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].scatter(y_te, p3, s=2, alpha=0.25); ax[0].plot([0, 19000], [0, 19000], "r--")
ax[0].set(title="Model 3: actual vs predicted", xlabel="actual", ylabel="predicted")
ax[1].scatter(y_te, p4, s=2, alpha=0.25); ax[1].plot([0, 19000], [0, 19000], "r--")
ax[1].set(title="Model 4 (log-log): actual vs predicted", xlabel="actual", ylabel="predicted")
fig.tight_layout(); fig.savefig(RES / "05_actual_vs_predicted.png"); plt.close(fig)

# log-log regression line (elasticity)
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(np.log(df["carat"]), np.log(df["price"]), s=2, alpha=0.2)
b = m4.coef_[list(X_log.columns).index("carat")]
xs = np.linspace(np.log(df["carat"]).min(), np.log(df["carat"]).max(), 100)
simple_log = LinearRegression().fit(np.log(df.loc[idx_tr, ["carat"]]), np.log(y_tr))
ax.plot(xs, simple_log.predict(pd.DataFrame({"carat": xs})), "r", lw=2,
        label=f"log(price) = {simple_log.intercept_:.2f} + {simple_log.coef_[0]:.2f} log(carat)")
ax.set(title="Log-log simple regression: straight line fits", xlabel="log(carat)", ylabel="log(price)")
ax.legend(); fig.tight_layout(); fig.savefig(RES / "06_loglog_regression_line.png"); plt.close(fig)

# ---------------------------------------------------- coefficient interpretation
ct = pd.DataFrame({"coef_log_model": pd.Series(m4.coef_, X_log.columns)})
ct["pct_price_effect"] = np.where(ct.index == "carat", np.nan, (np.exp(ct["coef_log_model"]) - 1) * 100)
ct = ct.reindex(ct["coef_log_model"].abs().sort_values(ascending=False).index)
ct.to_csv(RES / "coefficients_log_model.csv")

fig, ax = plt.subplots(figsize=(8, 7))
o = ct.drop("carat")["pct_price_effect"].sort_values()
ax.barh(o.index, o.values, color=["tab:red" if v < 0 else "tab:blue" for v in o.values])
ax.set(title="Effect on price vs baseline grade (%)\n(Fair cut, J color, I1 clarity; other features fixed)",
       xlabel="% change in price")
fig.tight_layout(); fig.savefig(RES / "07_coefficient_effects.png"); plt.close(fig)

# ------------------------------------------------------------- write results
res_df = pd.DataFrame([{"Model": n, **m} for n, m in rows])
res_df.to_csv(RES / "model_comparison.csv", index=False)
out = {"cleaning": clean_log, "split": {"train": len(idx_tr), "test": len(idx_te), "seed": SEED},
       "models": {n: m for n, m in rows},
       "simple_model": {"intercept": m1.intercept_, "coef_carat": m1.coef_[0]},
       "log_model_carat_elasticity": float(b),
       "cv_r2_model3_mean_std": [cv_base.mean(), cv_base.std()],
       "cv_r2_model4_log_space_mean_std": [cv.mean(), cv.std()]}
(RES / "metrics.json").write_text(json.dumps(out, indent=2, default=float))

pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
print("\n=== MODEL COMPARISON (test set, USD) ===")
print(res_df.to_string(index=False))
print("\nSimple:", f"price = {m1.intercept_:,.1f} + {m1.coef_[0]:,.1f} * carat")
print("\nVIF all features (top 8):\n", vif_all.head(8).to_string(index=False))
print("\nVIF reduced (top 5):\n", vif_red.head(5).to_string(index=False))
print("\nMultiple (all) coefs, x/y/z/carat:\n", coefs["multiple_all"][["carat", "x", "y", "z"]].round(1).to_string())
print("\nLog-model coefficients:\n", ct.round(4).to_string())
print(f"\n5-fold CV R2  model3: {cv_base.mean():.4f} +/- {cv_base.std():.4f}")
print(f"5-fold CV R2  model4 (log space): {cv.mean():.4f} +/- {cv.std():.4f}")
