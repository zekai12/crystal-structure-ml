import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression

# Targeted fixes from diagnose.py, added one at a time. EVERY choice (weights, threshold) is tuned on
# training data only, using "out-of-bag" predictions (each tree is tested on the rows it never saw).
#   1. de-bias:   model squeezes gaps toward the middle (low too high, high too low) -> isotonic correction
#   2. relatives: when the training siblings AGREE, blend the prediction with their mean gap
#   3. metal call: combine the classifier with "what fraction of the siblings are metals"

# 1. Cached features (made by improve.py, advanced.py, coordination.py, physics.py)
allm = pd.read_csv("data/polymorphs.csv")
fx = pd.read_csv("data/formula_all.csv")
magpie_cols = [c for c in fx.columns if c.startswith("MagpieData")]
comp_extra = ["compound possible", "max ionic char", "avg ionic char", "oxi_found",
              "cation_oxi_max", "cation_oxi_mean", "anion_oxi_min", "d_mean", "d_max",
              "frac_d0", "frac_d10", "hubbard_u", "frac_open_d", "has_4f"]
cols_A = magpie_cols + comp_extra
fx = fx.dropna(subset=magpie_cols)
fx[comp_extra] = fx[comp_extra].fillna(-1)

# 2. Polymorph set with structure features (same as final.py)
df = allm.copy()
counts = df["formula"].value_counts()
df = df[df["formula"].isin(counts[counts >= 2].index)].reset_index(drop=True)
df = df.merge(pd.read_csv("data/local.csv"), on="material_id")
adv = pd.read_csv("data/advanced.csv")
df = df.merge(adv, on="material_id")
df = pd.get_dummies(df, columns=["crystal_system"], prefix="cs", dtype=int)
df = df.merge(pd.read_csv("data/physics.csv")[["material_id", "dimensionality"]], on="material_id")
df = df.merge(fx, on="formula")
struct_cols = ["density", "volume_per_atom", "nsites", "cn_mean", "cn_std", "cn_min",
               "cn_max", "bond_mean", "bond_std", "bond_min", "dimensionality"]
struct_cols += [c for c in adv.columns if c != "material_id"]
struct_cols += [c for c in df.columns if c.startswith("cs_")]
df = df.dropna(subset=struct_cols).reset_index(drop=True)
cols_D = cols_A + struct_cols

# 3. Extra materials: everything NOT in the polymorph set (formula features only)
extra = allm[~allm["material_id"].isin(df["material_id"])].merge(fx, on="formula")
extra = extra[["formula", "band_gap"] + cols_A]
print(f"Polymorph set: {len(df)} materials, extra materials for the formula model: {len(extra)}")

def fit_reg(X, y, X_test):
    """Random forest: returns (out-of-bag predictions for the training rows, test predictions)."""
    m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, oob_score=True).fit(X, y)
    return m.oob_prediction_, m.predict(X_test)


def fit_clf(X, is_metal, X_test):
    """Metal classifier: returns (out-of-bag probability for training rows, test probability)."""
    m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, oob_score=True).fit(X, is_metal)
    k = list(m.classes_).index(True)
    return np.nan_to_num(m.oob_decision_function_[:, k], nan=0.5), m.predict_proba(X_test)[:, k]


def sibling_stats(target, ref, leave_self_out):
    """Same-formula siblings in ref: count, mean gap, fraction metal, gap range."""
    groups = {f: g["band_gap"].values for f, g in ref.groupby("formula")}
    out = np.zeros((len(target), 4))
    for row, (f, gap) in enumerate(zip(target["formula"].values, target["band_gap"].values)):
        g = groups.get(f, np.array([]))
        if leave_self_out and len(g):
            g = np.delete(g, np.where(g == gap)[0][:1])   # drop this material itself
        out[row] = [len(g), g.mean(), (g == 0).mean(), g.max() - g.min()] if len(g) else [0, 0, 0, 0]
    return pd.DataFrame(out, columns=["n", "mean", "metal_frac", "range"], index=target.index)


def final_pred(reg_A, reg_D, clf_A, clf_D, sib, cal_A, cal_D, w_sib, w_metal, t, steps):
    """Combine everything. steps = which fixes are switched on."""
    route = (sib["range"] > 0.5).values
    pA = cal_A.predict(reg_A) if 1 in steps else reg_A
    pD = cal_D.predict(reg_D) if 1 in steps else reg_D
    p = np.where(route, pD, pA)
    agree = (sib["n"].values > 0) & ~route
    if 2 in steps:
        p = np.where(agree, w_sib * sib["mean"].values + (1 - w_sib) * p, p)
    pm = np.where(route, clf_D, clf_A)
    if 3 in steps:
        has = sib["n"].values > 0
        pm = np.where(has, w_metal * sib["metal_frac"].values + (1 - w_metal) * pm, pm)
    return np.clip(np.where(pm >= t, 0.0, p), 0, None), route, agree

gap_bins = [-0.001, 0, 0.5, 1, 3, 5, 100]
gap_names = ["metal", "0-0.5", "0.5-1", "1-3", "3-5", ">5"]
full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
steps_list = [("0 best so far", set()), ("1 + de-bias", {1}), ("2 + relatives", {1, 2}),
              ("3 + metal call", {1, 2, 3})]
rows = []

for seed in [1, 2, 3]:
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    train, test = df.loc[train_idx], df.loc[test_idx]
    big = pd.concat([train[["formula", "band_gap"] + cols_A], extra], ignore_index=True)
    n_tr = len(train)
    y_tr, y = train["band_gap"].values, test["band_gap"].values

    oobA, regA = fit_reg(big[cols_A], big["band_gap"], test[cols_A])
    oobD, regD = fit_reg(train[cols_D], y_tr, test[cols_D])
    oobcA, clfA = fit_clf(big[cols_A], big["band_gap"] == 0, test[cols_A])
    oobcD, clfD = fit_clf(train[cols_D], y_tr == 0, test[cols_D])
    oobA, oobcA = oobA[:n_tr], oobcA[:n_tr]          # training polymorph rows come first in big
    sib_tr = sibling_stats(train, train, leave_self_out=True)
    sib_te = sibling_stats(test, train, leave_self_out=False)

    # Fix 1: isotonic de-bias, learned from out-of-bag predictions vs truth
    cal_A = IsotonicRegression(out_of_bounds="clip").fit(oobA, y_tr)
    cal_D = IsotonicRegression(out_of_bounds="clip").fit(oobD, y_tr)

    # Tune w_sib, w_metal and t on the TRAINING rows (out-of-bag), never on test
    def train_mae(w_sib, w_metal, t, steps):
        p, _, _ = final_pred(oobA, oobD, oobcA, oobcD, sib_tr, cal_A, cal_D, w_sib, w_metal, t, steps)
        return np.abs(p - y_tr).mean()
    w_sib = min(np.arange(0, 1.01, 0.1), key=lambda w: train_mae(w, 0, 0.7, {1, 2}))
    w_metal, t = min([(wm, tt) for wm in np.arange(0, 1.01, 0.1) for tt in [0.5, 0.6, 0.7, 0.8]],
                     key=lambda c: train_mae(w_sib, c[0], c[1], {1, 2, 3}))
    print(f"Split {seed}: tuned on training data -> w_sib {w_sib:.1f}, w_metal {w_metal:.1f}, t {t}", flush=True)

    hard = (test["formula"].map(full_range) > 1.0).values
    gap_bin = pd.cut(y, gap_bins, labels=gap_names)
    for name, steps in steps_list:
        p, route, agree = final_pred(regA, regD, clfA, clfD, sib_te, cal_A, cal_D, w_sib, w_metal, t, steps)
        e = np.abs(p - y)
        mae = lambda mask: e[mask].mean() if mask.any() else np.nan
        r = {"seed": seed, "model": name, "all": e.mean(), "hard": mae(hard),
             "siblings agree": mae(agree), "routed": mae(route),
             "no sibling": mae(sib_te["n"].values == 0)}
        for b in gap_names:
            r[b] = mae(np.asarray(gap_bin == b))
        rows.append(r)

res = pd.DataFrame(rows)
print("\nMAE in eV, mean over 3 splits")
groups = ["all", "hard", "siblings agree", "routed", "no sibling"]
print("\nBy polymorph situation:")
print(res.groupby("model", sort=False)[groups].mean().round(3).to_string())
print("\nBy true gap (eV):")
print(res.groupby("model", sort=False)[gap_names].mean().round(3).to_string())
print("\nSpread of 'all' over splits:", res.groupby("model", sort=False)["all"].std().round(3).to_dict())
