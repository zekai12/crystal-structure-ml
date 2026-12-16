import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# Blend instead of a hard switch. Two models for every polymorph material:
#   formula model   (Magpie + chemistry, trained on ~93k materials)
#   structure model (hand structure features + M3GNet fingerprint, trained on the ~30k training polymorphs)
# Prediction = w * structure + (1 - w) * formula, with ONE weight w per group:
#   routed (siblings differ > 0.5 eV) / siblings agree / no sibling in training.
# Each w is tuned on TRAINING data with out-of-bag predictions. Metal call (safe zero, t = 0.7) as before.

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
m3g = pd.read_csv("data/m3gnet.csv")
m3g_cols = [c for c in m3g.columns if c != "material_id"]
df = df.merge(m3g, on="material_id").reset_index(drop=True)
print(f"M3GNet fingerprints for {len(df)} polymorph materials")

# 3. Extra materials: everything NOT in the polymorph set (formula features only)
extra = allm[~allm["material_id"].isin(df["material_id"])].merge(fx, on="formula")
extra = extra[["formula", "band_gap"] + cols_A]
print(f"Polymorph set: {len(df)} materials, extra materials for the formula model: {len(extra)}")

def rf():
    return RandomForestRegressor(n_estimators=300, max_features=0.33, random_state=42, n_jobs=-1, oob_score=True)


def clf_prob(X, is_metal, X_test):
    m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X, is_metal)
    return m.predict_proba(X_test)[:, list(m.classes_).index(True)]


def groups_of(target, ref, leave_self_out):
    """0 = no sibling, 1 = siblings agree, 2 = routed (siblings differ > 0.5 eV)."""
    gaps = {f: g["band_gap"].values for f, g in ref.groupby("formula")}
    out = np.zeros(len(target), dtype=int)
    for i, (f, gap) in enumerate(zip(target["formula"].values, target["band_gap"].values)):
        g = gaps.get(f, np.array([]))
        if leave_self_out and len(g):
            g = np.delete(g, np.where(g == gap)[0][:1])
        if len(g):
            out[i] = 2 if g.max() - g.min() > 0.5 else 1
    return out


names = {0: "no sibling", 1: "siblings agree", 2: "routed"}
cols_S = cols_D + m3g_cols
full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
rows = []
for seed in [1, 2, 3]:
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    train, test = df.loc[train_idx], df.loc[test_idx]
    big = pd.concat([train[["formula", "band_gap"] + cols_A], extra], ignore_index=True)
    n_tr = len(train)
    y_tr, y = train["band_gap"].values, test["band_gap"].values
    g_tr = groups_of(train, train, leave_self_out=True)
    g_te = groups_of(test, train, leave_self_out=False)
    route = g_te == 2

    mA = rf().fit(big[cols_A], big["band_gap"])
    mS = rf().fit(train[cols_S], y_tr)
    pA, pS = mA.predict(test[cols_A]), mS.predict(test[cols_S])
    oA, oS = mA.oob_prediction_[:n_tr], mS.oob_prediction_
    p_metal = np.where(route, clf_prob(train[cols_S], y_tr == 0, test[cols_S]),
                       clf_prob(big[cols_A], big["band_gap"] == 0, test[cols_A]))

    # Tune one weight per group on training rows (out-of-bag predictions, never the test set)
    w = {}
    for k in names:
        m = g_tr == k
        if not m.any():
            w[k] = 1.0 if k == 2 else 0.0
            continue
        w[k] = min(np.arange(0, 1.01, 0.1), key=lambda x: np.abs(x * oS[m] + (1 - x) * oA[m] - y_tr[m]).mean())
    print(f"Split {seed}: weight on structure model -> " + ", ".join(f"{names[k]} {w[k]:.1f}" for k in names), flush=True)

    hard = (test["formula"].map(full_range) > 1.0).values
    masks = {"all": np.ones(len(y), bool), "metals": y == 0, "non-metals": y > 0, "hard": hard,
             "hard, routed": hard & route, "hard, not routed": hard & ~route,
             "siblings agree": g_te == 1, "no sibling": g_te == 0}
    w_old = {0: 0.0, 1: 0.0, 2: 1.0}            # the hard switch we used so far
    for name, ww in [("switch (best so far)", w_old), ("blend (tuned weights)", w)]:
        wt = np.vectorize(ww.get)(g_te)
        p = np.where(p_metal >= 0.7, 0.0, wt * pS + (1 - wt) * pA)
        e = np.abs(np.clip(p, 0, None) - y)
        r = {"seed": seed, "model": name}
        r.update({k: (e[m].mean() if m.any() else np.nan) for k, m in masks.items()})
        rows.append(r)

res = pd.DataFrame(rows)
cols = ["all", "metals", "non-metals", "hard", "hard, routed", "hard, not routed", "siblings agree", "no sibling"]
print("\nMAE in eV, mean over 3 splits:")
print(res.groupby("model", sort=False)[cols].mean().round(3).to_string())
print("\nSpread of 'all':", res.groupby("model", sort=False)["all"].std().round(3).to_dict())
