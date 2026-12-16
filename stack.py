import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor

# Stacking: a learned gate PER MATERIAL instead of one weight per group (blend.py, 0.265 eV).
# Level 1: formula model and structure model (hand features + M3GNet), as in blend.py.
# Level 2: a gradient boosting model that sees both predictions, how much they disagree, the sibling
#          clues (count, min/mean/max gap, spread, metal fraction) and the metal probabilities,
#          and outputs the final gap. It learns ONLY from out-of-bag predictions on training rows.
# Variant B also gives level 2 the M3GNet fingerprint, so it can try to recognise hidden-hard materials.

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


def clf(X, is_metal, X_test):
    """Metal classifier: out-of-bag probability for training rows, probability for test rows."""
    m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, oob_score=True).fit(X, is_metal)
    k = list(m.classes_).index(True)
    return np.nan_to_num(m.oob_decision_function_[:, k], nan=0.5), m.predict_proba(X_test)[:, k]


def sibling_clues(target, ref, leave_self_out):
    gaps = {f: g["band_gap"].values for f, g in ref.groupby("formula")}
    out = np.full((len(target), 6), -1.0)
    for i, (f, gap) in enumerate(zip(target["formula"].values, target["band_gap"].values)):
        g = gaps.get(f, np.array([]))
        if leave_self_out and len(g):
            g = np.delete(g, np.where(g == gap)[0][:1])
        out[i, 0] = len(g)
        if len(g):
            out[i, 1:] = [g.min(), g.mean(), g.max(), g.max() - g.min(), (g == 0).mean()]
    return out


cols_S = cols_D + m3g_cols
full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
rows = []
for seed in [1, 2, 3]:
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    train, test = df.loc[train_idx], df.loc[test_idx]
    big = pd.concat([train[["formula", "band_gap"] + cols_A], extra], ignore_index=True)
    n_tr = len(train)
    y_tr, y = train["band_gap"].values, test["band_gap"].values

    # Level 1 (out-of-bag on training rows, normal predictions on test rows)
    mA = rf().fit(big[cols_A], big["band_gap"])
    mS = rf().fit(train[cols_S], y_tr)
    oA, pA = mA.oob_prediction_[:n_tr], mA.predict(test[cols_A])
    oS, pS = mS.oob_prediction_, mS.predict(test[cols_S])
    ocA, cA = clf(big[cols_A], big["band_gap"] == 0, test[cols_A])
    ocS, cS = clf(train[cols_S], y_tr == 0, test[cols_S])
    ocA = ocA[:n_tr]
    sib_tr = sibling_clues(train, train, leave_self_out=True)
    sib_te = sibling_clues(test, train, leave_self_out=False)

    def level2_inputs(a, s, ca, cs, sib):
        return np.column_stack([a, s, s - a, np.abs(s - a), ca, cs, sib])

    X2_tr = level2_inputs(oA, oS, ocA, ocS, sib_tr)
    X2_te = level2_inputs(pA, pS, cA, cS, sib_te)

    # Old best for reference: blend.py rule (structure weight 1.0 routed, 0.1 siblings agree, 0 no sibling)
    route = sib_te[:, 4] > 0.5
    wt = np.where(route, 1.0, np.where(sib_te[:, 0] > 0, 0.1, 0.0))
    p_metal = np.where(route, cS, cA)
    p_blend = np.where(p_metal >= 0.7, 0.0, wt * pS + (1 - wt) * pA)

    variants = {"blend (best so far)": p_blend}
    for name, Xtr, Xte in [("A stacking", X2_tr, X2_te),
                           ("B stacking + M3GNet", np.hstack([X2_tr, train[m3g_cols].values]),
                            np.hstack([X2_te, test[m3g_cols].values]))]:
        meta = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=42).fit(Xtr, y_tr)
        p = meta.predict(Xte)
        variants[name] = p
        variants[name + " + safe zero"] = np.where(p_metal >= 0.7, 0.0, p)

    hard = (test["formula"].map(full_range) > 1.0).values
    masks = {"all": np.ones(len(y), bool), "metals": y == 0, "non-metals": y > 0, "hard": hard,
             "hard, routed": hard & route, "hard, not routed": hard & ~route,
             "siblings agree": (sib_te[:, 0] > 0) & ~route, "no sibling": sib_te[:, 0] == 0}
    for name, p in variants.items():
        e = np.abs(np.clip(p, 0, None) - y)
        r = {"seed": seed, "model": name}
        r.update({k: (e[m].mean() if m.any() else np.nan) for k, m in masks.items()})
        rows.append(r)
    print(f"Split {seed} done", flush=True)

res = pd.DataFrame(rows)
cols = ["all", "metals", "non-metals", "hard", "hard, routed", "hard, not routed", "siblings agree", "no sibling"]
print("\nMAE in eV, mean over 3 splits:")
print(res.groupby("model", sort=False)[cols].mean().round(3).to_string())
print("\nSpread of 'all':", res.groupby("model", sort=False)["all"].std().round(3).to_dict())
