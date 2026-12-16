import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# Step 2 of the M3GNet test. Best honest model so far: forest 300 trees / 1/3 features, safe zero t = 0.7 (0.267 eV).
# Add the pretrained M3GNet fingerprint (data/m3gnet.csv from embed_m3gnet.py) and compare:
#   1. best so far                      hand-made structure features
#   2. + M3GNet in the structure model  hand features + GNN fingerprint
#   3. GNN instead of hand features     Magpie + GNN fingerprint only (which describes structure better?)
#   4. GNN for every polymorph          structure model (with GNN) used for ALL polymorph materials, no gate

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
    return RandomForestRegressor(n_estimators=300, max_features=0.33, random_state=42, n_jobs=-1)


def clf_prob(X, is_metal, X_test):
    m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X, is_metal)
    return m.predict_proba(X_test)[:, list(m.classes_).index(True)]


full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
rows = []
for seed in [1, 2, 3]:
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    train, test = df.loc[train_idx], df.loc[test_idx]
    big = pd.concat([train[["formula", "band_gap"] + cols_A], extra], ignore_index=True)
    y_tr, y = train["band_gap"].values, test["band_gap"].values
    n_sib = test["formula"].map(train["formula"].value_counts()).fillna(0).values
    route = (test["formula"].map(train.groupby("formula")["band_gap"]
                                 .agg(lambda x: x.max() - x.min())).fillna(0) > 0.5).values
    hard = (test["formula"].map(full_range) > 1.0).values
    masks = {"all": np.ones(len(y), bool), "metals": y == 0, "non-metals": y > 0, "hard": hard,
             "hard, routed": hard & route, "hard, not routed": hard & ~route,
             "no sibling": n_sib == 0}

    pA = rf().fit(big[cols_A], big["band_gap"]).predict(test[cols_A])
    cA = clf_prob(big[cols_A], big["band_gap"] == 0, test[cols_A])
    variants = [("1 best so far", cols_D, route),
                ("2 + M3GNet", cols_D + m3g_cols, route),
                ("3 GNN instead of hand features", cols_A + m3g_cols, route),
                ("4 + M3GNet for every polymorph", cols_D + m3g_cols, np.ones(len(y), bool))]
    for name, cols, use_D in variants:
        pD = rf().fit(train[cols], y_tr).predict(test[cols])
        cD = clf_prob(train[cols], y_tr == 0, test[cols])
        p = np.where(np.where(use_D, cD, cA) >= 0.7, 0.0, np.where(use_D, pD, pA))
        e = np.abs(np.clip(p, 0, None) - y)
        r = {"seed": seed, "model": name}
        r.update({k: (e[m].mean() if m.any() else np.nan) for k, m in masks.items()})
        rows.append(r)
        print(f"Split {seed}: {name} done", flush=True)

res = pd.DataFrame(rows)
cols = ["all", "metals", "non-metals", "hard", "hard, routed", "hard, not routed", "no sibling"]
print("\nMAE in eV, mean over 3 splits:")
print(res.groupby("model", sort=False)[cols].mean().round(3).to_string())
print("\nSpread of 'all':", res.groupby("model", sort=False)["all"].std().round(3).to_dict())
