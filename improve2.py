import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty, IonProperty
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from physics import chemistry_features

# Follow up to improve.py: keep "more data", drop gradient boosting, and make the metal call stricter.
# Only call something a metal (predict exactly 0) when the classifier is at least t sure.
#   two stage:  sure metal -> 0, otherwise regressor trained on non-metals only
#   safe zero:  sure metal -> 0, otherwise the normal "more data" model (also knows small gaps)
# Same test materials as improve.py and final.py. Uses the cached data/formula_all.csv.

# 1. Formula features for ALL ~101k materials (cached after the first run, takes a few minutes once)
allm = pd.read_csv("data/polymorphs.csv")
if os.path.exists("data/formula_all.csv"):
    fx = pd.read_csv("data/formula_all.csv")
else:
    formulas = allm["formula"].unique().tolist()
    print(f"Featurizing {len(formulas)} formulas (one time only)...")
    fx = pd.DataFrame({"formula": formulas})
    comp = StrToComposition()
    comp.set_n_jobs(1)
    fx = comp.featurize_dataframe(fx, "formula", pbar=False)
    ep = ElementProperty.from_preset("magpie")
    ep.set_n_jobs(1)
    fx = ep.featurize_dataframe(fx, col_id="composition", ignore_errors=True, pbar=False)
    ip = IonProperty(fast=True)
    ip.set_n_jobs(1)
    fx = ip.featurize_dataframe(fx, col_id="composition", ignore_errors=True, pbar=False)
    fx["compound possible"] = fx["compound possible"].astype(float)
    print("Oxidation states for each formula...")
    chem = Parallel(n_jobs=-1, batch_size=100, verbose=1)(
        delayed(chemistry_features)(f) for f in formulas)
    fx = pd.concat([fx.drop(columns="composition"), pd.DataFrame(chem)], axis=1)
    fx.to_csv("data/formula_all.csv", index=False)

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

def rf():
    return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

def prob_metal(X_train, is_metal, X_test):
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X_train, is_metal)
    return clf.predict_proba(X_test)[:, list(clf.classes_).index(True)]

small = None
thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
rows = []

for seed in [1, 2, 3]:
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    train, test = df.loc[train_idx], df.loc[test_idx]
    big = pd.concat([train[["formula", "band_gap"] + cols_A], extra], ignore_index=True)
    y = test["band_gap"].values
    metal = y == 0
    small = (y > 0) & (y <= 1.0)
    full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
    hard = (test["formula"].map(full_range) > 1.0).values
    t_range = test["formula"].map(train.groupby("formula")["band_gap"]
                                  .agg(lambda x: x.max() - x.min())).fillna(0).values
    route = t_range > 0.5   # polymorphs known to differ -> structure model

    # "More data" model from improve.py (best so far, 0.274)
    pD = rf().fit(train[cols_D], train["band_gap"]).predict(test[cols_D])
    pA_big = rf().fit(big[cols_A], big["band_gap"]).predict(test[cols_A])
    p_more = np.where(route, pD, pA_big)

    # Metal classifier (gated the same way)
    p_metal = np.where(route,
                       prob_metal(train[cols_D], train["band_gap"] == 0, test[cols_D]),
                       prob_metal(big[cols_A], big["band_gap"] == 0, test[cols_A]))

    # Regressor trained on non-metals only (random forest only)
    nm_big, nm_tr = big[big["band_gap"] > 0], train[train["band_gap"] > 0]
    reg = np.where(route,
                   rf().fit(nm_tr[cols_D], nm_tr["band_gap"]).predict(test[cols_D]),
                   rf().fit(nm_big[cols_A], nm_big["band_gap"]).predict(test[cols_A]))

    def score(name, t, p):
        e = np.abs(np.clip(p, 0, None) - y)
        called_metal = p == 0
        rows.append({"seed": seed, "model": name, "t": t, "all": e.mean(), "metals": e[metal].mean(),
                     "non-metals": e[~metal].mean(), "0 to 1 eV": e[small].mean(), "hard": e[hard].mean(),
                     "small gaps called metal": (called_metal & small).sum() / small.sum()})

    score("more data", "", p_more)
    for t in thresholds:
        sure = p_metal >= t
        score("two stage", t, np.where(sure, 0.0, reg))
        score("safe zero", t, np.where(sure, 0.0, p_more))
    print(f"Split {seed} done", flush=True)

res = pd.DataFrame(rows)
cols = ["all", "metals", "non-metals", "0 to 1 eV", "hard", "small gaps called metal"]
table = res.groupby(["model", "t"], sort=False)[cols].mean()
print(f"\nMAE in eV, mean over 3 splits (about {int(small.sum())} test materials per split have 0 to 1 eV gaps):")
print("t = how sure the classifier must be before predicting exactly 0")
fmt = {c: "{:.3f}".format for c in cols}
fmt["small gaps called metal"] = "{:.1%}".format
print(table.to_string(formatters=fmt))
best = table["all"].idxmin()
print(f"\nBest overall: {best[0]} at t = {best[1]}: {table['all'].min():.3f} eV")
