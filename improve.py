import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty, IonProperty
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              HistGradientBoostingRegressor)
from physics import chemistry_features

# Three ideas to push the 0.289 eV final model further, added one at a time:
#   step 2: more data   -> formula model also learns from the ~63k materials outside the polymorph set
#   step 3: ensemble    -> average random forest and gradient boosting
#   step 4: two stage   -> classifier decides metal (gap = 0) first, regressor only for non-metals
# Same test materials as final.py, so numbers are directly comparable.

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

def gb():
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1, random_state=42)

def prob_metal(X_train, is_metal, X_test):
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X_train, is_metal)
    return clf.predict_proba(X_test)[:, list(clf.classes_).index(True)]

full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
bins = [-0.001, 0.0, 1.0, 3.0, 5.0, 100]
bin_names = ["metal (0)", "0 to 1", "1 to 3", "3 to 5", "above 5"]
rows, range_rows, clf_acc = [], [], []

for seed in [1, 2, 3]:
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    train, test = df.loc[train_idx], df.loc[test_idx]
    big = pd.concat([train[["formula", "band_gap"] + cols_A], extra], ignore_index=True)
    y = test["band_gap"].values
    metal = y == 0
    hard = (test["formula"].map(full_range) > 1.0).values
    t_range = test["formula"].map(train.groupby("formula")["band_gap"]
                                  .agg(lambda x: x.max() - x.min())).fillna(0).values
    route = t_range > 0.5   # same gate as before: polymorphs known to differ -> structure model

    # Step 1: final model from final.py (gated random forests)
    pA = rf().fit(train[cols_A], train["band_gap"]).predict(test[cols_A])
    pD = rf().fit(train[cols_D], train["band_gap"]).predict(test[cols_D])
    p1 = np.where(route, pD, pA)

    # Step 2: formula model trained on ~3x more materials
    pA_big = rf().fit(big[cols_A], big["band_gap"]).predict(test[cols_A])
    p2 = np.where(route, pD, pA_big)

    # Step 3: average random forest and gradient boosting
    gA_big = gb().fit(big[cols_A], big["band_gap"]).predict(test[cols_A])
    gD = gb().fit(train[cols_D], train["band_gap"]).predict(test[cols_D])
    p3 = np.where(route, (pD + gD) / 2, (pA_big + gA_big) / 2)

    # Step 4: two stage. Stage 1 classifier: metal or not. Stage 2 regressor trained on non-metals only.
    cA = prob_metal(big[cols_A], big["band_gap"] == 0, test[cols_A])
    cD = prob_metal(train[cols_D], train["band_gap"] == 0, test[cols_D])
    p_metal = np.where(route, cD, cA)
    nm_big, nm_tr = big[big["band_gap"] > 0], train[train["band_gap"] > 0]
    rA = (rf().fit(nm_big[cols_A], nm_big["band_gap"]).predict(test[cols_A])
          + gb().fit(nm_big[cols_A], nm_big["band_gap"]).predict(test[cols_A])) / 2
    rD = (rf().fit(nm_tr[cols_D], nm_tr["band_gap"]).predict(test[cols_D])
          + gb().fit(nm_tr[cols_D], nm_tr["band_gap"]).predict(test[cols_D])) / 2
    reg = np.where(route, rD, rA)
    p4 = np.where(p_metal > 0.5, 0.0, reg)                 # hard decision
    p4s = (1 - p_metal) * reg                              # soft: weight by probability of a gap
    clf_acc.append(((p_metal > 0.5) == metal).mean())

    models = [("1 final (from final.py)", p1), ("2 + more data", p2), ("3 + RF/GB ensemble", p3),
              ("4 + two stage (hard)", p4), ("4b + two stage (soft)", p4s)]
    gap_bin = pd.cut(y, bins=bins, labels=bin_names)
    for name, p in models:
        e = np.abs(np.clip(p, 0, None) - y)
        rows.append({"seed": seed, "model": name, "all": e.mean(), "metals": e[metal].mean(),
                     "non-metals": e[~metal].mean(), "hard": e[hard].mean()})
        for b in bin_names:
            m = np.asarray(gap_bin == b)
            range_rows.append({"seed": seed, "model": name, "range": b, "mae": e[m].mean(), "n": m.sum()})
    print(f"Split {seed} done", flush=True)

res = pd.DataFrame(rows)
print(f"\nMetal classifier accuracy: {np.mean(clf_acc):.1%}")
print("\nMAE in eV, mean over 3 splits (spread in brackets):")
summary = res.groupby("model")[["all", "metals", "non-metals", "hard"]].agg(["mean", "std"])
for model, r in summary.iterrows():
    print(f"  {model:26s}" + "".join(f"  {c}: {r[(c, 'mean')]:.3f} ({r[(c, 'std')]:.3f})"
                                     for c in ["all", "metals", "non-metals", "hard"]))

rr = pd.DataFrame(range_rows)
table = rr.groupby(["model", "range"], observed=True)["mae"].mean().unstack("range")[bin_names]
n = rr[rr["model"] == models[0][0]].groupby("range", observed=True)["n"].mean()[bin_names]
print("\nMAE (eV) by true gap range (eV):")
print("  test materials per range: " + ", ".join(f"{b}: {int(round(n[b]))}" for b in bin_names))
print(table.round(3).to_string())
