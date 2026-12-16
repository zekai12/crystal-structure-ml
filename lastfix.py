import os
from dotenv import load_dotenv
from mp_api.client import MPRester
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# Two last tests on top of the best model (safe zero, t = 0.7, 0.270 eV):
#   B. tune the random forest (more trees, fewer features per split). Config chosen by out-of-bag
#      error on TRAINING data; test numbers shown for all configs so nothing is hidden.
#   A. WHAT-IF: add magnetism (ordering FM/AFM/..., moment per atom) from Materials Project.
#      These come from the same DFT run as the gap, so this is NOT a fair predictor. It measures
#      how much of the remaining error is magnetism.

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

# Magnetism for all ~101k materials (downloaded once)
if not os.path.exists("data/magnetic.csv"):
    load_dotenv()
    ids = allm["material_id"].tolist()
    recs = []
    with MPRester(os.getenv("MP_API_KEY")) as mpr:
        for i in range(0, len(ids), 1000):
            docs = mpr.materials.summary.search(
                material_ids=ids[i:i + 1000],
                fields=["material_id", "ordering", "total_magnetization", "num_magnetic_sites", "nsites"])
            for d in docs:
                n = d.nsites or 1
                recs.append({"material_id": str(d.material_id), "ordering": str(d.ordering),
                             "mag_per_atom": (d.total_magnetization or 0) / n,
                             "frac_magnetic_sites": (d.num_magnetic_sites or 0) / n})
            print(f"Downloaded magnetism {len(recs)} / {len(ids)}", flush=True)
    pd.DataFrame(recs).to_csv("data/magnetic.csv", index=False)
mag = pd.read_csv("data/magnetic.csv")
print("Magnetic ordering counts:", mag["ordering"].value_counts().to_dict())
mag = pd.get_dummies(mag, columns=["ordering"], prefix="ord", dtype=int)
mag_cols = [c for c in mag.columns if c != "material_id"]
allm = allm.merge(mag, on="material_id", how="left")
allm[mag_cols] = allm[mag_cols].fillna(0)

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
extra = extra[["formula", "band_gap"] + cols_A + mag_cols]
print(f"Polymorph set: {len(df)} materials, extra materials for the formula model: {len(extra)}")

def safe_zero(p_A, p_D, c_A, c_D, route, t=0.7):
    return np.clip(np.where(np.where(route, c_D, c_A) >= t, 0.0, np.where(route, p_D, p_A)), 0, None)


def clf_prob(X, is_metal, X_test):
    m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X, is_metal)
    return m.predict_proba(X_test)[:, list(m.classes_).index(True)]


configs = {"default (100 trees, all features)": dict(n_estimators=100),
           "300 trees, 1/3 of features": dict(n_estimators=300, max_features=0.33),
           "300 trees, sqrt of features": dict(n_estimators=300, max_features="sqrt")}
full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
rows = []

for seed in [1, 2, 3]:
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    train, test = df.loc[train_idx], df.loc[test_idx]
    big = pd.concat([train[["formula", "band_gap"] + cols_A + mag_cols], extra], ignore_index=True)
    n_tr = len(train)
    y_tr, y = train["band_gap"].values, test["band_gap"].values
    route = (test["formula"].map(train.groupby("formula")["band_gap"]
                                 .agg(lambda x: x.max() - x.min())).fillna(0) > 0.5).values
    masks = {"all": np.ones(len(y), bool), "metals": y == 0, "non-metals": y > 0,
             "hard": (test["formula"].map(full_range) > 1.0).values,
             "open d (magnetic)": (test["frac_open_d"] > 0).values,
             "oxides": test["formula"].str.contains(r"O(?![a-z])", regex=True).values}

    def report(name, p, oob=np.nan):
        e = np.abs(p - y)
        r = {"seed": seed, "model": name, "train OOB": oob}
        r.update({k: e[m].mean() for k, m in masks.items()})
        rows.append(r)

    cA = clf_prob(big[cols_A], big["band_gap"] == 0, test[cols_A])
    cD = clf_prob(train[cols_D], y_tr == 0, test[cols_D])

    # B. Forest settings
    for name, kw in configs.items():
        mA = RandomForestRegressor(random_state=42, n_jobs=-1, oob_score=True, **kw).fit(big[cols_A], big["band_gap"])
        mD = RandomForestRegressor(random_state=42, n_jobs=-1, oob_score=True, **kw).fit(train[cols_D], y_tr)
        oob = (np.abs(mA.oob_prediction_[:n_tr] - y_tr).mean() + np.abs(mD.oob_prediction_ - y_tr).mean()) / 2
        report("B " + name, safe_zero(mA.predict(test[cols_A]), mD.predict(test[cols_D]), cA, cD, route), oob)
        print(f"Split {seed}: {name} done", flush=True)

    # A. What-if magnetism (default forest, magnetism added to every model and both classifiers)
    cols_Am, cols_Dm = cols_A + mag_cols, cols_D + mag_cols
    pA = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(big[cols_Am], big["band_gap"]).predict(test[cols_Am])
    pD = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(train[cols_Dm], y_tr).predict(test[cols_Dm])
    cAm = clf_prob(big[cols_Am], big["band_gap"] == 0, test[cols_Am])
    cDm = clf_prob(train[cols_Dm], y_tr == 0, test[cols_Dm])
    report("A WHAT-IF + magnetism", safe_zero(pA, pD, cAm, cDm, route))
    print(f"Split {seed}: magnetism what-if done", flush=True)

res = pd.DataFrame(rows)
cols = ["train OOB", "all", "metals", "non-metals", "hard", "open d (magnetic)", "oxides"]
print("\nMAE in eV, mean over 3 splits. 'train OOB' = error on training data used to PICK the forest setting.")
print(res.groupby("model", sort=False)[cols].mean().round(3).to_string())
print("\nSpread of 'all':", res.groupby("model", sort=False)["all"].std().round(3).to_dict())
b = res[res["model"].str.startswith("B")].groupby("model")["train OOB"].mean().idxmin()
print(f"Forest setting chosen by training data (lowest train OOB): {b}")
