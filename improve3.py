import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty, IonProperty
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from monty.serialization import loadfn
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from matminer.featurizers.site import CrystalNNFingerprint
from sklearn.preprocessing import StandardScaler
from physics import chemistry_features

CNN = CrystalNNFingerprint.from_preset("ops")


def crystalnn_features(s):
    """Average and spread of the CrystalNN fingerprint over symmetry-distinct sites (weighted by multiplicity)."""
    try:
        try:
            groups = SpacegroupAnalyzer(s, symprec=0.1).get_symmetrized_structure().equivalent_indices
        except Exception:
            groups = [[i] for i in range(len(s))]
        fps, w = [], []
        for g in groups[:40]:
            fps.append(CNN.featurize(s, g[0]))
            w.append(len(g))
        fps, w = np.array(fps), np.array(w, dtype=float)
        mean = np.average(fps, axis=0, weights=w)
        std = np.sqrt(np.average((fps - mean) ** 2, axis=0, weights=w))
        return np.concatenate([mean, std])
    except Exception:
        return np.full(2 * len(CNN.feature_labels()), np.nan)

# Attack the hard polymorphs. Starting point: best model from improve2.py (safe zero, t = 0.7, 0.270 eV).
# Two new ideas for the structure model, added one at a time:
#   A. siblings:  gaps of the OTHER polymorphs of the same formula in the training set,
#                 including the gap of the sibling whose structure is most similar
#   B. CrystalNN: fingerprint of every atom's local shape (tetrahedral, octahedral, planar...)
# Same test materials as before. Uses cached data; the fingerprint is computed once.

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

# 3. CrystalNN fingerprint for every polymorph structure (cached after the first run)
cnn_cols = [f"cnn_mean {l}" for l in CNN.feature_labels()] + [f"cnn_std {l}" for l in CNN.feature_labels()]
if os.path.exists("data/crystalnn.csv"):
    cnn = pd.read_csv("data/crystalnn.csv")
else:
    print("Computing CrystalNN fingerprints (one time only)...")
    structures = loadfn("data/poly_structures.json.gz")
    ids = df["material_id"].tolist()
    fp = Parallel(n_jobs=-1, batch_size=20, verbose=5)(delayed(crystalnn_features)(structures[m]) for m in ids)
    cnn = pd.DataFrame(np.array(fp), columns=cnn_cols)
    cnn.insert(0, "material_id", ids)
    cnn.to_csv("data/crystalnn.csv", index=False)
df = df.merge(cnn, on="material_id", how="left")
df[cnn_cols] = df[cnn_cols].fillna(-1)
print(f"CrystalNN failed for {(df[cnn_cols[0]] == -1).sum()} structures (set to -1)")

# 4. Extra materials: everything NOT in the polymorph set (formula features only)
extra = allm[~allm["material_id"].isin(df["material_id"])].merge(fx, on="formula")
extra = extra[["formula", "band_gap"] + cols_A]
print(f"Polymorph set: {len(df)} materials, extra materials for the formula model: {len(extra)}")

def rf():
    return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

def prob_metal(X_train, is_metal, X_test):
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X_train, is_metal)
    return clf.predict_proba(X_test)[:, list(clf.classes_).index(True)]


# Structural similarity space used to find the "most similar sibling"
sim_cols = [c for c in struct_cols if not c.startswith("cs_")]
Z_all = StandardScaler().fit_transform(df[sim_cols + cnn_cols].values)
sib_cols = ["sib_n", "sib_min", "sib_max", "sib_mean", "sib_nearest_gap", "sib_nearest_dist"]


def sibling_features(target_idx, ref_idx):
    """For each target material: gaps of its same-formula siblings in ref (never itself)."""
    ref = df.loc[ref_idx]
    by_formula = ref.groupby("formula").indices
    ref_pos = np.asarray(ref_idx)
    out = np.full((len(target_idx), len(sib_cols)), np.nan)
    for row, i in enumerate(target_idx):
        sibs = by_formula.get(df.at[i, "formula"])
        if sibs is None:
            continue
        sibs = ref_pos[sibs]
        sibs = sibs[sibs != i]                      # leave the material itself out
        if len(sibs) == 0:
            continue
        g = df.loc[sibs, "band_gap"].values
        d = np.linalg.norm(Z_all[sibs] - Z_all[i], axis=1)
        out[row] = [len(sibs), g.min(), g.max(), g.mean(), g[d.argmin()], d.min()]
    return pd.DataFrame(out, columns=sib_cols, index=target_idx).fillna(-1)


rows = []
for seed in [1, 2, 3]:
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    train, test = df.loc[train_idx].copy(), df.loc[test_idx].copy()
    train[sib_cols] = sibling_features(train_idx, train_idx)
    test[sib_cols] = sibling_features(test_idx, train_idx)
    big = pd.concat([train[["formula", "band_gap"] + cols_A], extra], ignore_index=True)
    y = test["band_gap"].values
    metal = y == 0
    small = (y > 0) & (y <= 1.0)
    full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
    hard = (test["formula"].map(full_range) > 1.0).values
    t_range = test["formula"].map(train.groupby("formula")["band_gap"]
                                  .agg(lambda x: x.max() - x.min())).fillna(0).values
    route = t_range > 0.5   # polymorphs known to differ -> structure model

    # Formula model on all data (same for every variant)
    pA_big = rf().fit(big[cols_A], big["band_gap"]).predict(test[cols_A])
    cA = prob_metal(big[cols_A], big["band_gap"] == 0, test[cols_A])

    variants = [("0 best so far (improve2)", cols_D),
                ("A + siblings", cols_D + sib_cols),
                ("B + CrystalNN", cols_D + cnn_cols),
                ("A + B together", cols_D + sib_cols + cnn_cols)]
    for name, cols in variants:
        pD = rf().fit(train[cols], train["band_gap"]).predict(test[cols])
        cD = prob_metal(train[cols], train["band_gap"] == 0, test[cols])
        p_more = np.where(route, pD, pA_big)
        p_metal = np.where(route, cD, cA)
        p = np.where(p_metal >= 0.7, 0.0, p_more)      # safe zero, t = 0.7
        e = np.abs(np.clip(p, 0, None) - y)
        rows.append({"seed": seed, "model": name, "all": e.mean(), "metals": e[metal].mean(),
                     "non-metals": e[~metal].mean(), "0 to 1 eV": e[small].mean(),
                     "hard": e[hard].mean(), "hard, routed": e[hard & route].mean()})
        print(f"Split {seed}: {name} done", flush=True)

res = pd.DataFrame(rows)
cols = ["all", "metals", "non-metals", "0 to 1 eV", "hard", "hard, routed"]
print(f"\nHard polymorph test materials per split: {hard.sum()}, of which routed to the structure model: {(hard & route).sum()}")
print("MAE in eV, mean over 3 splits (spread in brackets):")
summary = res.groupby("model", sort=False)[cols].agg(["mean", "std"])
for model, r in summary.iterrows():
    print(f"  {model:26s}" + "".join(f"  {c}: {r[(c, 'mean')]:.3f} ({r[(c, 'std')]:.3f})" for c in cols))
