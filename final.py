import os
import numpy as np
import pandas as pd
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty, IonProperty
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Final model on the DFT target, split into metals and non-metals, over 5 random splits.
# Needs the cached features from advanced.py and physics.py.

# 1. Same data as before
df = pd.read_csv("data/polymorphs.csv")
counts = df["formula"].value_counts()
df = df[df["formula"].isin(counts[counts >= 2].index)].reset_index(drop=True)
df = df.merge(pd.read_csv("data/local.csv"), on="material_id")
adv = pd.read_csv("data/advanced.csv")
df = df.merge(adv, on="material_id")
df = pd.get_dummies(df, columns=["crystal_system"], prefix="cs", dtype=int)

# 2. Physics features (cached by physics.py)
phys = pd.read_csv("data/physics.csv")
df = df.merge(phys, on="material_id")

# 3. Formula features: Magpie + ionic character
comp = StrToComposition()
comp.set_n_jobs(1)
df = comp.featurize_dataframe(df, "formula", pbar=False)
ep = ElementProperty.from_preset("magpie")
ep.set_n_jobs(1)
df = ep.featurize_dataframe(df, col_id="composition", ignore_errors=True, pbar=False)
ip = IonProperty(fast=True)
ip.set_n_jobs(1)
df = ip.featurize_dataframe(df, col_id="composition", ignore_errors=True, pbar=False)
df["compound possible"] = df["compound possible"].astype(float)

magpie_cols = ep.feature_labels()
struct_cols = ["density", "volume_per_atom", "nsites", "cn_mean", "cn_std", "cn_min",
               "cn_max", "bond_mean", "bond_std", "bond_min"]
struct_cols += [c for c in adv.columns if c != "material_id"]
struct_cols += [c for c in df.columns if c.startswith("cs_")]
df = df.dropna(subset=magpie_cols + struct_cols).reset_index(drop=True)
df = df.fillna(-1)   # materials where no oxidation state could be guessed

groups = {
    "oxidation + ionic": ["compound possible", "max ionic char", "avg ionic char", "oxi_found",
                          "cation_oxi_max", "cation_oxi_mean", "anion_oxi_min",
                          "d_mean", "d_max", "frac_d0", "frac_d10"],
    "+U flag": ["hubbard_u"],
    "magnetic flag": ["frac_open_d", "has_4f"],
    "dimensionality": ["dimensionality"],
}

comp_extra = groups["oxidation + ionic"] + groups["+U flag"] + groups["magnetic flag"]
struct_cols += groups["dimensionality"]
cols_base = magpie_cols
cols_A = magpie_cols + comp_extra
cols_D = magpie_cols + struct_cols + comp_extra

def rf():
    return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
rows = []
for seed in [1, 2, 3, 4, 5]:
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    train, test = df.loc[train_idx], df.loc[test_idx]
    y = test["band_gap"].values
    metal = y == 0
    hard = (test["formula"].map(full_range) > 1.0).values
    t_range = test["formula"].map(train.groupby("formula")["band_gap"]
                                  .agg(lambda x: x.max() - x.min())).fillna(0).values
    route = t_range > 0.5

    p_base = rf().fit(train[cols_base], train["band_gap"]).predict(test[cols_base])
    p_A = rf().fit(train[cols_A], train["band_gap"]).predict(test[cols_A])
    p_D = rf().fit(train[cols_D], train["band_gap"]).predict(test[cols_D])
    p_final = np.where(route, p_D, p_A)

    for name, p in [("Start of today: Magpie only", p_base), ("Final: gated + physics features", p_final)]:
        e = np.abs(np.clip(p, 0, None) - y)
        rows.append({"seed": seed, "model": name, "all": e.mean(), "metals": e[metal].mean(),
                     "non-metals": e[~metal].mean(), "hard": e[hard].mean()})
    print(f"Split {seed} done", flush=True)

res = pd.DataFrame(rows)
y_all = df["band_gap"]
print(f"\nDataset: {len(df)} materials, metals (gap = 0): {(y_all == 0).sum()} ({(y_all == 0).mean():.0%}), "
      f"non-metals: {(y_all > 0).sum()}")
print("\nMAE in eV, mean over 5 splits (spread in brackets):")
summary = res.groupby("model")[["all", "metals", "non-metals", "hard"]].agg(["mean", "std"])
for model, r in summary.iterrows():
    print(f"  {model:34s}" + "".join(f"  {c}: {r[(c, 'mean')]:.3f} ({r[(c, 'std')]:.3f})"
                                     for c in ["all", "metals", "non-metals", "hard"]))
