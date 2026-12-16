import numpy as np
import pandas as pd
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# 1. Same data as advanced.py (all features are cached in data/)
df = pd.read_csv("data/polymorphs.csv")
counts = df["formula"].value_counts()
df = df[df["formula"].isin(counts[counts >= 2].index)].reset_index(drop=True)
df = df.merge(pd.read_csv("data/local.csv"), on="material_id")
adv = pd.read_csv("data/advanced.csv")
df = df.merge(adv, on="material_id")
df = pd.get_dummies(df, columns=["crystal_system"], prefix="cs", dtype=int)

comp = StrToComposition()
comp.set_n_jobs(1)
df = comp.featurize_dataframe(df, "formula", pbar=False)
ep = ElementProperty.from_preset("magpie")
ep.set_n_jobs(1)
df = ep.featurize_dataframe(df, col_id="composition", ignore_errors=True, pbar=False)

magpie_cols = ep.feature_labels()
struct_cols = ["density", "volume_per_atom", "nsites", "cn_mean", "cn_std", "cn_min",
               "cn_max", "bond_mean", "bond_std", "bond_min"]
struct_cols += [c for c in adv.columns if c != "material_id"]
struct_cols += [c for c in df.columns if c.startswith("cs_")]
df = df.dropna(subset=magpie_cols + struct_cols).reset_index(drop=True)

# 2. Repeat the whole experiment with 5 different random splits
def fit(cols, rows):
    m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    m.fit(rows[cols], rows["band_gap"])
    return m

full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
rows = []
for seed in [1, 2, 3, 4, 5]:
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    train, test = df.loc[train_idx], df.loc[test_idx]
    y = test["band_gap"].values
    true_hard = (test["formula"].map(full_range) > 1.0).values

    t_range = test["formula"].map(train.groupby("formula")["band_gap"]
                                  .agg(lambda x: x.max() - x.min())).fillna(0).values
    route = t_range > 0.5

    pred_A = fit(magpie_cols, train).predict(test[magpie_cols])
    pred_D = fit(magpie_cols + struct_cols, train).predict(test[magpie_cols + struct_cols])
    pred_G = np.where(route, pred_D, pred_A)

    for name, pred in [("A formula only", pred_A), ("D structure for all", pred_D),
                       ("G gated (0.5 eV)", pred_G)]:
        err = np.abs(pred - y)
        rows.append({"seed": seed, "model": name, "all": err.mean(),
                     "hard": err[true_hard].mean(), "easy": err[~true_hard].mean()})
    print(f"Split {seed} done")

res = pd.DataFrame(rows)
print("\nMAE per split (eV):")
print(res.pivot(index="seed", columns="model", values="all").round(3))
print("\nAverage and spread over 5 splits (eV):")
print(res.groupby("model")[["all", "hard", "easy"]].agg(["mean", "std"]).round(3))

gain = (res[res.model == "A formula only"]["all"].values
        - res[res.model == "G gated (0.5 eV)"]["all"].values)
print(f"\nGating improvement per split: {np.round(gain, 3)}")
print(f"Gating better on {(gain > 0).sum()} of 5 splits")
