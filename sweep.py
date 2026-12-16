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

# 2. Same split as before
train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)
train, test = df.loc[train_idx], df.loc[test_idx]
y_test = test["band_gap"].values

# 3. Train the two models once
def fit(cols, rows):
    m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    m.fit(rows[cols], rows["band_gap"])
    return m

pred_A = fit(magpie_cols, train).predict(test[magpie_cols])
pred_D = fit(magpie_cols + struct_cols, train).predict(test[magpie_cols + struct_cols])

full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
true_hard = (test["formula"].map(full_range) > 1.0).values

# 4. What the training data tells us about each test formula
stats = train.groupby("formula")["band_gap"].agg(["count", "min", "max"])
stats["range"] = stats["max"] - stats["min"]
n_train = test["formula"].map(stats["count"]).fillna(0).values
t_range = test["formula"].map(stats["range"]).fillna(0).values
print(f"Test materials whose formula has 0 or 1 polymorph in training: {(n_train <= 1).sum()} of {len(test)}")
print(f"  ...of those, truly hard: {((n_train <= 1) & true_hard).sum()}")

# 5. Try different routing rules
print(f"\n{'Rule':52s} {'routed':>7s} {'MAE all':>8s} {'MAE hard':>9s} {'MAE easy':>9s}")
def report(name, route):
    pred = np.where(route, pred_D, pred_A)
    err = np.abs(pred - y_test)
    print(f"{name:52s} {route.sum():7d} {err.mean():8.3f} {err[true_hard].mean():9.3f} {err[~true_hard].mean():9.3f}")

report("A only (no routing)", np.zeros(len(test), bool))
for thr in [0.1, 0.25, 0.5, 1.0, 1.5]:
    report(f"train range > {thr} eV", t_range > thr)
    report(f"train range > {thr} eV, OR formula unknown in train", (t_range > thr) | (n_train <= 1))
report("Cheat: perfect routing (uses test labels)", true_hard)
