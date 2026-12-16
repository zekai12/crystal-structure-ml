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

# 3. Decide which formulas are "hard" using ONLY the training data.
#    Hard polymorph formula = its known polymorphs differ in band gap by more than 1 eV.
#    (For a truly new material we would not know its test gap, so we must not use it.)
train_range = train.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
hard_formulas = set(train_range[train_range > 1.0].index)
route = test["formula"].isin(hard_formulas).values

# The "true" hard label from last time (uses test labels, only for reporting)
full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
true_hard = (test["formula"].map(full_range) > 1.0).values

print(f"Hard formulas found in training data: {len(hard_formulas)}")
print(f"Test materials routed to the structure model: {route.sum()} of {len(test)}")
print(f"Of the {true_hard.sum()} truly hard test materials, routing caught {(route & true_hard).sum()}")

# 4. Train the models
def fit(cols, rows):
    m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    m.fit(rows[cols], rows["band_gap"])
    return m

model_A = fit(magpie_cols, train)                                   # formula only
model_D = fit(magpie_cols + struct_cols, train)                     # formula + all structure
hard_train = train[train["formula"].isin(hard_formulas)]
model_H = fit(magpie_cols + struct_cols, hard_train)                # specialist: hard formulas only

pred_A = model_A.predict(test[magpie_cols])
pred_D = model_D.predict(test[magpie_cols + struct_cols])
pred_H = model_H.predict(test[magpie_cols + struct_cols])

results = {
    "A  formula only": pred_A,
    "D  formula + structure, everyone": pred_D,
    "G1 gated: D for hard, A for rest": np.where(route, pred_D, pred_A),
    "G2 gated: specialist for hard, A for rest": np.where(route, pred_H, pred_A),
    "Cheat: perfect routing (uses test labels)": np.where(true_hard, pred_D, pred_A),
}

print(f"\n{'Model':44s} {'MAE all':>8s} {'MAE hard':>9s} {'MAE easy':>9s}")
for name, pred in results.items():
    err = np.abs(pred - y_test)
    print(f"{name:44s} {err.mean():8.3f} {err[true_hard].mean():9.3f} {err[~true_hard].mean():9.3f}")

print("\nSpecialist trained on", len(hard_train), "materials from", len(hard_formulas), "hard formulas")
