import os
import pandas as pd
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("data/structures.csv")

# 1. Formula features (Magpie), same as Project 1. Saved after the first run.
if os.path.exists("data/magpie.csv"):
    magpie = pd.read_csv("data/magpie.csv")
else:
    print("Computing Magpie features (takes a few minutes, only the first time)...")
    comp = StrToComposition()
    comp.set_n_jobs(1)
    tmp = comp.featurize_dataframe(df[["material_id", "formula"]], "formula")
    ep = ElementProperty.from_preset("magpie")
    ep.set_n_jobs(1)
    tmp = ep.featurize_dataframe(tmp, col_id="composition", ignore_errors=True)
    magpie = tmp[["material_id"] + ep.feature_labels()]
    magpie.to_csv("data/magpie.csv", index=False)

formula_cols = [c for c in magpie.columns if c != "material_id"]
df = df.merge(magpie, on="material_id")

# 2. Structure features: how the atoms are packed and arranged
df = pd.get_dummies(df, columns=["crystal_system"], prefix="cs", dtype=int)
structure_cols = ["volume_per_atom", "density", "spacegroup", "nsites"]
structure_cols += [c for c in df.columns if c.startswith("cs_")]

df = df.dropna(subset=formula_cols + structure_cols)
print(f"Materials used: {len(df)}")

# 3. Same 80/20 split for every model, so the comparison is fair
train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)
y_train = df.loc[train_idx, "band_gap"]
y_test = df.loc[test_idx, "band_gap"]

feature_sets = {
    "Formula only": formula_cols,
    "Structure only": structure_cols,
    "Formula + structure": formula_cols + structure_cols,
}

print(f"\nBaseline (predict the mean): {mean_absolute_error(y_test, [y_train.mean()] * len(y_test)):.3f} eV")
for name, cols in feature_sets.items():
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(df.loc[train_idx, cols], y_train)
    pred = model.predict(df.loc[test_idx, cols])
    print(f"{name:22s} MAE: {mean_absolute_error(y_test, pred):.3f} eV")

# 4. What does the combined model rely on?
imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
print("\nTop 10 features (formula + structure model):")
print(imp.head(10).round(3))
print("\nShare of importance from structure features:", round(imp[structure_cols].sum(), 3))
