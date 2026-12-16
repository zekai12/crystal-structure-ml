import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from mp_api.client import MPRester
from monty.serialization import dumpfn, loadfn
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Keep only formulas that have 2 or more polymorphs (from polymorphs.py)
df = pd.read_csv("data/polymorphs.csv")
counts = df["formula"].value_counts()
df = df[df["formula"].isin(counts[counts >= 2].index)].reset_index(drop=True)
print(f"Polymorph materials: {len(df)} ({df['formula'].nunique()} formulas)")

# 2. Download their crystal structures (only the first time)
if os.path.exists("data/poly_structures.json.gz"):
    structures = loadfn("data/poly_structures.json.gz")
else:
    load_dotenv()
    ids = df["material_id"].tolist()
    structures = {}
    with MPRester(os.getenv("MP_API_KEY")) as mpr:
        for i in range(0, len(ids), 1000):
            docs = mpr.materials.summary.search(material_ids=ids[i:i + 1000],
                                                fields=["material_id", "structure"])
            for d in docs:
                structures[str(d.material_id)] = d.structure
            print(f"Downloaded {len(structures)} / {len(ids)} structures")
    dumpfn(structures, "data/poly_structures.json.gz")

df = df[df["material_id"].isin(structures)].reset_index(drop=True)

# 3. Local coordination features: for each atom, find its first shell of neighbours
#    (all atoms within 15% of the nearest neighbour distance), then summarise.
def local_features(s):
    n = len(s)
    centers, _, _, dists = s.get_neighbor_list(r=5.0)
    keep = dists > 0.01
    centers, dists = centers[keep], dists[keep]
    nearest = np.full(n, 5.0)
    np.minimum.at(nearest, centers, dists)
    in_shell = dists <= 1.15 * nearest[centers]
    cn = np.bincount(centers[in_shell], minlength=n)
    return {
        "cn_mean": cn.mean(), "cn_std": cn.std(), "cn_min": cn.min(), "cn_max": cn.max(),
        "bond_mean": nearest.mean(), "bond_std": nearest.std(), "bond_min": nearest.min(),
        "volume_per_atom": s.volume / n, "nsites": n,
    }

if os.path.exists("data/local.csv"):
    local = pd.read_csv("data/local.csv")
else:
    print("Computing coordination features (a few minutes)...")
    local = pd.DataFrame([{"material_id": m, **local_features(structures[m])}
                          for m in df["material_id"]])
    local.to_csv("data/local.csv", index=False)
df = df.merge(local, on="material_id")

# 4. Formula features (Magpie), same as before
comp = StrToComposition()
comp.set_n_jobs(1)
df = comp.featurize_dataframe(df, "formula")
ep = ElementProperty.from_preset("magpie")
ep.set_n_jobs(1)
df = ep.featurize_dataframe(df, col_id="composition", ignore_errors=True)

formula_cols = ep.feature_labels()
global_cols = ["density", "volume_per_atom", "nsites"]
local_cols = ["cn_mean", "cn_std", "cn_min", "cn_max", "bond_mean", "bond_std", "bond_min"]
df = df.dropna(subset=formula_cols + global_cols + local_cols).reset_index(drop=True)

# 5. Train three models on the same split
train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)
y_train, y_test = df.loc[train_idx, "band_gap"], df.loc[test_idx, "band_gap"]

print("\nFloor for ANY formula-only model on polymorphs: about 0.20 eV")
feature_sets = {
    "Formula only": formula_cols,
    "Formula + global structure": formula_cols + global_cols,
    "Formula + global + local": formula_cols + global_cols + local_cols,
}
for name, cols in feature_sets.items():
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(df.loc[train_idx, cols], y_train)
    pred = model.predict(df.loc[test_idx, cols])
    print(f"{name:28s} MAE: {mean_absolute_error(y_test, pred):.3f} eV")

imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
print("\nTop 10 features (full model):")
print(imp.head(10).round(3))
print("Share from local coordination features:", round(imp[local_cols].sum(), 3))

# 6. The physics: coordination vs band gap for classic polymorphs
show = ["material_id", "spacegroup", "e_above_hull", "cn_mean", "cn_max", "bond_mean", "band_gap"]
for f in ["TiO2", "Al2O3", "C", "SiO2"]:
    sub = df[df["formula"] == f].sort_values("e_above_hull")
    print(f"\n{f}:")
    print(sub[show].head(8).round(2).to_string(index=False))
