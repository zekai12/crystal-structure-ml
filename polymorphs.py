import os
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from mp_api.client import MPRester

# 1. Download every material within 0.1 eV/atom of stable (includes polymorphs)
if os.path.exists("data/polymorphs.csv"):
    df = pd.read_csv("data/polymorphs.csv")
else:
    load_dotenv()
    fields = ["material_id", "formula_pretty", "band_gap", "energy_above_hull",
              "is_stable", "density", "symmetry"]
    with MPRester(os.getenv("MP_API_KEY")) as mpr:
        docs = mpr.materials.summary.search(energy_above_hull=(0, 0.1), fields=fields)
    df = pd.DataFrame([{
        "material_id": str(d.material_id),
        "formula": d.formula_pretty,
        "band_gap": d.band_gap,
        "e_above_hull": d.energy_above_hull,
        "is_stable": d.is_stable,
        "density": d.density,
        "spacegroup": d.symmetry.symbol,
        "crystal_system": str(d.symmetry.crystal_system.value),
    } for d in docs])
    df = df.dropna(subset=["band_gap"])
    df.to_csv("data/polymorphs.csv", index=False)

print(f"Materials within 0.1 eV/atom of stable: {len(df)}")
print(f"Distinct formulas: {df['formula'].nunique()}")

# 2. How much does the band gap change for the SAME formula?
g = df.groupby("formula")["band_gap"]
spread = pd.DataFrame({"n": g.size(), "min": g.min(), "max": g.max()})
spread["range"] = spread["max"] - spread["min"]
poly = spread[spread["n"] >= 2]

print(f"\nFormulas with 2 or more polymorphs: {len(poly)}")
print(f"Median band gap range within a formula: {poly['range'].median():.2f} eV")
print(f"Formulas where polymorphs differ by more than 0.5 eV: {(poly['range'] > 0.5).mean():.0%}")
print(f"Formulas where polymorphs differ by more than 1 eV:   {(poly['range'] > 1.0).mean():.0%}")
flip = poly[(poly["min"] == 0) & (poly["max"] > 0)]
print(f"Formulas that are a metal in one structure and not in another: {len(flip)}")

# 3. The floor: best possible formula-only model predicts the average gap per formula
df["formula_mean"] = g.transform("mean")
floor_all = (df["band_gap"] - df["formula_mean"]).abs().mean()
in_poly = df["formula"].isin(poly.index)
floor_poly = (df.loc[in_poly, "band_gap"] - df.loc[in_poly, "formula_mean"]).abs().mean()
print(f"\nBest possible formula-only MAE on this dataset: {floor_all:.3f} eV")
print(f"Same, but only on polymorph formulas:           {floor_poly:.3f} eV")

# 4. Case studies from materials science
cols = ["material_id", "spacegroup", "crystal_system", "e_above_hull", "density", "band_gap"]
for f in ["TiO2", "SiO2", "C", "ZnS", "Al2O3"]:
    sub = df[df["formula"] == f].sort_values("e_above_hull")
    if len(sub):
        print(f"\n{f}: {len(sub)} structures")
        print(sub[cols].head(8).round(3).to_string(index=False))

# 5. Plot the spread
plt.figure(figsize=(7, 4))
plt.hist(poly["range"], bins=50)
plt.xlabel("Band gap range among polymorphs of one formula (eV)")
plt.ylabel("Number of formulas")
plt.title("How much structure alone changes the band gap")
plt.tight_layout()
plt.savefig("polymorph_spread.png", dpi=150)
print("\nSaved polymorph_spread.png")
