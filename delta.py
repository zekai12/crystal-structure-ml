import os
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from matminer.datasets import load_dataset
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty, IonProperty
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from physics import chemistry_features

def reduced(f):
    try:
        return Composition(f).reduced_formula
    except Exception:
        return None

# 1. Experimental band gaps (Matbench, ~4,600 compounds measured in the lab)
if os.path.exists("data/expt_gap.csv"):
    exp = pd.read_csv("data/expt_gap.csv")
else:
    raw = load_dataset("matbench_expt_gap")
    gap_col = [c for c in raw.columns if "gap" in c][0]
    comp_col = [c for c in raw.columns if c != gap_col][0]
    exp = pd.DataFrame({"formula": raw[comp_col].astype(str), "gap_exp": raw[gap_col]})
    exp.to_csv("data/expt_gap.csv", index=False)
exp["formula"] = exp["formula"].map(reduced)

# 2. DFT gap for the same formula: the lowest energy polymorph in Materials Project
mp = pd.read_csv("data/polymorphs.csv")
mp["formula"] = mp["formula"].map(reduced)
mp = mp.sort_values("e_above_hull").drop_duplicates("formula")
df = exp.merge(mp[["formula", "band_gap"]], on="formula").rename(columns={"band_gap": "gap_dft"})
df = df.dropna().drop_duplicates("formula").reset_index(drop=True)
print(f"Experimental compounds: {len(exp)}, matched to a DFT calculation: {len(df)}")

# 3. Features: Magpie + ionic character + oxidation states / d electrons / +U / magnetic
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
chem = pd.DataFrame([chemistry_features(f) for f in df["formula"]])
df = pd.concat([df, chem], axis=1).fillna(-1)
feat = ep.feature_labels() + ["compound possible", "max ionic char", "avg ionic char"] + list(chem.columns)

# 4. How wrong is DFT compared with experiment?
diff = df["gap_exp"] - df["gap_dft"]
nm = df["gap_exp"] > 0
print(f"\nNon-metals (experiment gap > 0): {nm.sum()}")
print(f"Average (experiment - DFT) for non-metals: {diff[nm].mean():.2f} eV")
print(f"Ratio experiment / DFT (median, non-metals with DFT gap > 0.5 eV): "
      f"{(df.gap_exp / df.gap_dft)[nm & (df.gap_dft > 0.5)].median():.2f}")

# 5. Compare correction strategies with 5-fold cross validation
rf = lambda: RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
preds = {k: np.zeros(len(df)) for k in
         ["1 Raw DFT", "2 Scissor: DFT + constant", "3 Linear: a x DFT + b",
          "4 ML from formula only (no DFT)", "5 ML with DFT gap as a feature",
          "6 Delta learning: DFT + ML correction"]}
for tr, te in KFold(5, shuffle=True, random_state=42).split(df):
    a, b = df.iloc[tr], df.iloc[te]
    preds["1 Raw DFT"][te] = b.gap_dft
    preds["2 Scissor: DFT + constant"][te] = b.gap_dft + (a.gap_exp - a.gap_dft)[a.gap_exp > 0].mean() * (b.gap_dft > 0)
    slope, icpt = np.polyfit(a.gap_dft[a.gap_exp > 0], a.gap_exp[a.gap_exp > 0], 1)
    preds["3 Linear: a x DFT + b"][te] = np.where(b.gap_dft > 0, slope * b.gap_dft + icpt, 0)
    preds["4 ML from formula only (no DFT)"][te] = rf().fit(a[feat], a.gap_exp).predict(b[feat])
    preds["5 ML with DFT gap as a feature"][te] = rf().fit(a[feat + ["gap_dft"]], a.gap_exp).predict(b[feat + ["gap_dft"]])
    corr = rf().fit(a[feat + ["gap_dft"]], a.gap_exp - a.gap_dft).predict(b[feat + ["gap_dft"]])
    preds["6 Delta learning: DFT + ML correction"][te] = b.gap_dft + corr

print(f"\nLinear fit (last fold): experiment = {slope:.2f} x DFT + {icpt:.2f} eV")
print(f"\n{'Method (vs experiment)':42s} {'MAE all':>8s} {'MAE non-metal':>14s}")
for k, p in preds.items():
    p = np.clip(p, 0, None)
    df[k] = p
    e = np.abs(p - df.gap_exp)
    print(f"{k:42s} {e.mean():8.3f} {e[nm].mean():14.3f}")

# 6. Famous materials
show = ["Si", "GaAs", "ZnO", "TiO2", "ZnS", "NiO", "Al2O3", "GaN", "MgO", "Cu2O"]
cols = ["formula", "gap_exp", "gap_dft", "6 Delta learning: DFT + ML correction"]
print("\nExamples (eV):")
print(df[df.formula.isin(show)][cols].round(2).rename(columns={cols[3]: "delta_pred"}).to_string(index=False))
