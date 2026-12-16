import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty, IonProperty
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from pymatgen.core import Composition
from physics import chemistry_features

# Diagnosis: where exactly does the best model (safe zero, t = 0.7, 0.270 eV) lose its eV?
# One split (seed 1). For every slice: how many materials, MAE, bias (+ = predicts too high),
# and SHARE of the total error. Big share + big bias = a slice a targeted fix can attack.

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

# 3. Extra materials: everything NOT in the polymorph set (formula features only)
extra = allm[~allm["material_id"].isin(df["material_id"])].merge(fx, on="formula")
extra = extra[["formula", "band_gap"] + cols_A]
print(f"Polymorph set: {len(df)} materials, extra materials for the formula model: {len(extra)}")

def rf():
    return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

def prob_metal(X_train, is_metal, X_test):
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X_train, is_metal)
    return clf.predict_proba(X_test)[:, list(clf.classes_).index(True)]

train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=1)
train, test = df.loc[train_idx], df.loc[test_idx].copy()
big = pd.concat([train[["formula", "band_gap"] + cols_A], extra], ignore_index=True)
y = test["band_gap"].values
t_range = test["formula"].map(train.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min()))
route = (t_range.fillna(0) > 0.5).values

pD = rf().fit(train[cols_D], train["band_gap"]).predict(test[cols_D])
pA = rf().fit(big[cols_A], big["band_gap"]).predict(test[cols_A])
p_metal = np.where(route, prob_metal(train[cols_D], train["band_gap"] == 0, test[cols_D]),
                   prob_metal(big[cols_A], big["band_gap"] == 0, test[cols_A]))
p = np.where(p_metal >= 0.7, 0.0, np.where(route, pD, pA))
p = np.clip(p, 0, None)
test["pred"] = p
test["err"] = np.abs(p - y)
test["signed"] = p - y
total = test["err"].sum()
print(f"\nTest materials: {len(test)}, MAE {test['err'].mean():.3f} eV (should be about 0.270)")


def anion_family(formula):
    els = [str(e) for e in Composition(formula).elements]
    for fam, members in [("oxide", {"O"}), ("fluoride", {"F"}), ("chloride/bromide/iodide", {"Cl", "Br", "I"}),
                         ("nitride", {"N"}), ("sulfide/selenide/telluride", {"S", "Se", "Te"}),
                         ("hydride", {"H"}), ("pnictide (P, As, Sb)", {"P", "As", "Sb"}),
                         ("carbide/boride/silicide", {"C", "B", "Si"})]:
        if members & set(els):
            return fam
    return "intermetallic / other"


def show(title, key, order=None):
    g = test.groupby(key, observed=True)
    t = pd.DataFrame({"n": g.size(), "MAE": g["err"].mean(), "bias": g["signed"].mean(),
                      "share of error": g["err"].sum() / total})
    if order is not None:
        t = t.reindex([o for o in order if o in t.index])
    else:
        t = t.sort_values("share of error", ascending=False)
    print(f"\n=== {title} ===")
    print(t.to_string(formatters={"MAE": "{:.3f}".format, "bias": "{:+.3f}".format,
                                  "share of error": "{:.0%}".format}))


gap_bins = [-0.001, 0, 0.5, 1, 2, 3, 4, 5, 6, 100]
gap_names = ["0 (metal)", "0 to 0.5", "0.5 to 1", "1 to 2", "2 to 3", "3 to 4", "4 to 5", "5 to 6", "above 6"]
test["true gap (eV)"] = pd.cut(y, gap_bins, labels=gap_names)
show("By true gap", "true gap (eV)", gap_names)

test["metal call"] = np.select(
    [(y == 0) & (p == 0), (y == 0) & (p > 0), (y > 0) & (p == 0)],
    ["metal, called metal", "metal, given a gap", "has gap, called metal"], "has gap, given a gap")
show("Metal / non-metal mistakes", "metal call")

n_sib = test["formula"].map(train["formula"].value_counts()).fillna(0).values
test["polymorph situation"] = np.select(
    [n_sib == 0, route], ["no sibling in training", "siblings differ > 0.5 eV (routed)"],
    "siblings agree (not routed)")
show("Polymorph situation", "polymorph situation")

test["chemistry"] = test["formula"].map(anion_family)
show("Chemistry family", "chemistry")

test["d / f electrons"] = np.select(
    [test["has_4f"] > 0, test["frac_open_d"] > 0, test["d_max"] >= 0],
    ["f elements (lanthanides)", "open d shell (magnetic)", "closed d shell (d0 or d10)"], "no transition metal")
show("Transition metals", "d / f electrons")

test["elements"] = test["formula"].map(lambda f: min(len(Composition(f).elements), 5)).astype(str).replace("5", "5+")
show("Number of elements", "elements", ["1", "2", "3", "4", "5+"])

test["stability"] = pd.cut(test["e_above_hull"], [-1, 0.0, 0.025, 0.05, 0.1, 10],
                           labels=["stable (0)", "0 to 25 meV", "25 to 50 meV", "50 to 100 meV", "above 100 meV"])
show("Energy above hull", "stability", ["stable (0)", "0 to 25 meV", "25 to 50 meV", "50 to 100 meV", "above 100 meV"])

test["dimension"] = test["dimensionality"].map({0: "0D molecules", 1: "1D chains", 2: "2D layers", 3: "3D", -1: "failed"})
show("Dimensionality", "dimension")

print("\n=== 25 worst predictions ===")
worst = test.nlargest(25, "err")[["formula", "material_id", "band_gap", "pred", "e_above_hull", "polymorph situation"]]
print(worst.round(2).to_string(index=False))
