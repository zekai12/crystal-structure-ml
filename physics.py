import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from monty.serialization import loadfn
from pymatgen.core import Composition, Element
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import MinimumDistanceNN
from pymatgen.analysis.dimensionality import get_dimensionality_larsen
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty, IonProperty
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

U_METALS = {"Co", "Cr", "Fe", "Mn", "Mo", "Ni", "V", "W"}   # Materials Project adds +U for these in oxides/fluorides


# ---------- New physics features ----------
def chemistry_features(formula):
    """Oxidation states, d-electron count, +U flag, magnetic flag. Uses the formula only."""
    comp = Composition(formula)
    els = {str(e) for e in comp.elements}
    total = comp.num_atoms
    f = {
        "hubbard_u": int(bool(els & U_METALS) and bool(els & {"O", "F"})),
        "has_4f": int(any(Element(e).is_lanthanoid for e in els)),
    }
    try:
        guesses = comp.oxi_state_guesses(max_sites=-20)
    except Exception:
        guesses = []
    if not guesses:
        f.update({"oxi_found": 0, "cation_oxi_max": np.nan, "cation_oxi_mean": np.nan,
                  "anion_oxi_min": np.nan, "d_mean": np.nan, "d_max": np.nan,
                  "frac_d0": np.nan, "frac_d10": np.nan, "frac_open_d": np.nan})
        return f
    ox = guesses[0]
    cat = {e: o for e, o in ox.items() if o > 0}
    an = {e: o for e, o in ox.items() if o < 0}
    w = {e: comp[e] / total for e in ox}
    d_counts, d_w = [], []
    for e, o in cat.items():
        el = Element(e)
        if el.is_transition_metal and 3 <= el.group <= 12:
            d = min(max(el.group - o, 0), 10)   # d electrons left on the cation, e.g. Ti4+ -> d0, Ni2+ -> d8
            d_counts.append(d)
            d_w.append(w[e])
    d_counts, d_w = np.array(d_counts), np.array(d_w)
    f.update({
        "oxi_found": 1,
        "cation_oxi_max": max(cat.values()) if cat else 0,
        "cation_oxi_mean": np.mean(list(cat.values())) if cat else 0,
        "anion_oxi_min": min(an.values()) if an else 0,
        "d_mean": float(np.average(d_counts, weights=d_w)) if len(d_counts) else -1,
        "d_max": float(d_counts.max()) if len(d_counts) else -1,
        "frac_d0": float(d_w[d_counts == 0].sum()),
        "frac_d10": float(d_w[d_counts == 10].sum()),
        "frac_open_d": float(d_w[(d_counts > 0) & (d_counts < 10)].sum()),  # partly filled d shell = magnetic
    })
    return f


def dimensionality(s):
    """0 = molecules, 1 = chains, 2 = layers, 3 = fully 3D bonded network."""
    try:
        nn = MinimumDistanceNN(tol=0.15, cutoff=5.0)
        build = getattr(StructureGraph, "from_local_env_strategy", None) or StructureGraph.with_local_env_strategy
        return get_dimensionality_larsen(build(s, nn))
    except Exception:
        return -1


if __name__ == "__main__":
    # 1. Same data as before
    df = pd.read_csv("data/polymorphs.csv")
    counts = df["formula"].value_counts()
    df = df[df["formula"].isin(counts[counts >= 2].index)].reset_index(drop=True)
    df = df.merge(pd.read_csv("data/local.csv"), on="material_id")
    adv = pd.read_csv("data/advanced.csv")
    df = df.merge(adv, on="material_id")
    df = pd.get_dummies(df, columns=["crystal_system"], prefix="cs", dtype=int)

    # 2. New features (cached after the first run)
    if os.path.exists("data/physics.csv"):
        phys = pd.read_csv("data/physics.csv")
    else:
        print("Computing oxidation states for each formula...")
        formulas = df["formula"].unique().tolist()
        chem = Parallel(n_jobs=-1, batch_size=50, verbose=1)(
            delayed(chemistry_features)(f) for f in formulas)
        chem = pd.DataFrame(chem)
        chem.insert(0, "formula", formulas)
        print("Computing dimensionality for each structure...")
        structures = loadfn("data/poly_structures.json.gz")
        ids = df["material_id"].tolist()
        dims = Parallel(n_jobs=-1, batch_size=50, verbose=1)(
            delayed(dimensionality)(structures[m]) for m in ids)
        phys = df[["material_id", "formula"]].copy()
        phys["dimensionality"] = dims
        phys = phys.merge(chem, on="formula").drop(columns="formula")
        phys.to_csv("data/physics.csv", index=False)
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

    print("\nDimensionality counts (0 molecule, 1 chain, 2 layer, 3 bulk, -1 failed):")
    print(df["dimensionality"].value_counts().sort_index().to_string())
    print("Materials computed with +U:", int(df["hubbard_u"].sum()))

    # 4. Same split and gating rule as before (route if training polymorphs differ > 0.5 eV)
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)
    train, test = df.loc[train_idx], df.loc[test_idx]
    y = test["band_gap"].values
    full_range = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
    hard = (test["formula"].map(full_range) > 1.0).values
    t_range = test["formula"].map(train.groupby("formula")["band_gap"]
                                  .agg(lambda x: x.max() - x.min())).fillna(0).values
    route = t_range > 0.5

    def rf():
        return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

    def gb():
        return HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.05, max_leaf_nodes=63,
                                             early_stopping=True, validation_fraction=0.1,
                                             random_state=42)

    def run(name, extra, make=rf):
        cols_A = magpie_cols + extra
        cols_D = magpie_cols + struct_cols + extra
        pA = make().fit(train[cols_A], train["band_gap"]).predict(test[cols_A])
        pD = make().fit(train[cols_D], train["band_gap"]).predict(test[cols_D])
        pG = np.where(route, pD, pA)
        out = []
        for label, p in [("formula", pA), ("structure all", pD), ("gated", pG)]:
            e = np.abs(np.clip(p, 0, None) - y)
            out.append(f"{e.mean():.3f}")
        eg = np.abs(np.clip(pG, 0, None) - y)
        print(f"{name:34s} {out[0]:>8s} {out[1]:>9s} {out[2]:>7s} {eg[hard].mean():8.3f} {eg[~hard].mean():8.3f}", flush=True)

    print(f"\n{'Experiment (random forest)':34s} {'formula':>8s} {'struct all':>9s} {'gated':>7s} {'g hard':>8s} {'g easy':>8s}")
    run("Baseline (Magpie + structure)", [])
    comp_extra = groups["oxidation + ionic"] + groups["+U flag"] + groups["magnetic flag"]
    for g in ["oxidation + ionic", "+U flag", "magnetic flag"]:
        run(f"+ {g}", groups[g])
    # dimensionality describes the structure, so it only goes into the structure model
    struct_cols += groups["dimensionality"]
    run("+ dimensionality", [])
    run("+ ALL new features", comp_extra)

    print(f"\n{'Experiment (gradient boosting)':34s} {'formula':>8s} {'struct all':>9s} {'gated':>7s} {'g hard':>8s} {'g easy':>8s}")
    run("GB + ALL new features", comp_extra, make=gb)
