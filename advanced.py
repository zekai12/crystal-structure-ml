import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from monty.serialization import loadfn
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

ANGLE_BINS = [0, 75, 100, 115, 130, 160, 181]
ANGLE_NAMES = ["ang_lt75", "ang_90", "ang_109", "ang_120", "ang_130_160", "ang_180"]

def advanced_features(s):
    n = len(s)
    c, p, im, d = s.get_neighbor_list(r=5.0)
    keep = d > 0.01
    c, p, im, d = c[keep], p[keep], im[keep].astype(int), d[keep]
    nearest = np.full(n, 5.0)
    np.minimum.at(nearest, c, d)
    shell = d <= 1.15 * nearest[c]

    # Radial distribution: how many neighbours per atom at each distance (0.5 A bins)
    rdf, _ = np.histogram(d, bins=np.arange(1.0, 5.5, 0.5))
    feats = {f"rdf_{b:.1f}": v / n for b, v in zip(np.arange(1.0, 5.0, 0.5), rdf)}

    # First shell neighbours of every atom (index + periodic image)
    L = s.lattice.matrix
    X = s.cart_coords
    nb = [[] for _ in range(n)]
    for ci, pi, ii in zip(c[shell], p[shell], im[shell]):
        nb[ci].append((pi, tuple(ii)))

    # Bond angles and bond length distortion inside each first shell
    angles, distort = [], []
    for i in range(n):
        if len(nb[i]) < 2:
            continue
        v = np.array([X[q] + np.array(img) @ L - X[i] for q, img in nb[i]])
        r = np.linalg.norm(v, axis=1)
        distort.append(r.std() / r.mean())
        u = v / r[:, None]
        cosm = np.clip(u @ u.T, -1, 1)
        iu = np.triu_indices(len(u), 1)
        angles.extend(np.degrees(np.arccos(cosm[iu])))
    angles = np.array(angles)
    feats["angle_mean"] = angles.mean() if len(angles) else 0
    feats["angle_std"] = angles.std() if len(angles) else 0
    hist, _ = np.histogram(angles, bins=ANGLE_BINS)
    tot = max(len(angles), 1)
    for name, h in zip(ANGLE_NAMES, hist):
        feats[name] = h / tot
    feats["bond_distortion"] = np.mean(distort) if distort else 0

    # Polyhedra connectivity: do cation polyhedra share corners (1 anion), edges (2) or faces (3+)?
    en = np.array([np.nan_to_num(sp.X) for sp in s.species])
    anion = en == en.max()
    corner = edge = face = 0
    n_cat = int((~anion).sum())
    if 0 < n_cat < n:
        for i in np.where(~anion)[0]:
            shared = {}
            for a, ia in nb[i]:
                if not anion[a]:
                    continue
                for q, iq in nb[a]:
                    if anion[q]:
                        continue
                    t = (q, tuple(np.add(ia, iq)))
                    if t != (i, (0, 0, 0)):
                        shared[t] = shared.get(t, 0) + 1
            for k in shared.values():
                if k == 1:
                    corner += 1
                elif k == 2:
                    edge += 1
                else:
                    face += 1
    nc = max(n_cat, 1)
    feats["corner_share"] = corner / nc
    feats["edge_share"] = edge / nc
    feats["face_share"] = face / nc

    try:
        feats["spacegroup_num"] = s.get_space_group_info(symprec=0.1)[1]
    except Exception:
        feats["spacegroup_num"] = 0
    return feats


if __name__ == "__main__":
    # 1. Same polymorph materials and structures as coordination.py
    df = pd.read_csv("data/polymorphs.csv")
    counts = df["formula"].value_counts()
    df = df[df["formula"].isin(counts[counts >= 2].index)].reset_index(drop=True)
    structures = loadfn("data/poly_structures.json.gz")
    df = df[df["material_id"].isin(structures)].reset_index(drop=True)
    df = df.merge(pd.read_csv("data/local.csv"), on="material_id")

    # 2. Advanced structure features (parallel on all CPU cores, cached after first run)
    if os.path.exists("data/advanced.csv"):
        adv = pd.read_csv("data/advanced.csv")
    else:
        print("Computing advanced structure features (about 5 to 10 minutes)...")
        ids = df["material_id"].tolist()
        rows = Parallel(n_jobs=-1, batch_size=100, verbose=1)(
            delayed(advanced_features)(structures[m]) for m in ids)
        adv = pd.DataFrame(rows)
        adv.insert(0, "material_id", ids)
        adv.to_csv("data/advanced.csv", index=False)
    df = df.merge(adv, on="material_id")
    df = pd.get_dummies(df, columns=["crystal_system"], prefix="cs", dtype=int)

    # 3. Formula features (Magpie)
    comp = StrToComposition()
    comp.set_n_jobs(1)
    df = comp.featurize_dataframe(df, "formula", pbar=False)
    ep = ElementProperty.from_preset("magpie")
    ep.set_n_jobs(1)
    df = ep.featurize_dataframe(df, col_id="composition", ignore_errors=True, pbar=False)

    magpie_cols = ep.feature_labels()
    current_cols = ["density", "volume_per_atom", "nsites", "cn_mean", "cn_std",
                    "cn_min", "cn_max", "bond_mean", "bond_std", "bond_min"]
    new_cols = [c for c in adv.columns if c != "material_id"]
    new_cols += [c for c in df.columns if c.startswith("cs_")]
    df = df.dropna(subset=magpie_cols + current_cols + new_cols).reset_index(drop=True)

    # 4. Which test materials are the "hard" polymorphs? (formula gap range > 1 eV)
    rng = df.groupby("formula")["band_gap"].agg(lambda x: x.max() - x.min())
    df["hard"] = df["formula"].map(rng) > 1.0

    # 5. Four models, same split
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)
    y_train, y_test = df.loc[train_idx, "band_gap"], df.loc[test_idx, "band_gap"]
    hard = df.loc[test_idx, "hard"].values

    experiments = {
        "A  Magpie only": magpie_cols,
        "B  Structure only (all)": current_cols + new_cols,
        "C  Magpie + current structure": magpie_cols + current_cols,
        "D  Magpie + all structure": magpie_cols + current_cols + new_cols,
    }
    print(f"\nTest materials: {len(test_idx)}, of which hard polymorphs: {hard.sum()}")
    print(f"{'Model':32s} {'MAE all':>8s} {'MAE hard':>9s}")
    for name, cols in experiments.items():
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(df.loc[train_idx, cols], y_train)
        err = np.abs(model.predict(df.loc[test_idx, cols]) - y_test.values)
        print(f"{name:32s} {err.mean():8.3f} {err[hard].mean():9.3f}")

    imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
    print("\nTop 15 features (model D):")
    print(imp.head(15).round(3))
    print("\nShare from NEW structure features:", round(imp[new_cols].sum(), 3))

    # 6. Physics check: connectivity of classic polymorphs
    show = ["material_id", "spacegroup", "e_above_hull", "corner_share", "edge_share",
            "face_share", "bond_distortion", "band_gap"]
    for f in ["TiO2", "Al2O3", "SiO2"]:
        sub = df[df["formula"] == f].sort_values("e_above_hull")
        print(f"\n{f}:")
        print(sub[show].head(8).round(2).to_string(index=False))
