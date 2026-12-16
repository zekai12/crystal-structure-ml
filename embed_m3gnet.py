import os
import sys
import numpy as np
import pandas as pd
import torch
import matgl
from monty.serialization import loadfn

# Pass every polymorph structure through the pretrained M3GNet universal potential once and keep its
# internal description of each atom after the last message-passing block (64 numbers per atom).
# Average and spread over atoms = a 128-number "fingerprint" of the crystal, saved to data/m3gnet.csv.
# M3GNet was trained on Materials Project energies and forces, never on band gaps.
# Safe to stop with Ctrl+C: it saves every 1000 structures and continues where it left off.

OUT = "data/m3gnet.csv"
torch.set_grad_enabled(False)
model = matgl.load_model("M3GNet-PES-MatPES-PBE-2025.2").model
model.eval()
last = f"gc_{model.n_blocks}"


def fingerprint(s):
    try:
        model.predict_structure(s)
        node = model.feature_dict[last]["node_feat"].numpy()
        return np.concatenate([node.mean(axis=0), node.std(axis=0)])
    except Exception as ex:
        print(f"  failed: {s.composition.reduced_formula}: {ex}", file=sys.stderr)
        return None


structures = loadfn("data/poly_structures.json.gz")
done = pd.read_csv(OUT) if os.path.exists(OUT) else None
have = set() if done is None else set(done["material_id"])
todo = [m for m in structures if m not in have]
print(f"{len(structures)} structures, {len(todo)} still to do", flush=True)

rows = []
for k, m in enumerate(todo, 1):
    fp = fingerprint(structures[m])
    if fp is not None:
        rows.append([m] + fp.tolist())
    if k % 1000 == 0 or k == len(todo):
        new = pd.DataFrame(rows, columns=["material_id"] + [f"m3g_{i}" for i in range(len(rows[0]) - 1)]) if rows else None
        if new is not None:
            done = new if done is None else pd.concat([done, new], ignore_index=True)
            done.to_csv(OUT, index=False)
        rows = []
        print(f"  {k} / {len(todo)} done", flush=True)
print(f"Saved {len(done)} fingerprints to {OUT}")
