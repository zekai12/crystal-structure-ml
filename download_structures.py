import os
from dotenv import load_dotenv
from mp_api.client import MPRester
from monty.serialization import dumpfn
import pandas as pd

load_dotenv()
api_key = os.getenv("MP_API_KEY")

fields = [
    "material_id", "formula_pretty", "band_gap", "is_metal",
    "nsites", "volume", "density", "symmetry", "structure",
]

with MPRester(api_key) as mpr:
    docs = mpr.materials.summary.search(is_stable=True, fields=fields)

print(f"Downloaded {len(docs)} materials")

rows = []
structures = {}
for d in docs:
    mid = str(d.material_id)
    rows.append({
        "material_id": mid,
        "formula": d.formula_pretty,
        "band_gap": d.band_gap,
        "is_metal": d.is_metal,
        "nsites": d.nsites,
        "volume_per_atom": d.volume / d.nsites,
        "density": d.density,
        "spacegroup": d.symmetry.number,
        "crystal_system": str(d.symmetry.crystal_system.value),
    })
    structures[mid] = d.structure

df = pd.DataFrame(rows)
df.to_csv("data/structures.csv", index=False)
dumpfn(structures, "data/structures.json.gz")

print(df.head())
print(df["crystal_system"].value_counts())