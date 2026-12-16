# What Does ML Understand About Crystal Structure?

Project 2 of my materials ML portfolio. In [Project 1](https://github.com/zekai12/bandgap-predictor) I predicted band gaps from the chemical formula alone (0.29 eV MAE) and suspected polymorphs were the main limit. Here I test that: when does knowing the crystal structure actually help an ML model, which other physics matters, and how far are DFT labels from experiment?

Data: Materials Project (DFT, PBE functional). Models: random forests (plus a small gradient boosting model at the end), so the focus stays on what information the model gets.

## Results at a glance

Band gap MAE on 37,859 materials from formulas with several polymorphs (DFT target, mean over random splits):

| Step | MAE (eV) | What changed |
|:--|:--|:--|
| Formula only (Magpie) | 0.331 | starting point |
| + gating and physics features | 0.289 | structure only where polymorphs differ; oxidation states and d electron counts |
| + more data and a cautious metal call | 0.270 | formula model learns from 101k materials; predict 0 only when 70% sure |
| + tuned forest | 0.267 | 300 trees, 1/3 of features per split, chosen on training data |
| + stacking with a pretrained GNN fingerprint | **0.257** | a second model decides per material how to combine formula and structure |

Overall 22% lower error, and 18% lower on the hardest polymorphs (0.582 to 0.477). Every choice was tuned on training data only.

## 1. On stable materials, structure adds nothing

32,553 stable materials (same set as Project 1).

| Features | MAE (eV) |
|:--|:--|
| Predict the mean | 1.40 |
| Structure only (volume per atom, density, space group, crystal system) | 0.72 |
| Formula only (Magpie) | 0.30 |
| Formula + structure | 0.30 |

Structure alone carries real information, but on stable materials each formula has essentially one structure, so the formula already implies it. The structure features were redundant.

## 2. How much do polymorphs differ?

101,021 materials within 0.1 eV/atom of the convex hull; 11,299 formulas have two or more polymorphs.

* Median band gap range within a formula: 0.15 eV
* 14% of formulas have polymorphs differing by more than 1 eV
* 1,649 formulas are a metal in one structure and a semiconductor in another
* Lowest possible error for any formula only model on these polymorphs: 0.20 eV

This corrects Project 1: on the stable only set that floor is close to zero, so the 0.30 eV error there came from the model, not from polymorphs.

![Polymorph spread](polymorph_spread.png)

Case studies (DFT values):

| Formula | Polymorphs | Gaps of the 8 most stable (eV) | Why |
|:--|:--|:--|:--|
| SiO2 | 225 | 5.5 to 5.7 | every polymorph is corner sharing SiO4 tetrahedra |
| ZnS | 101 | mostly about 2.0 | stacking variants of zincblende and wurtzite |
| Al2O3 | 21 | 4.1 to 5.9 | Al switches between octahedral and tetrahedral sites |
| TiO2 | 21 | 1.8 to 2.9 | octahedra share 2 (rutile), 3 (brookite) or 4 (anatase) edges |

Two DFT limitations are visible here: PBE places anatase slightly below rutile in energy (rutile is stable in reality), and underestimates gaps (rutile 1.77 eV vs 3.0 eV in experiment).

## 3. Which structure features matter?

37,859 materials from polymorph formulas. I engineered descriptors of local geometry and connectivity: coordination numbers, bond length distortion, bond angle histogram, radial distribution, and whether cation polyhedra share corners, edges or faces. The connectivity descriptor reproduces textbook values (rutile 2 shared edges, anatase 4, corundum 1 shared face, rock salt 12 edges).

"Hard" polymorphs: formulas whose polymorphs differ in gap by more than 1 eV (28% of the test set).

| Model | MAE all | MAE hard | MAE easy |
|:--|:--|:--|:--|
| A Formula only | 0.330 | 0.589 | 0.230 |
| B Structure only | 0.632 | 0.657 | n/a |
| D Formula + all structure | 0.355 | 0.494 | 0.302 |

Structure features cut the error on hard polymorphs by 16%, but add noise for everything else. The overall MAE hid this.

## 4. Gated model: structure only where it matters

A formula is routed to the structure model only if its polymorphs in the **training data** already differ by more than 0.5 eV (using test labels for routing would be leakage). Averaged over 5 random splits:

| Model | MAE all | MAE hard | MAE easy |
|:--|:--|:--|:--|
| A Formula only | 0.331 ± 0.002 | 0.582 | 0.233 |
| D Structure for everyone | 0.360 ± 0.005 | 0.500 | 0.305 |
| **Gated** | **0.320 ± 0.003** | 0.538 | 0.236 |

Gating beats formula only on 5 of 5 splits (gain 0.009 to 0.014 eV). Routing unknown formulas to the structure model makes things worse: most unseen formulas are easy, so the safe default is the formula model.

## 5. Which other physics matters?

Same polymorph data and gated model, adding one group of physics features at a time (single split):

| Added | Gated MAE | Easy | Hard | Why |
|:--|:--|:--|:--|:--|
| Baseline | 0.316 | 0.233 | 0.529 | |
| Oxidation states, d electron count, ionic character | **0.290** | 0.203 | 0.512 | tells the model the electron count: d0 (Ti4+) and d10 (Zn2+) cations give clean wide gaps, open d shells give narrow gaps or metals |
| Magnetic flag (open d or 4f shell, from the formula) | 0.302 | 0.217 | 0.521 | overlaps with the d electron count |
| Hubbard +U flag | 0.315 | 0.232 | 0.530 | fully determined by the elements, which Magpie already sees |
| Dimensionality (0D to 3D bonding network) | 0.316 | 0.233 | 0.528 | 91% of materials are 3D |
| All of the above | **0.288** | 0.201 | 0.512 | confirmed over 5 splits: 0.289 ± 0.002 |
| All, gradient boosting (untuned) | 0.298 | 0.218 | 0.505 | best on hard polymorphs |

The magnetic flag is derived from the formula on purpose: the DFT magnetic moment comes from the same calculation as the band gap, so using it would be leakage for a new material.

## 6. From DFT to experiment

All labels above are DFT (PBE) gaps. I matched 3,150 compounds from Matbench's experimental band gap set (4,604 measured gaps) to their lowest energy Materials Project polymorph and compared ways to predict the measured gap (5-fold cross validation):

| Method | MAE all | MAE non-metals (1,135) |
|:--|:--|:--|
| Raw DFT | 0.388 | 0.945 |
| Scissor: DFT + constant | 0.360 | 0.761 |
| Linear: a x DFT + b | 0.361 | 0.761 |
| ML from formula only | 0.365 | 0.622 |
| ML with DFT gap as a feature | 0.299 | 0.545 |
| Delta learning: DFT + ML correction | **0.291** | 0.546 |

* PBE underestimates non-metal gaps by 0.83 eV on average (median ratio experiment/DFT 1.34).
* A constant shift (scissor) already removes 19% of the error; a learned, material specific correction removes 42%.
* The hardest cases are correlated transition metal oxides where PBE fails badly: Cu2O (experiment 2.58 eV, DFT 0.51), NiO (4.00 vs 2.39). Matching by formula also picks DFT's preferred polymorph, which may not be the phase that was measured.
* These numbers are on the matched subset, so they are not directly comparable with the Matbench leaderboard.

## 7. The full picture: metals vs non-metals

Final model (gated + physics features) on the DFT target, 5 random splits, compared with the formula only model I started with. 31% of these materials are metals.

| DFT target (37,859 materials) | All | Metals | Non-metals | Hard polymorphs |
|:--|:--|:--|:--|:--|
| Start: Magpie only | 0.331 ± 0.002 | 0.203 | 0.389 | 0.582 |
| Final: gated + physics | **0.289 ± 0.002** | 0.156 | 0.349 | 0.520 |
| Improvement | 13% | 23% | 10% | 11% |

Side by side with the experimental target:

| | All | Metals | Non-metals |
|:--|:--|:--|:--|
| Predicting DFT gaps (final model) | 0.289 | 0.156 | 0.349 |
| Predicting measured gaps (Delta learning) | 0.291 | about 0.15 | 0.546 |

* Metals are the easy part of any band gap dataset: the answer is always 0. The overall MAE is flattered by them, so non-metal MAE is the fairer number.
* The learned correction towards experiment slightly hurts metals (raw DFT about 0.07, Delta learning about 0.15, derived from the totals): it sometimes adds a small false gap. A metal classifier in front of it, as in Project 1, is the obvious fix.
* Non-metal error is much larger against experiment (0.546) than against DFT (0.349): experimental data is smaller (3,150 vs 37,859), noisier, and includes strongly correlated oxides where DFT itself fails.

## 8. Squeezing out the last errors

Starting from 0.289, one idea at a time (3 random splits each):

| Idea | MAE all | What it showed |
|:--|:--|:--|
| Formula model trained on all 101k materials, not only the 38k polymorphs | **0.274** | more data beat every model trick |
| Average random forest and gradient boosting | 0.292 | helps hard polymorphs (0.496), hurts metals: boosting never predicts exactly 0 |
| Two stage: metal classifier, then regressor | 0.277 | best for metals, worst for 0 to 1 eV gaps (0.350): narrow gap semiconductors get called metals |
| Cautious metal call: predict 0 only if the classifier is 70% sure, else use the normal model | **0.270** | small gaps wrongly called metal drop from 17% to 11% |
| Gaps of the same formula's other polymorphs as features | 0.274 | no gain: the forest already groups polymorphs, since they share formula features |
| CrystalNN local environment fingerprint | 0.271 | no gain: matches what my own coordination and connectivity features capture |
| Calibrating predictions | 0.271 | no gain (see below) |
| Tuned forest (chosen by out-of-bag error on training data) | **0.267** | about 1% |

An error breakdown on one split showed where the remaining error lives: 78% in oxides, 44% in materials with partly filled d shells, 19% from metal versus non-metal mistakes. Grouped by the true gap, the model looks too high for small gaps and too low for large ones. That is regression to the mean, which every imperfect model shows; grouped by the predicted gap the forest is already calibrated, which is why calibration did nothing.

**Magnetism, as a what-if.** Adding the DFT magnetic ordering and moment (not a fair input, since it comes from the same calculation as the gap) left the open d shell error unchanged (0.320 to 0.324) but cut hard polymorph error from 0.514 to 0.488. Polymorphs of one formula can relax into different magnetic states, and that changes the gap. The open d shell error is more likely DFT+U itself: such systems have several possible electronic solutions, so the labels are noisy.

## 9. A pretrained graph network and stacking

To give the model information my hand made features lack, I passed every structure once through a pretrained universal graph network (M3GNet, `M3GNet-PES-MatPES-PBE-2025.2` from matgl). It was trained on DFT energies and forces, never on band gaps, so there is no leakage. The averaged atom embeddings of its last layer give a 128 number fingerprint per crystal.

| Model | MAE all | Hard polymorphs | Hard, not routed |
|:--|:--|:--|:--|
| Best so far (hand features, gated) | 0.267 | 0.514 | 1.093 |
| + M3GNet fingerprint | 0.266 | 0.509 | 1.093 |
| M3GNet fingerprint instead of hand features | 0.267 | 0.512 | 1.093 |
| Structure model with M3GNet for every polymorph (no gate) | 0.285 | 0.464 | **0.857** |
| Blend, one weight per group (tuned on training data) | 0.265 | 0.505 | 1.071 |
| **Stacking + M3GNet + cautious metal call** | **0.257** | **0.477** | 0.947 |

* 128 pretrained numbers describe structure as well as all my hand engineered geometry (0.267 either way).
* "Hard, not routed" are polymorphs whose training siblings all look alike, so the gate never sends them to the structure model. They had a 1.09 eV error that nothing else moved. Structure can predict them (0.86 eV without the gate), but sending everything to the structure model hurts the other 90% of materials.
* Stacking solves this per material: a small gradient boosting model sees both predictions, how much they disagree, the gaps of the sibling polymorphs, both metal probabilities and the GNN fingerprint, and outputs the final gap. It learns only from out-of-bag predictions on the training data. It beats the blend on every subset; the gain (0.008 eV) is about three times the spread between splits.

## Conclusions

1. Composition determines most of the band gap. Structure matters for a minority of chemistries, where the local building blocks or their connectivity change.
2. What changes the gap is often how polyhedra connect (edge vs corner sharing, layer stacking), not how many neighbours each atom has. Simple averages miss this.
3. Hand crafted structure features help where they are relevant and hurt elsewhere. A gated model captures the benefit honestly, and a learned per material gate (stacking) does better still.
4. Knowing the electron count (oxidation states, d electrons) matters more than any extra structure descriptor.
5. Models trained on DFT inherit its gap underestimation; combining the DFT gap with a learned correction predicts measured gaps far better than DFT alone.
6. More data beat every model trick. After that, every remaining error has a named cause: polymorphs that look like their siblings but are not, DFT+U label noise in transition metal oxides, and the fuzzy boundary between metals and narrow gap semiconductors.
7. A pretrained graph network fingerprint matches all my hand made structure features, and is most useful as evidence for the stacking model. Training a graph network directly on band gaps is the next step.

## How to run

1. `pip install -r requirements.txt`, and put your Materials Project API key in `.env` as `MP_API_KEY=...`
2. `python download_structures.py` (stable set) and `python compare.py`
3. `python polymorphs.py`, then `python coordination.py`
4. `python advanced.py`, `python gated.py`, `python sweep.py`, `python robustness.py`
5. `python physics.py`, `python delta.py`, then `python final.py`
6. `python improve.py`, `python improve2.py`, `python improve3.py`, `python diagnose.py`, `python fix.py`, `python lastfix.py`
7. Pretrained GNN fingerprints in a separate environment: `python3.12 -m venv .venv-gnn`, `.venv-gnn/bin/pip install -r requirements-gnn.txt`, `.venv-gnn/bin/python embed_m3gnet.py`
8. `python gnn_compare.py`, `python blend.py`, then `python stack.py` (best model)

## Tools

Python, pymatgen, matminer, mp-api, scikit-learn, pandas, numpy, joblib, matplotlib, PyTorch, matgl (M3GNet)
