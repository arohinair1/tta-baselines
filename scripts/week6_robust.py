#!/usr/bin/env python
"""Robustness for spec (1): median (quantile) regression, and spec (1) + direction dummy + energy x direction.
Usage: python scripts/week6_robust.py --dataset results/week6_final_predcrop/week6_dataset.csv"""
import argparse, os
import pandas as pd, statsmodels.formula.api as smf
ARMS = ["bn_only", "energy", "pl", "energy_pl"]
NAMES = {"bn_only": "BN only", "energy": "energy", "pl": "pseudolabel", "energy_pl": "energy + pseudolabel"}
a = argparse.ArgumentParser(); a.add_argument("--dataset", required=True); args = a.parse_args()
d = pd.read_csv(args.dataset); d = d[d.setting.isin(ARMS)].copy()
d["y"] = 100 * d.dDice_myo; d["base100"] = 100 * d.base_dice_myo_start
d["energy_start10"] = 10 * d.energy_start; d["fg_start_k"] = d.fg_start / 1000
d["expansion"] = (d.direction == "es2ed").astype(int)
f1 = "y ~ energy_start10 + disp_mean + fg_start_k + n_steps + base100"
md = ["# Robustness checks for spec (1)", ""]
md += ["## A. Median regression (quantile 0.5), same covariates as spec (1)", "",
       "| arm | energy_start (per 0.1) | disp | size (per 1000) | n_steps | baseline Dice (per pt) |", "|---|---|---|---|---|---|"]
for s in ARMS:
    g = d[d.setting == s].dropna(subset=["energy_start", "disp_mean"])
    r = smf.quantreg(f1, g).fit(q=0.5)
    md.append(f"| {NAMES[s]} | " + " | ".join(f"{r.params[k]:+.3f} (p {r.pvalues[k]:.3f})" for k in ["energy_start10", "disp_mean", "fg_start_k", "n_steps", "base100"]) + " |")
md += ["", "## B. Spec (1) + expansion dummy + energy x expansion, patient-clustered SEs", "",
       "| arm | energy_start (per 0.1) | expansion | energy x expansion | baseline Dice | R2 |", "|---|---|---|---|---|---|"]
for s in ARMS:
    g = d[d.setting == s].dropna(subset=["energy_start", "disp_mean"])
    r = smf.ols(f1 + " + expansion + energy_start10:expansion", g).fit(cov_type="cluster", cov_kwds={"groups": g.patient})
    md.append(f"| {NAMES[s]} | " + " | ".join(f"{r.params[k]:+.3f} (p {r.pvalues[k]:.3f})" for k in ["energy_start10", "expansion", "energy_start10:expansion", "base100"]) + f" | {r.rsquared:.3f} |")
md += ["", "## C. Spec (1) within each direction", "",
       "| arm | direction | energy_start (per 0.1) | baseline Dice | n_steps | R2 |", "|---|---|---|---|---|---|"]
for s in ARMS:
    for dr, nm in [("ed2es", "contraction"), ("es2ed", "expansion")]:
        g = d[(d.setting == s) & (d.direction == dr)].dropna(subset=["energy_start", "disp_mean"])
        r = smf.ols(f1, g).fit(cov_type="cluster", cov_kwds={"groups": g.patient})
        md.append(f"| {NAMES[s]} | {nm} | " + " | ".join(f"{r.params[k]:+.3f} (p {r.pvalues[k]:.3f})" for k in ["energy_start10", "base100", "n_steps"]) + f" | {r.rsquared:.3f} |")
out = os.path.join(os.path.dirname(args.dataset), "ROBUST.md"); text = "\n".join(md); print(text); open(out, "w").write(text + "\n")
