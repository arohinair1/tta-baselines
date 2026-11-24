#!/usr/bin/env python
"""
Week 6 follow-ups requested by Prof. Vytlacil (11/24):

  1. Covariate summary table (mean, sd, min, max, n) for the regressors.
  2. Interpretation in Dice units: mean baseline accuracy, mean outcome accuracy per arm,
     and the predicted gain at the bottom vs top decile of baseline accuracy with the other
     covariates at their means (from spec (1): dDice ~ energy_start + disp + size + n_steps + base_dice).
  3. Top-coding: how many observations sit at Dice = 100 (and at 0) for baseline and outcome.
  4. Formal test of differences in accuracy across arms. Every slice gets every arm (paired design),
     so: (a) stacked regression dDice ~ C(arm) with patient-clustered SEs, Wald test that all arm
     effects are equal; (b) pairwise arm differences on the same slice, mean with clustered SE and p,
     plus a Wilcoxon signed-rank test.
  Also: hold-out structure, stated for the write-up.

Reads results/week6_final_predcrop/week6_dataset.csv (from build_week6.py). Writes SUMMARY.md.

Usage:
  python scripts/week6_summary.py --dataset results/week6_final_predcrop/week6_dataset.csv --out results/week6_final_predcrop
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

COV = [("base_dice_myo_start", "baseline Dice (no adaptation, start frame)", 100),
       ("base_dice_myo_end", "baseline Dice (no adaptation, end frame)", 100),
       ("energy_start", "plausibility (energy) score of the starting outline, 0-1", 1),
       ("disp_mean", "heart displacement between visited frames (px)", 1),
       ("fg_start", "predicted heart size at the start frame (px)", 1),
       ("n_steps", "adaptation steps in the sequence", 1)]
ARMS = ["bn_only", "energy", "pl", "energy_pl"]
NAMES = {"bn_only": "BN only", "energy": "energy", "pl": "pseudolabel", "energy_pl": "energy + pseudolabel"}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dataset", required=True); a.add_argument("--out", default=None)
    args = a.parse_args()
    out = args.out or os.path.dirname(args.dataset)
    d = pd.read_csv(args.dataset)
    d = d[d.setting.isin(ARMS)].copy()
    d["y"] = 100 * d.dDice_myo; d["out_dice"] = 100 * d.dice_myo_end
    d["base100"] = 100 * d.base_dice_myo_start; d["base_end100"] = 100 * d.base_dice_myo_end
    one = d[d.setting == "energy_pl"]             # covariates are the same across arms; use one arm
    md = [f"# Week 6 summary tables  ({args.dataset})",
          f"{one.patient.nunique()} patients, {len(one)} sequences per arm (slices x two directions), 4 arms", ""]

    # 1. covariate summary
    md += ["## 1. Covariates", "", "| covariate | mean | sd | min | max | n |", "|---|---|---|---|---|---|"]
    for col, desc, scale in COV:
        v = one[col] * scale
        md.append(f"| {desc} | {v.mean():.2f} | {v.std():.2f} | {v.min():.2f} | {v.max():.2f} | {v.notna().sum()} |")
    if "vendorname" in one:
        vc = one.vendorname.value_counts()
        md.append(f"| scanner vendor (share of sequences) | " + ", ".join(f"{k} {100*v/len(one):.0f}%" for k, v in vc.items()) + " | | | | |")
    md.append(f"| direction (share) | contraction (ED->ES) {100*(one.direction=='ed2es').mean():.0f}%, expansion {100*(one.direction=='es2ed').mean():.0f}% | | | | |")

    # 2. accuracy levels and decile interpretation
    md += ["", "## 2. Accuracy in Dice units", "",
           f"Baseline (no adaptation) Myo Dice at the start frame: mean {one.base100.mean():.1f} (sd {one.base100.std():.1f}); at the end frame: mean {one.base_end100.mean():.1f} (sd {one.base_end100.std():.1f}).", "",
           "| arm | outcome Dice at end frame, mean (sd) | gain over no adaptation, mean (sd) | share improved |", "|---|---|---|---|"]
    for s in ARMS:
        g = d[d.setting == s]
        md.append(f"| {NAMES[s]} | {g.out_dice.mean():.1f} ({g.out_dice.std():.1f}) | {g.y.mean():+.2f} ({g.y.std():.1f}) | {(g.y > 0).mean():.2f} |")
    q10, q90 = one.base100.quantile(0.1), one.base100.quantile(0.9)
    md += ["", f"Predicted gain at the bottom decile (baseline Dice = {q10:.1f}) vs top decile ({q90:.1f}) of baseline accuracy, other covariates at their means, from spec (1):", "",
           "| arm | coef on baseline Dice (per point) | predicted gain, bottom decile | predicted gain, top decile |", "|---|---|---|---|"]
    for s in ARMS:
        g = d[d.setting == s].dropna(subset=["energy_start", "disp_mean"]).copy()
        g["energy_start10"] = 10 * g.energy_start; g["fg_start_k"] = g.fg_start / 1000
        r = smf.ols("y ~ energy_start10 + disp_mean + fg_start_k + n_steps + base100", data=g).fit(cov_type="cluster", cov_kwds={"groups": g.patient})
        X = {k: [g[k].mean()] for k in ["energy_start10", "disp_mean", "fg_start_k", "n_steps"]}
        lo = r.predict(pd.DataFrame({**X, "base100": [q10]}))[0]; hi = r.predict(pd.DataFrame({**X, "base100": [q90]}))[0]
        md.append(f"| {NAMES[s]} | {r.params['base100']:+.3f} (SE {r.bse['base100']:.3f}) | {lo:+.1f} | {hi:+.1f} |")

    # 3. top-coding
    md += ["", "## 3. Top-coding (Dice exactly 100) and bottom-coding (exactly 0)", "", "| variable | n = 100 | n = 0 | n total |", "|---|---|---|---|"]
    md.append(f"| baseline Dice, start frame | {(one.base100 >= 99.999).sum()} | {(one.base100 <= 0.001).sum()} | {len(one)} |")
    md.append(f"| baseline Dice, end frame | {(one.base_end100 >= 99.999).sum()} | {(one.base_end100 <= 0.001).sum()} | {len(one)} |")
    for s in ARMS:
        g = d[d.setting == s]
        md.append(f"| outcome Dice, end frame, {NAMES[s]} | {(g.out_dice >= 99.999).sum()} | {(g.out_dice <= 0.001).sum()} | {len(g)} |")
    md.append(f"| baseline Dice >= 95, start frame | {(one.base100 >= 95).sum()} | | |")

    # 4. formal tests across arms
    md += ["", "## 4. Differences in accuracy across arms", "",
           "Every slice receives every arm, so arms are compared within slice. (a) Stacked regression of the gain on arm dummies, patient-clustered SEs, Wald test that all arm effects are equal:", ""]
    r = smf.ols("y ~ C(setting, Treatment('bn_only'))", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.patient})
    names = [n for n in r.params.index if n != "Intercept"]
    w = r.wald_test(" = ".join(names) + " = 0", scalar=True) if len(names) > 1 else None
    md.append(f"- all arms equal to BN only: Wald F = {float(w.statistic):.2f}, p = {float(w.pvalue):.4f}" if w is not None else "")
    md += ["", "| arm vs BN only | difference in gain (Dice) | cluster SE | p |", "|---|---|---|---|"]
    for n in names:
        md.append(f"| {NAMES[n.split('[T.')[1][:-1]]} | {r.params[n]:+.2f} | {r.bse[n]:.2f} | {r.pvalues[n]:.3f} |")
    md += ["", "(b) Pairwise, same slice: mean difference, patient-clustered SE/p (OLS of the within-slice difference on a constant), and Wilcoxon signed-rank p:", "",
           "| comparison | mean diff (Dice) | cluster SE | p (clustered) | p (Wilcoxon) | n |", "|---|---|---|---|---|---|"]
    key = ["patient", "slice", "direction"]
    wide = d.pivot_table(index=key, columns="setting", values="out_dice").reset_index()
    base_end = one.set_index(key).base_end100
    wide["no_adapt"] = base_end.reindex(pd.MultiIndex.from_frame(wide[key])).values
    pairs = [("bn_only", "no_adapt"), ("energy", "no_adapt"), ("pl", "no_adapt"), ("energy_pl", "no_adapt"),
             ("energy", "bn_only"), ("energy_pl", "bn_only"), ("energy_pl", "energy"), ("pl", "bn_only"), ("energy_pl", "pl")]
    for a_, b_ in pairs:
        w2 = wide.dropna(subset=[a_, b_]).copy(); w2["diff"] = w2[a_] - w2[b_]
        rr = smf.ols("diff ~ 1", data=w2).fit(cov_type="cluster", cov_kwds={"groups": w2.patient})
        try:
            pw = stats.wilcoxon(w2[a_], w2[b_]).pvalue
        except ValueError:
            pw = float("nan")
        md.append(f"| {NAMES.get(a_, a_)} - {NAMES.get(b_, b_)} | {rr.params['Intercept']:+.2f} | {rr.bse['Intercept']:.2f} | {rr.pvalues['Intercept']:.4f} | {pw:.4f} | {len(w2)} |")
    # by direction
    md += ["", "Same, split by direction (pseudolabel arms only):", "", "| comparison | direction | mean diff | cluster SE | p |", "|---|---|---|---|---|"]
    for a_, b_ in [("pl", "bn_only"), ("energy_pl", "energy")]:
        for dr in ("ed2es", "es2ed"):
            w2 = wide[wide.direction == dr].dropna(subset=[a_, b_]).copy(); w2["diff"] = w2[a_] - w2[b_]
            rr = smf.ols("diff ~ 1", data=w2).fit(cov_type="cluster", cov_kwds={"groups": w2.patient})
            md.append(f"| {NAMES[a_]} - {NAMES[b_]} | {'contraction' if dr=='ed2es' else 'expansion'} | {rr.params['Intercept']:+.2f} | {rr.bse['Intercept']:.2f} | {rr.pvalues['Intercept']:.4f} |")

    md += ["", "## Hold-out structure", "",
           "The segmentation model was trained on ACDC (a different dataset) and never on M&Ms. The 36 patients here were held out from training the motion (flow) model,",
           "which used the other 100 M&Ms patients without labels. No parameter of any model was fit on these 36 patients; the adaptation uses only the test image itself.",
           "Hyperparameters (step size, pseudolabel weight, stride) were chosen on these same 36 patients in the ED->ES direction, so the ED->ES numbers are mildly optimistic;",
           "the ES->ED direction was not used for any choice."]
    text = "\n".join(md); print(text); open(os.path.join(out, "SUMMARY.md"), "w").write(text + "\n")
    print(f"\nwritten {out}/SUMMARY.md")


if __name__ == "__main__":
    main()
