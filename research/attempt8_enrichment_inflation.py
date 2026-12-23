"""Attempt 8: Uniform-CDF approximation to discordance + enrichment inflation.

Test whether D(rho,theta) ~ |theta - 1/rho| (uniform viability) or needs empirical F.
Then test enrichment cell-line-count inflation under fixed vs GR.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

GDSC = Path(r"C:\Users\Rahul\Desktop\gdsc-substructure")
sys.path.insert(0, str(GDSC))

from src import config as cfg
from src.enrich import enrich_all_cell_lines
from src.features import featurize, drop_rare_features
from src.confound import molecular_properties

THETA = 0.5
GR_PATH = GDSC / "data" / "interim" / "gr_per_drug_cellline.csv"


def main():
    df = pd.read_csv(GR_PATH)
    df["category_fixed"] = np.where(
        df["viability_min"] < THETA, cfg.CAT_DEATH,
        np.where(df["viability_min"] >= 0.80, cfg.CAT_NONE, cfg.CAT_INHIB))

    # Discordance: empirical vs uniform approximation
    rows = []
    for cl, grp in df.groupby("CELL_LINE_NAME"):
        rho = grp["day4_day1_ratio"].iloc[0]
        v = np.sort(grp["viability_min"].to_numpy(float))
        n = len(v)
        F_theta = np.searchsorted(v, THETA, side="right") / n
        F_ir = np.searchsorted(v, 1.0 / rho, side="right") / n
        D_emp = abs(F_theta - F_ir)
        D_uniform = abs(THETA - min(1.0, 1.0 / rho))
        rows.append({"cell_line": cl, "rho": rho, "D_emp": D_emp, "D_uniform": D_uniform})
    cl = pd.DataFrame(rows)

    r, p = spearmanr(cl["D_emp"], cl["D_uniform"])
    mae = (cl["D_emp"] - cl["D_uniform"]).abs().mean()
    print("=== Uniform approximation D ~ |theta - 1/rho| ===")
    print(f"Spearman: {r:.4f}, MAE: {mae:.4f}")
    print(f"R2 linear fit: {1 - ((cl['D_emp']-cl['D_uniform'])**2).sum()/((cl['D_emp']-cl['D_emp'].mean())**2).sum():.4f}")

    # Enrichment under GR vs fixed - compare cell_lines_significant
    responses_gr = df.rename(columns={
        "DRUG_ID": "DRUG_ID", "CELL_LINE_NAME": "CELL_LINE_NAME",
        "DRUG_NAME": "DRUG_NAME", "category": "category",
    })[["DRUG_ID", "DRUG_NAME", "CELL_LINE_NAME", "category"]]

    responses_fix = responses_gr.copy()
    responses_fix["category"] = df["category_fixed"].values

    resolved = pd.read_csv(GDSC / "data" / "interim" / "resolved_smiles.csv")
    features, _, _ = featurize(resolved)
    features = drop_rare_features(features, cfg.MIN_FEATURE_PREVALENCE)

    print("\nRunning enrichment GR ...")
    enr_gr = enrich_all_cell_lines(responses_gr, features)
    meta_gr = enr_gr.groupby(["feature", "category"]).agg(
        sig_gr=("significant", "sum"),
        tested=("cell_line", "nunique"),
    ).reset_index()

    print("Running enrichment fixed ...")
    enr_fix = enrich_all_cell_lines(responses_fix, features)
    meta_fix = enr_fix.groupby(["feature", "category"]).agg(
        sig_fix=("significant", "sum"),
        tested=("cell_line", "nunique"),
    ).reset_index()

    cmp = meta_gr.merge(meta_fix, on=["feature", "category"])
    cmp = cmp[cmp["category"] == cfg.CAT_DEATH]
    cmp["delta_sig"] = cmp["sig_fix"] - cmp["sig_gr"]

    # Feature confound scores
    props = molecular_properties(resolved)
    feat_names = [c for c in features.columns if c not in ("drug_id", "drug_name")]
    merged = features.merge(props, on="drug_id")
    confound = {}
    for f in feat_names:
        if f in merged.columns:
            confound[f] = merged[[f, "heavy_atoms", "TPSA"]].corr().loc[f, "heavy_atoms"]

    cmp["heavy_r"] = cmp["feature"].map(confound)
    mean_D = cl["D_emp"].mean()
    cmp["predicted_delta"] = cmp["heavy_r"] * mean_D * 100  # scale-free guess

    r2, _ = spearmanr(cmp["heavy_r"].dropna(), cmp["delta_sig"].dropna())
    print(f"\n=== Death-category enrichment: delta significant cell lines (fixed - GR) ===")
    print(f"Spearman(heavy_atom_corr, delta_sig): {r2:.4f}")
    print(cmp.nlargest(10, "delta_sig")[["feature", "sig_gr", "sig_fix", "delta_sig", "heavy_r"]].to_string(index=False))
    print(cmp.nsmallest(10, "delta_sig")[["feature", "sig_gr", "sig_fix", "delta_sig", "heavy_r"]].to_string(index=False))

    phenol = cmp[cmp["feature"] == "fr_phenol"]
    if not phenol.empty:
        print(f"\nPhenol: sig_gr={phenol['sig_gr'].iloc[0]}, sig_fix={phenol['sig_fix'].iloc[0]}, delta={phenol['delta_sig'].iloc[0]}")


if __name__ == "__main__":
    main()
