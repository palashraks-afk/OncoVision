"""Attempt 6: Enrichment stability under threshold mislabeling.

Hypothesis: real substructure signals are invariant to GR vs fixed-threshold
binarization; size-confound signals inflate proportionally to discordance D(rho,theta).

Tests:
1. Recompute per-cell-line Fisher OR under GR and fixed theta=0.5
2. Compute D(rho, theta) per cell line from empirical viability CDF
3. Fit stability law: log(OR_fixed) - log(OR_gr) ~ beta * D * confound_score
4. Tissue-level spurious discovery rate vs mean discordance
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

GDSC = Path(r"C:\Users\Rahul\Desktop\gdsc-substructure")
sys.path.insert(0, str(GDSC))

from src import config as cfg  # noqa: E402
from src.enrich import _odds_ratio  # noqa: E402
from src.confound import molecular_properties  # noqa: E402
from src.features import featurize, drop_rare_features  # noqa: E402

THETA = 0.5
GR_NO_INHIB = 0.80


def assign_fixed(viability, theta=THETA, no_inhib_viab=0.80):
    """Three categories under fixed viability thresholds."""
    v = np.asarray(viability, dtype=float)
    out = np.full(v.shape, cfg.CAT_INHIB, dtype=object)
    out[v < theta] = cfg.CAT_DEATH
    out[v >= no_inhib_viab] = cfg.CAT_NONE
    return out


def discordance(viabilities, rho, theta=THETA):
    """D(rho, theta) = |F(theta) - F(1/rho)| on empirical viability CDF."""
    v = np.sort(np.asarray(viabilities, dtype=float))
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan
    F = np.searchsorted(v, [theta, 1.0 / rho], side="right") / len(v)
    return abs(F[0] - F[1])


def fisher_or_death(feature_col, death_mask, M):
    """Haldane-Anscombe OR for feature vs death category in one cell line."""
    n = int(feature_col.sum())
    N = int(death_mask.sum())
    if N == 0 or n == 0 or N == M:
        return np.nan
    k = int((feature_col & death_mask).sum())
    return _odds_ratio(k, n, N, M)


def main():
    gr_path = GDSC / "data" / "interim" / "gr_per_drug_cellline.csv"
    df = pd.read_csv(gr_path)
    print(f"Loaded {len(df):,} drug x cell-line rows")

    # Fixed-threshold categories on same viability_min
    df["category_fixed"] = assign_fixed(df["viability_min"].values)

    # Per cell line: discordance + death rates
    cl_stats = []
    for cl, grp in df.groupby("CELL_LINE_NAME"):
        rho = grp["day4_day1_ratio"].iloc[0]
        D = discordance(grp["viability_min"].values, rho)
        dr_gr = (grp["category"] == cfg.CAT_DEATH).mean()
        dr_fix = (grp["category_fixed"] == cfg.CAT_DEATH).mean()
        cl_stats.append({
            "cell_line": cl,
            "rho": rho,
            "D": D,
            "death_rate_gr": dr_gr,
            "death_rate_fixed": dr_fix,
            "delta_death_rate": dr_fix - dr_gr,
        })
    cl_df = pd.DataFrame(cl_stats)
    print("\n=== Discordance vs death-rate shift (cell-line level) ===")
    r1, p1 = spearmanr(cl_df["D"], cl_df["delta_death_rate"])
    print(f"Spearman(D, delta_death_rate): rho={r1:.4f}, p={p1:.2e}")
    # Predict delta from sign structure: slow lines under-call, fast over-call
    cl_df["predicted_sign"] = np.sign(THETA - 1.0 / cl_df["rho"])
    actual_sign = np.sign(cl_df["delta_death_rate"])
    sign_agree = (cl_df["predicted_sign"] == actual_sign).mean()
    print(f"Sign agreement (theta vs 1/rho): {sign_agree:.1%}")

    # Linear law: delta_death_rate ~ D  (no free parameters if slope=1 under uniform F)
    slope, intercept = np.polyfit(cl_df["D"], cl_df["delta_death_rate"], 1)
    ss_res = ((cl_df["delta_death_rate"] - (slope * cl_df["D"] + intercept)) ** 2).sum()
    ss_tot = ((cl_df["delta_death_rate"] - cl_df["delta_death_rate"].mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot
    print(f"delta_death_rate ~ D: slope={slope:.4f}, intercept={intercept:.4f}, R2={r2:.4f}")

    # Load features
    smiles_path = GDSC / "data" / "interim" / "resolved_smiles.csv"
    resolved = pd.read_csv(smiles_path)
    props = molecular_properties(resolved)
    features, _, _ = featurize(resolved)
    features = drop_rare_features(features, cfg.MIN_FEATURE_PREVALENCE)
    feat_names = [c for c in features.columns if c not in ("drug_id", "drug_name")]
    feat_by_drug = features.set_index("drug_id")

    # Focus features from FINDINGS
    focus = [
        "MACCS_140", "MACCS_157", "fr_phenol", "fr_Ar_OH",
        "MACCS_146", "fr_Al_OH", "fr_ester",
    ]
    focus = [f for f in focus if f in feat_names]

    # Per cell line x feature: OR under GR vs fixed
    rows = []
    for cl, grp in df.groupby("CELL_LINE_NAME"):
        grp = grp.drop_duplicates("DRUG_ID")
        grp = grp[grp["DRUG_ID"].isin(feat_by_drug.index)]
        M = len(grp)
        if M < cfg.MIN_DRUGS_PER_CELL_LINE:
            continue
        D = cl_df.loc[cl_df["cell_line"] == cl, "D"].iloc[0]
        rho = cl_df.loc[cl_df["cell_line"] == cl, "rho"].iloc[0]
        X = feat_by_drug.loc[grp["DRUG_ID"]]
        death_gr = (grp["category"] == cfg.CAT_DEATH).to_numpy()
        death_fix = (grp["category_fixed"] == cfg.CAT_DEATH).to_numpy()
        for f in focus:
            col = X[f].to_numpy(dtype=bool)
            or_gr = fisher_or_death(col, death_gr, M)
            or_fix = fisher_or_death(col, death_fix, M)
            if np.isfinite(or_gr) and np.isfinite(or_fix) and or_gr > 0 and or_fix > 0:
                rows.append({
                    "cell_line": cl,
                    "feature": f,
                    "rho": rho,
                    "D": D,
                    "log_or_gr": np.log(or_gr),
                    "log_or_fixed": np.log(or_fix),
                    "log_or_delta": np.log(or_fix) - np.log(or_gr),
                })

    or_df = pd.DataFrame(rows)
    print(f"\n=== OR stability: {len(or_df):,} cell-line x feature points ===")

    for f in focus:
        sub = or_df[or_df["feature"] == f]
        if len(sub) < 20:
            continue
        r_d, _ = spearmanr(sub["D"], sub["log_or_delta"])
        print(f"  {f:20s}: Spearman(D, log OR delta) = {r_d:+.3f}, median|delta|={sub['log_or_delta'].abs().median():.3f}")

    # Confound score: correlation of feature with heavy_atoms across drugs
    merged = features.merge(props, on="drug_id")
    confound_scores = {}
    for f in focus:
        if f in merged.columns:
            r, _ = spearmanr(merged[f], merged["heavy_atoms"])
            confound_scores[f] = r

    or_df["confound_r"] = or_df["feature"].map(confound_scores)
    or_df["interaction"] = or_df["D"] * or_df["confound_r"]

    # Two-parameter law: log_or_delta ~ confound_r * D
    Xmat = or_df[["interaction"]].to_numpy()
    y = or_df["log_or_delta"].to_numpy()
    beta = np.linalg.lstsq(Xmat, y, rcond=None)[0][0]
    pred = beta * or_df["interaction"]
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2_law = 1 - ss_res / ss_tot
    print(f"\n=== Candidate law: log(OR_fixed/OR_gr) = beta * confound_r * D ===")
    print(f"beta = {beta:.4f}, R2 = {r2_law:.4f}")

    # Leave-one-feature-out validation
    print("\nLeave-one-feature-out R2:")
    for f in focus:
        sub = or_df[or_df["feature"] != f]
        b = np.linalg.lstsq(sub[["interaction"]].to_numpy(), sub["log_or_delta"].to_numpy(), rcond=None)[0][0]
        p = b * sub["interaction"]
        r2_loo = 1 - ((sub["log_or_delta"] - p) ** 2).sum() / ((sub["log_or_delta"] - sub["log_or_delta"].mean()) ** 2).sum()
        print(f"  exclude {f:20s}: beta={b:.4f}, R2={r2_loo:.4f}")

    # Phenol stability check
    phenol = or_df[or_df["feature"] == "fr_phenol"]
    print(f"\nPhenol: median |log OR delta| = {phenol['log_or_delta'].abs().median():.4f}")
    print(f"Phenol: confound_r = {confound_scores.get('fr_phenol', np.nan):.3f}")

    # Sign-flip cell lines at rho = 1/theta
    print(f"\nSign-flip rho = 1/theta = {1/THETA:.1f}")
    near = cl_df[np.abs(cl_df["rho"] - 1 / THETA) < 0.15]
    print(f"Cell lines with rho within 0.15 of 2.0: {len(near)}, median D = {near['D'].median():.4f}")


if __name__ == "__main__":
    main()
