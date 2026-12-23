"""Attempt 7: Tissue-level spurious discovery law.

From Attempt 5f: ~31% of rate-matched fixed-threshold drug-tissue associations
are artifacts. Test whether this fraction is predictable from tissue discordance
geometry with no free parameters.

Candidate laws:
  A) spurious_rate(tissue_pair) ~ |mean_signed(t1) - mean_signed(t2)|
  B) spurious fraction ~ mean D across cohort
  C) Jaccard(GR, fixed) ~ 1 - mean D
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr

GR_PATH = r"C:\Users\Rahul\Desktop\gdsc-substructure\data\interim\gr_per_drug_cellline.csv"
MODELS = r"C:\Users\Rahul\Desktop\gdsc-substructure\data\raw\model_list_latest.csv"
THETA = 0.5
FDR = 0.05


def signed_discordance(viabilities, rho, theta=THETA):
    v = np.sort(np.asarray(viabilities, dtype=float))
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan
    n = len(v)
    F_theta = np.searchsorted(v, theta, side="right") / n
    F_inv_rho = np.searchsorted(v, 1.0 / rho, side="right") / n
    return F_theta - F_inv_rho


def main():
    df = pd.read_csv(GR_PATH)
    models = pd.read_csv(MODELS)
    tissue_map = models.set_index("model_name")["tissue"].to_dict()
    df["tissue"] = df["CELL_LINE_NAME"].map(tissue_map)
    df = df.dropna(subset=["tissue"])

    df["death_gr"] = (df["category"] == "net_cell_death").astype(int)
    df["death_fixed"] = (df["viability_min"] < THETA).astype(int)

    # Cell-line discordance stats
    cl_rows = []
    for cl, grp in df.groupby("CELL_LINE_NAME"):
        rho = grp["day4_day1_ratio"].iloc[0]
        tissue = grp["tissue"].iloc[0]
        S = signed_discordance(grp["viability_min"].values, rho)
        D = abs(S)
        cl_rows.append({"cell_line": cl, "tissue": tissue, "rho": rho, "S": S, "D": D})
    cl = pd.DataFrame(cl_rows)

    tissue_stats = cl.groupby("tissue").agg(
        mean_S=("S", "mean"),
        mean_D=("D", "mean"),
        n=("cell_line", "count"),
    ).reset_index()
    tissue_stats = tissue_stats[tissue_stats["n"] >= 5]
    print("=== Tissue discordance (theta=0.5) ===")
    print(tissue_stats.sort_values("mean_D", ascending=False).head(10).to_string(index=False))

    # Drug x tissue death rates
    dt = df.groupby(["DRUG_ID", "tissue"]).agg(
        dr_gr=("death_gr", "mean"),
        dr_fix=("death_fixed", "mean"),
        n=("death_gr", "count"),
    ).reset_index()
    dt = dt[dt["n"] >= 5]

    # Rate-match fixed threshold: target GR death rate 27%
    target = df["death_gr"].mean()
    print(f"\nGR death rate (global): {target:.3f}")

    # For each drug, tissue association: Fisher on cell lines grouped by tissue
    # Simplified 5f: compare top vs bottom tissue sensitivity per drug
    discoveries_gr = []
    discoveries_fix = []

    tissues = tissue_stats["tissue"].tolist()
    mean_S = tissue_stats.set_index("tissue")["mean_S"].to_dict()
    mean_D = tissue_stats.set_index("tissue")["mean_D"].to_dict()

    for drug_id, grp in df.groupby("DRUG_ID"):
        sub = grp.groupby("tissue").agg(
            dr_gr=("death_gr", "mean"),
            dr_fix=("death_fixed", "mean"),
            n=("death_gr", "count"),
        ).reset_index()
        sub = sub[sub["n"] >= 5]
        if len(sub) < 2:
            continue

        # Tissue with highest vs lowest GR death rate
        top_t = sub.loc[sub["dr_gr"].idxmax(), "tissue"]
        bot_t = sub.loc[sub["dr_gr"].idxmin(), "tissue"]
        if top_t == bot_t:
            continue

        # 2x2: drug sensitive in tissue (death rate above median) 
        med_gr = sub["dr_gr"].median()
        sub["sens_gr"] = sub["dr_gr"] > med_gr
        sub["sens_fix"] = sub["dr_fix"] > med_gr  # rate-matched reference

        # Drug-tissue association: is top tissue more sensitive?
        a = int((sub["tissue"] == top_t).any())
        # Use per-cell-line Fisher for drug x tissue (like 5f)
        for tissue in sub["tissue"].unique():
            t_lines = grp[grp["tissue"] == tissue]
            o_lines = grp[grp["tissue"] != tissue]
            if len(t_lines) < 5 or len(o_lines) < 5:
                continue
            # 2x2 at cell-line level: tissue vs other, dead vs not
            a = int(t_lines["death_gr"].sum())
            b = len(t_lines) - a
            c = int(o_lines["death_gr"].sum())
            d = len(o_lines) - c
            if min(a, b, c, d) == 0:
                continue
            _, p_gr = fisher_exact([[a, b], [c, d]], alternative="two-sided")
            a2 = int(t_lines["death_fixed"].sum())
            b2 = len(t_lines) - a2
            c2 = int(o_lines["death_fixed"].sum())
            d2 = len(o_lines) - a2
            _, p_fix = fisher_exact([[a2, b2], [c2, d2]], alternative="two-sided")
            discoveries_gr.append({"drug_id": drug_id, "tissue": tissue, "p": p_gr,
                                   "tissue_mean_S": mean_S.get(tissue, 0),
                                   "tissue_mean_D": mean_D.get(tissue, 0)})
            discoveries_fix.append({"drug_id": drug_id, "tissue": tissue, "p": p_fix,
                                    "tissue_mean_S": mean_S.get(tissue, 0),
                                    "tissue_mean_D": mean_D.get(tissue, 0)})

    gr_d = pd.DataFrame(discoveries_gr)
    fix_d = pd.DataFrame(discoveries_fix)
    merged = gr_d.merge(fix_d, on=["drug_id", "tissue"], suffixes=("_gr", "_fix"))

    # BH-FDR per set
    from statsmodels.stats.multitest import multipletests
    _, q_gr, _, _ = multipletests(merged["p_gr"], alpha=FDR, method="fdr_bh")
    _, q_fix, _, _ = multipletests(merged["p_fix"], alpha=FDR, method="fdr_bh")
    merged["sig_gr"] = q_gr < FDR
    merged["sig_fix"] = q_fix < FDR

    gr_set = set(merged[merged["sig_gr"]].apply(lambda r: (r["drug_id"], r["tissue"]), axis=1))
    fix_set = set(merged[merged["sig_fix"]].apply(lambda r: (r["drug_id"], r["tissue"]), axis=1))
    fp = fix_set - gr_set
    missed = gr_set - fix_set
    both = gr_set & fix_set

    print(f"\n=== Drug-tissue discoveries (FDR={FDR}) ===")
    print(f"GR discoveries: {len(gr_set)}")
    print(f"Fixed discoveries: {len(fix_set)}")
    print(f"False positives (fixed only): {len(fp)} ({100*len(fp)/max(len(fix_set),1):.1f}%)")
    print(f"Missed (GR only): {len(missed)}")
    print(f"Jaccard: {len(both)/len(gr_set|fix_set):.3f}")

    # Candidate law: FP rate vs mean D
    print(f"\nMean D across cell lines: {cl['D'].mean():.4f}")
    print(f"FP fraction: {len(fp)/len(fix_set):.4f}")

    # Per-discovery: is FP associated with tissue mean D?
    merged["is_fp"] = merged.apply(
        lambda r: (r["drug_id"], r["tissue"]) in fp, axis=1)
    merged["is_gr"] = merged.apply(
        lambda r: (r["drug_id"], r["tissue"]) in gr_set, axis=1)

    sig_fix = merged[merged["sig_fix"]]
    r_d, p_d = spearmanr(sig_fix["tissue_mean_D_fix"], sig_fix["is_fp"].astype(int))
    print(f"Spearman(tissue_mean_D, is_false_positive | sig_fix): {r_d:.3f}, p={p_d:.3e}")

    # Law: predicted spurious association when |S_tissue| is large
    sig_fix["abs_S"] = sig_fix["tissue_mean_S_fix"].abs()
    r_s, p_s = spearmanr(sig_fix["abs_S"], sig_fix["is_fp"].astype(int))
    print(f"Spearman(|tissue_mean_S|, is_fp): {r_s:.3f}, p={p_s:.3e}")

    # Zero-parameter: FP probability ~ |S|/(2) ?
    pred_fp_rate = sig_fix["abs_S"].mean()
    actual_fp_rate = sig_fix["is_fp"].mean()
    print(f"Mean |S| among sig_fix: {pred_fp_rate:.4f}")
    print(f"Actual FP rate among sig_fix: {actual_fp_rate:.4f}")

    # Cross-tissue contrast law
    # For each FP discovery, compare |S_tissue - S_other|
    fp_rows = merged[merged["is_fp"]]
    print(f"\nFP discoveries: {len(fp_rows)}")
    if len(fp_rows) > 0:
        print(f"  median |S| of FP tissue: {fp_rows['tissue_mean_S_fix'].abs().median():.4f}")
    true_rows = merged[merged["is_gr"] & merged["sig_fix"]]
    if len(true_rows) > 0:
        print(f"  median |S| of replicated tissue: {true_rows['tissue_mean_S_fix'].abs().median():.4f}")


if __name__ == "__main__":
    main()
