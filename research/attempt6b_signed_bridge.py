"""Attempt 6b: Signed discordance bridge law.

Hypothesis (zero free parameters):
  delta_death_rate(cell_line) = F(theta) - F(1/rho)
where F is the empirical CDF of min-viability across drugs in that cell line.

This is stronger than |F(theta)-F(1/rho)| = D used for flip rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

GR_PATH = r"C:\Users\Rahul\Desktop\gdsc-substructure\data\interim\gr_per_drug_cellline.csv"
THETA = 0.5

df = pd.read_csv(GR_PATH)
df["death_gr"] = (df["category"] == "net_cell_death").astype(int)
df["death_fixed"] = (df["viability_min"] < THETA).astype(int)

rows = []
for cl, grp in df.groupby("CELL_LINE_NAME"):
    rho = grp["day4_day1_ratio"].iloc[0]
    v = np.sort(grp["viability_min"].to_numpy(dtype=float))
    v = v[np.isfinite(v)]
    if len(v) == 0:
        continue
    n = len(v)
    F_theta = np.searchsorted(v, THETA, side="right") / n
    F_inv_rho = np.searchsorted(v, 1.0 / rho, side="right") / n
    signed = F_theta - F_inv_rho
    abs_d = abs(signed)
    dr_gr = grp["death_gr"].mean()
    dr_fix = grp["death_fixed"].mean()
    flip_rate = (grp["death_gr"] != grp["death_fixed"]).mean()
    rows.append({
        "cell_line": cl,
        "rho": rho,
        "F_theta": F_theta,
        "F_inv_rho": F_inv_rho,
        "signed_discordance": signed,
        "D": abs_d,
        "death_rate_gr": dr_gr,
        "death_rate_fixed": dr_fix,
        "delta_death_rate": dr_fix - dr_gr,
        "flip_rate": flip_rate,
    })

cl = pd.DataFrame(rows)

print("=== Signed bridge law: delta_death_rate = F(theta) - F(1/rho) ===")
residual = cl["delta_death_rate"] - cl["signed_discordance"]
print(f"Max |residual|: {residual.abs().max():.2e}")
print(f"MAE: {residual.abs().mean():.2e}")
print(f"R2 (predicted vs observed): {1 - (residual**2).sum() / ((cl['delta_death_rate']-cl['delta_death_rate'].mean())**2).sum():.6f}")

print("\n=== Identity check: death_rate_gr should equal F(1/rho) ===")
res_gr = cl["death_rate_gr"] - cl["F_inv_rho"]
print(f"Max |residual|: {res_gr.abs().max():.2e}")

print("\n=== Identity check: death_rate_fixed should equal F(theta) ===")
res_fix = cl["death_rate_fixed"] - cl["F_theta"]
print(f"Max |residual|: {res_fix.abs().max():.2e}")

print("\n=== Flip rate vs D = |signed| ===")
r, p = spearmanr(cl["D"], cl["flip_rate"])
slope, intercept = np.polyfit(cl["D"], cl["flip_rate"], 1)
pred = slope * cl["D"] + intercept
ss_res = ((cl["flip_rate"] - pred)**2).sum()
ss_tot = ((cl["flip_rate"] - cl["flip_rate"].mean())**2).sum()
print(f"Spearman: {r:.4f}, p={p:.2e}")
print(f"Linear: slope={slope:.4f}, intercept={intercept:.4f}, R2={1-ss_res/ss_tot:.4f}")

# Exact flip rate formula: fraction where label differs
# = F(max(theta,1/rho)) - F(min(theta,1/rho)) only if boundaries partition?
# Actually flip when (v<theta) != (v<1/rho), i.e. v in (min, max) interval
# flip_rate = |F(max) - F(min)| = D when using same F
print(f"\nFlip rate identity max|flip - D|: {(cl['flip_rate']-cl['D']).abs().max():.2e}")

print("\n=== Tissue-level: spurious drug-tissue death rate bias ===")
# Load tissue mapping
models = pd.read_csv(r"C:\Users\Rahul\Desktop\gdsc-substructure\data\raw\model_list_latest.csv")
tissue_map = models.set_index("model_name")["tissue"].to_dict()
cl["tissue"] = cl["cell_line"].map(tissue_map)

# Per tissue mean signed discordance vs mean delta death rate
tissue = cl.groupby("tissue").agg(
    mean_signed=("signed_discordance", "mean"),
    mean_delta=("delta_death_rate", "mean"),
    mean_D=("D", "mean"),
    n_lines=("cell_line", "count"),
).reset_index()
tissue = tissue[tissue["n_lines"] >= 5]
r2, p2 = spearmanr(tissue["mean_signed"], tissue["mean_delta"])
print(f"Tissue mean signed vs mean delta: Spearman={r2:.4f}, n={len(tissue)}")

# Cross-tissue contrast: does tissue A vs B death-rate difference inflate under fixed?
print("\n=== Drug-tissue spurious inflation estimate ===")
# Join drug level data
df2 = df.copy()
df2["tissue"] = df2["CELL_LINE_NAME"].map(tissue_map)
df2 = df2.dropna(subset=["tissue"])

# For each drug x tissue: death rate under GR vs fixed
dt = df2.groupby(["DRUG_ID", "tissue"]).agg(
    dr_gr=("death_gr", "mean"),
    dr_fix=("death_fixed", "mean"),
    n=("death_gr", "count"),
).reset_index()
dt = dt[dt["n"] >= 5]

# Tissue mean rho discordance
tissue_disc = cl.groupby("tissue")["signed_discordance"].mean().to_dict()
dt["tissue_signed"] = dt["tissue"].map(tissue_disc)

# Spurious inflation for drug-tissue pair ~ tissue signed discordance (zero param?)
r3, _ = spearmanr(dt["tissue_signed"], dt["dr_fix"] - dt["dr_gr"])
print(f"Drug-tissue delta death rate vs tissue mean signed: Spearman={r3:.4f}, n={len(dt)}")

# Compare top vs bottom tissue by signed discordance
top = dt[dt["tissue_signed"] > dt["tissue_signed"].quantile(0.75)]
bot = dt[dt["tissue_signed"] < dt["tissue_signed"].quantile(0.25)]
print(f"Top-quartile tissue mean delta DR: {top['dr_fix'].sub(top['dr_gr']).mean():.4f}")
print(f"Bot-quartile tissue mean delta DR: {bot['dr_fix'].sub(bot['dr_gr']).mean():.4f}")
