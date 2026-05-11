#!/usr/bin/env python3
'''
python 01_cluster_rbp_loc_correlation.py \
  --cluster_loc_tsv cluster_loc_fractions.tsv \
  --cluster_rbp_tsv cluster_rbp_presence_fractions.tsv \
  --outdir out/day1_corr \
  --method both
'''
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    q = p * n / ranks
    q_sorted = q[order]
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q_sorted, 0, 1)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster_loc_tsv", required=True, type=Path)
    ap.add_argument("--cluster_rbp_tsv", required=True, type=Path)
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--method", choices=["spearman","pearson","both"], default="both")
    ap.add_argument("--min_var", type=float, default=1e-8, help="drop columns w/ variance < min_var")
    ap.add_argument("--max_rbps", type=int, default=200, help="plot top-N RBPs by absolute corr")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    loc = pd.read_csv(args.cluster_loc_tsv, sep="\t")
    rbp = pd.read_csv(args.cluster_rbp_tsv, sep="\t")

    # Ensure cluster column exists
    if "cluster" not in loc.columns:
        raise ValueError("cluster_loc_tsv must have a 'cluster' column")
    if "cluster" not in rbp.columns:
        raise ValueError("cluster_rbp_tsv must have a 'cluster' column")

    loc = loc.set_index("cluster")
    rbp = rbp.set_index("cluster")

    # Align clusters
    common = loc.index.intersection(rbp.index)
    loc = loc.loc[common]
    rbp = rbp.loc[common]

    # Drop near-constant columns
    loc = loc.loc[:, loc.var(axis=0) >= args.min_var]
    rbp = rbp.loc[:, rbp.var(axis=0) >= args.min_var]

    rows = []
    for loc_col in loc.columns:
        y = loc[loc_col].values
        for rbp_col in rbp.columns:
            x = rbp[rbp_col].values

            if args.method in ("pearson","both"):
                r_p, p_p = pearsonr(x, y)
            else:
                r_p, p_p = np.nan, np.nan

            if args.method in ("spearman","both"):
                r_s, p_s = spearmanr(x, y)
            else:
                r_s, p_s = np.nan, np.nan

            rows.append((loc_col, rbp_col, r_p, p_p, r_s, p_s))

    out = pd.DataFrame(rows, columns=["localization","rbp","pearson_r","pearson_p","spearman_r","spearman_p"])

    # FDR separately per method
    if args.method in ("pearson","both"):
        out["pearson_q"] = bh_fdr(out["pearson_p"].values)
    if args.method in ("spearman","both"):
        out["spearman_q"] = bh_fdr(out["spearman_p"].values)

    out_path = args.outdir / "rbp_loc_corr.tsv"
    out.to_csv(out_path, sep="\t", index=False)
    print(f"[OK] wrote {out_path} (rows={len(out)})")

    # Heatmap for Spearman by default (more robust)
    corr_col = "spearman_r" if args.method in ("spearman","both") else "pearson_r"
    pivot = out.pivot(index="rbp", columns="localization", values=corr_col)

    # Pick top RBPs by max abs corr (for readable heatmap)
    top = pivot.abs().max(axis=1).sort_values(ascending=False).head(args.max_rbps).index
    pivot_top = pivot.loc[top]

    plt.figure()
    plt.imshow(pivot_top.values, aspect="auto")
    plt.yticks(np.arange(len(pivot_top.index)), pivot_top.index, fontsize=6)
    plt.xticks(np.arange(len(pivot_top.columns)), pivot_top.columns, rotation=45, ha="right")
    plt.colorbar(label=corr_col)
    plt.title(f"Cluster-level RBP vs Localization correlation ({corr_col})")
    plt.tight_layout()
    hm_path = args.outdir / f"heatmap_{corr_col}.png"
    plt.savefig(hm_path, dpi=300)
    plt.close()
    print(f"[OK] saved {hm_path}")

    # Histograms per localization
    for loc_col in loc.columns:
        sub = out[out["localization"] == loc_col][corr_col].dropna().values
        plt.figure()
        plt.hist(sub, bins=50)
        plt.title(f"{corr_col} distribution: {loc_col}")
        plt.xlabel(corr_col)
        plt.ylabel("count")
        plt.tight_layout()
        p = args.outdir / f"hist_{corr_col}_{loc_col}.png"
        plt.savefig(p, dpi=300)
        plt.close()

if __name__ == "__main__":
    main()
