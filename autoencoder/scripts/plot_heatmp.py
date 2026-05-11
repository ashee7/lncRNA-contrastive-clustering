#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def read_tsv(p, group):
    df = pd.read_csv(p, sep="\t")
    df["cluster"] = df["cluster"].astype(int)
    df["log2_enrichment"] = pd.to_numeric(df["log2_enrichment"])
    df["group"] = group
    return df[["cluster", "feature", "log2_enrichment", "group"]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nucleus_tsv", required=True, type=Path)
    ap.add_argument("--cytosol_tsv", required=True, type=Path)
    ap.add_argument("--out", default="heatmap_log2_enrichment_nucleus_vs_cytosol.png")
    args = ap.parse_args()

    # Load
    nuc = read_tsv(args.nucleus_tsv, "nucleus")
    cyt = read_tsv(args.cytosol_tsv, "cytosol")
    df = pd.concat([nuc, cyt], ignore_index=True)

    # Pivot: rows = feature, columns = cluster
    mat = df.pivot_table(
        index="feature",
        columns="cluster",
        values="log2_enrichment",
        aggfunc="max"
    ).fillna(0.0)

    # ---- column ordering ----
    nuc_clusters = sorted(nuc["cluster"].unique())
    cyt_clusters = sorted(cyt["cluster"].unique())

    # sort within each group by mean enrichment
    nuc_order = mat[nuc_clusters].mean(axis=0).sort_values(ascending=False).index.tolist()
    cyt_order = mat[cyt_clusters].mean(axis=0).sort_values(ascending=False).index.tolist()

    col_order = nuc_order + cyt_order
    mat = mat[col_order]

    # sort rows by max enrichment
    mat = mat.loc[mat.max(axis=1).sort_values(ascending=False).index]

    # ---- plot ----
    plt.figure(figsize=(12, 8))
    im = plt.imshow(mat.values, aspect="auto")

    # y labels
    plt.yticks(np.arange(len(mat.index)), mat.index, fontsize=7)

    # x labels with group prefix
    xlabels = [f"N:{c}" if c in nuc_clusters else f"C:{c}" for c in mat.columns]
    plt.xticks(
        np.arange(len(mat.columns)),
        xlabels,
        rotation=45,
        ha="right",
        fontsize=8
    )

    # separator line
    if nuc_order:
        plt.axvline(len(nuc_order) - 0.5, linewidth=1.5, color="black")

    plt.colorbar(im, label="log2 fold enrichment")
    plt.title("Log2 enrichment heatmap: nucleus vs cytoplasm")

    plt.tight_layout()
    plt.savefig(args.out, dpi=300)
    plt.close()

    print(f"[OK] saved {args.out}")

if __name__ == "__main__":
    main()
