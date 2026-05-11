#!/usr/bin/env python3
"""
Compute pairwise cosine similarity between embeddings and plot clustermap.
Usage:
    python cosine_clustermap.py --embedding_csv embeddings.csv --outdir out_dir/
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding_csv", required=True, help="CSV file with embeddings (first col = transcript_id)")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--remove_isoform",action='store_true')
    args = ap.parse_args()

    embedding_csv = Path(args.embedding_csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------------- Load embeddings ----------------
    print(f"Loading {embedding_csv} ...")
    df = pd.read_csv(embedding_csv, index_col=0)
    if args.remove_isoform:
        isoform_tids = pd.read_csv('/home/pi/mahajana/data/RBPs/ENCORE/autoencoder/data/K562_tids_isorem.txt',index_col = 0)
        df = df.merge(isoform_tids,left_index = True, right_index = True)
    print(f"Data shape: {df.shape}")

    # Remove any non-numeric cols (defensive)
    df = df.select_dtypes(include=[np.number])
    print(f"Numeric data shape: {df.shape}")

    # ---------------- Cosine similarity ----------------
    print("Computing cosine similarity ...")
    sim = cosine_similarity(df.values)
    sim_df = pd.DataFrame(sim, index=df.index, columns=df.index)

        # ---------------- Similarity value distribution ----------------
    print("Plotting cosine similarity distribution with percentile lines...")

    # Extract upper triangle (exclude diagonal)
    sim_vals = sim_df.values
    triu_idx = np.triu_indices_from(sim_vals, k=1)
    sim_flat = sim_vals[triu_idx]

    # Percentiles to visualize
    # pct_list = [5, 10, 25, 50, 75, 90, 95]
    pct_list = [95, 99]
    pct_vals = np.percentile(sim_flat, pct_list)

    print("Cosine similarity percentiles:")
    for p, v in zip(pct_list, pct_vals):
        print(f"  P{p:02d}: {v:.4f}")

    # Plot histogram
    plt.figure(figsize=(8, 5))
    sns.histplot(sim_flat, bins=100, kde=True)

    # Add percentile lines
    colors = sns.color_palette("tab10", len(pct_list))
    for p, v, c in zip(pct_list, pct_vals, colors):
        plt.axvline(
            v,
            linestyle="--",
            linewidth=1.5,
            color=c,
            label=f"P{p} = {v:.2f}"
        )

    plt.xlabel("Cosine similarity")
    plt.ylabel("Count")
    plt.title("Distribution of pairwise cosine similarities")
    plt.legend(fontsize=8, ncol=2)

    out_hist = outdir / "cosine_similarity_distribution.png"
    plt.tight_layout()
    plt.savefig(out_hist, dpi=300)
    plt.close()

    print(f"Saved similarity distribution plot: {out_hist}")


    # ---------------- Save results ----------------
    out_csv = outdir / "cosine_similarity_matrix.csv"
    sim_df.to_csv(out_csv)
    print(f"Saved similarity matrix: {out_csv}")

    # ---------------- Plot clustermap ----------------
    print("Plotting clustermap (without labels)...")

    masker = 0.35
    mask = sim_df < masker 
    sns.set(context="notebook", style="white")
    g = sns.clustermap(
        sim_df,
        cmap="coolwarm",
        figsize=(10, 10),
        xticklabels=False,
        yticklabels=False,
        center=0.5,
        linewidths=0,
        mask = mask
    )
    title = f"Transcript Cosine Similarity Clustermap (no labels)\nMask < {masker}"
    plt.title(title, pad=20)
    out_png = outdir / "cosine_clustermap.png"
    g.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved clustermap: {out_png}")

if __name__ == "__main__":
    main()
