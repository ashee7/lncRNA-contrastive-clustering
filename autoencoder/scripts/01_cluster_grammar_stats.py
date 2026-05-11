#!/usr/bin/env python3
# python scripts/01_cluster_grammar_stats.py --clusters_tsv contrastive_out3/clustering/affinity_propagation_out/best/detailed_cluster_labels.tsv --cluster_loc_tsv analyse/cluster_localization_fraction.tsv --labels_tsv data/labels/localization/K562_tids_loc_labeled.txt --dist 25  --outdir 01_motif-loc_dependence/stats --pair_features_csv 01_motif-loc_dependence/pair_features.csv
"""
cluster_grammar_stats_v2.py

Cluster-based (NO new model training) motif-grammar analysis using:
- transcript -> cluster mapping (with gene_id included)
- cluster localization fractions (cluster -> localization fraction columns)
- transcript-level pair-distance features (A|B@<=D), built from peaks/motifs

What it does:
1) Filters to clusters with >= MIN_UNIQUE_GENES unique gene_ids
2) Computes gene-weighted cluster pair fractions (isoform control)
3) Pearson correlation across clusters: pair_frac vs loc_frac (per localization column)
4) Nucleus-high vs low enrichment (rank-sum) for pair features
5) "Mechanistic" distance dependence proxy: within a broader distance (e.g., <=100),
   does being "close" (<=50) associate more with nucleus-containing transcripts than "far-only"?
6) Generates summary files + plots so you don't have to read giant TSVs.

Inputs:
- --clusters_tsv: transcript_id, cluster, gene_id, ... (your updated file)
- --cluster_loc_tsv: cluster + localization fraction columns (must include 'cluster' and ideally 'nucleus')
- --pair_features_csv: index=transcript_id, columns like RBP1|RBP2@<=50 with integer counts
- --labels_tsv: transcript_id<TAB>label (strings like cytosol_nucleus, nucleus, etc.)

Outputs (in outdir):
- summary_top_pairs_by_localization_nucleus.tsv (Top K pairs correlated with nucleus)
- summary_top_pairs_per_cluster.tsv (Top N enriched pairs per cluster; compact)
- pearson_pair_vs_loc.tsv (full results)
- nucleus_high_enrichment.tsv (compact + full)
- mechanistic_close_vs_far.tsv (compact; distance dependence proxy)
- plots:
    heatmap_top_pairs_vs_localizations.png
    bar_top_pairs_nucleus.png
    hist_pearson_nucleus.png
    bar_top_pairs_per_cluster_counts.png (optional overview)

Notes:
- Gene-weighted cluster fractions control for isoform inflation: within a cluster,
  each gene contributes total weight 1 regardless of isoform count.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, ranksums, fisher_exact

# ------------------ stats helpers ------------------
def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    q = p * n / ranks
    q_sorted = q[order]
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q_sorted, 0, 1)
    return out

def gene_weighted_mean_binary(feat_bin: pd.DataFrame, gene_ids: pd.Series) -> np.ndarray:
    """
    feat_bin: DataFrame (rows=transcripts in a cluster, cols=features), values 0/1
    gene_ids: Series aligned to feat_bin.index with gene_id values
    Returns: numpy array of weighted means per column.
    """
    tmp = feat_bin.copy()
    tmp["gene_id"] = gene_ids.reindex(tmp.index)
    tmp = tmp.dropna(subset=["gene_id"])
    if len(tmp) == 0:
        return np.zeros(feat_bin.shape[1], dtype=float)

    # within cluster, weight each isoform as 1/(isoforms per gene) so each gene sums to 1
    counts = tmp.groupby("gene_id").size().to_dict()
    w = tmp["gene_id"].map(lambda g: 1.0 / counts[g]).astype(float).values
    W = float(w.sum()) if float(w.sum()) > 0 else 1.0
    X = tmp.drop(columns=["gene_id"]).values.astype(float)
    return (w[:, None] * X).sum(axis=0) / W

def safe_pearson(x: np.ndarray, y: np.ndarray):
    # pearsonr errors if constant
    if np.allclose(np.var(x), 0) or np.allclose(np.var(y), 0):
        return np.nan, 1.0
    return pearsonr(x, y)

# ------------------ main ------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters_tsv", required=True, type=Path,
                    help="Updated mapping file with columns: transcript_id, cluster, gene_id (and others ok)")
    ap.add_argument("--cluster_loc_tsv", required=True, type=Path,
                    help="Cluster localization fractions TSV with column 'cluster'")
    ap.add_argument("--pair_features_csv", required=True, type=Path,
                    help="CSV with index=transcript_id, columns like A|B@<=50 (counts)")
    ap.add_argument("--labels_tsv", required=True, type=Path,
                    help="TSV with transcript_id<TAB>label (strings like cytosol_nucleus)")
    ap.add_argument("--outdir", required=True, type=Path)

    # analysis knobs
    ap.add_argument("--dist", type=int, default=25, help="Primary distance bin to analyze (e.g. 50)")
    ap.add_argument("--dist_far", type=int, default=50, help="Wider distance bin for close-vs-far test (e.g. 100)")
    ap.add_argument("--min_unique_genes", type=int, default=5, help="Only analyze clusters with >= this many unique gene_ids")
    ap.add_argument("--min_feature_support", type=int, default=50, help="Min transcripts with feature present for mechanistic tests")
    ap.add_argument("--nucleus_high_q", type=float, default=0.8, help="Top quantile threshold for nucleus-high clusters")

    # summaries
    ap.add_argument("--topk_loc", type=int, default=50, help="Top K pairs to summarize for nucleus/localization")
    ap.add_argument("--topn_per_cluster", type=int, default=2, help="Top N enriched pairs per cluster")
    ap.add_argument("--max_heatmap_features", type=int, default=50, help="How many features to show in heatmap")

    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    # ---------- load inputs ----------
    clmap = pd.read_csv(args.clusters_tsv, sep="\t")
    required_cols = {"transcript_id", "cluster", "gene_id"}
    if not required_cols.issubset(clmap.columns):
        raise ValueError(f"--clusters_tsv must contain columns {required_cols}; got {set(clmap.columns)}")
    clmap["cluster"] = clmap["cluster"].astype(int)
    clmap = clmap.set_index("transcript_id")

    loc = pd.read_csv(args.cluster_loc_tsv, sep="\t")
    if "cluster" not in loc.columns:
        raise ValueError("--cluster_loc_tsv must have a 'cluster' column")
    loc["cluster"] = loc["cluster"].astype(int)
    loc = loc.set_index("cluster")

    X = pd.read_csv(args.pair_features_csv, index_col=0)
    y = pd.read_csv(args.labels_tsv, sep="\t").set_index("transcript_id")
    if "label" not in y.columns:
        raise ValueError("--labels_tsv must have columns: transcript_id, label")

    # ---------- restrict to transcripts present in pair features ----------
    common_tids = X.index.intersection(clmap.index)
    X = X.loc[common_tids]
    clsub = clmap.loc[common_tids]
    ysub = y.reindex(common_tids)

    # ---------- choose feature columns for the primary distance ----------
    dist_suffix = f"@<={args.dist}"
    feat_cols = [c for c in X.columns if c.endswith(dist_suffix)]
    if len(feat_cols) == 0:
        raise ValueError(f"No feature columns end with '{dist_suffix}'. Check your pair feature naming.")

    # ---------- compute cluster gene counts + filter clusters ----------
    cluster_gene_counts = clsub.groupby("cluster")["gene_id"].nunique().sort_values(ascending=False)
    keep_clusters = cluster_gene_counts[cluster_gene_counts >= args.min_unique_genes].index.astype(int)
    if len(keep_clusters) == 0:
        raise ValueError(f"No clusters have >= {args.min_unique_genes} unique genes. Lower --min_unique_genes.")

    # align localization table to clusters we keep and that exist
    keep_clusters = pd.Index(keep_clusters).intersection(loc.index)
    if len(keep_clusters) == 0:
        raise ValueError("No overlap between clusters in clusters_tsv and cluster_loc_tsv after filtering.")

    # filter transcript rows to only those clusters
    tids_keep = clsub.index[clsub["cluster"].isin(keep_clusters)]
    Xk = X.loc[tids_keep, feat_cols]
    clsub_k = clsub.loc[tids_keep]
    ysub_k = ysub.loc[tids_keep]

    # binary presence for cluster fractions
    Xk_bin = (Xk > 0).astype(int)

    # ---------- cluster pair fractions (gene-weighted) ----------
    cluster_pair_rows = []
    for cid, idx in clsub_k.groupby("cluster").groups.items():
        sub_bin = Xk_bin.loc[idx]
        genes = clsub_k.loc[idx, "gene_id"]
        vals = gene_weighted_mean_binary(sub_bin, genes)
        cluster_pair_rows.append((int(cid), *vals))

    cluster_pair = pd.DataFrame(cluster_pair_rows, columns=["cluster"] + feat_cols).set_index("cluster").sort_index()
    out_cluster_pair = args.outdir / f"cluster_pair_fractions_geneWeighted_dist{args.dist}.tsv"
    cluster_pair.to_csv(out_cluster_pair, sep="\t")
    print(f"[OK] wrote {out_cluster_pair} shape={cluster_pair.shape}")

    # ---------- Pearson correlations: pair_frac vs loc_frac across clusters ----------
    loc2 = loc.loc[keep_clusters].copy()
    cluster_pair2 = cluster_pair.loc[keep_clusters].copy()

    corr_rows = []
    for loc_col in loc2.columns:
        yv = loc2[loc_col].values.astype(float)
        for feat in feat_cols:
            xv = cluster_pair2[feat].values.astype(float)
            r, p = safe_pearson(xv, yv)
            corr_rows.append((loc_col, feat, r, p))

    corr = pd.DataFrame(corr_rows, columns=["localization", "feature", "pearson_r", "p"])
    corr["q"] = bh_fdr(corr["p"].fillna(1.0).values)
    corr = corr.sort_values(["q", "pearson_r"], ascending=[True, False])
    out_corr_full = args.outdir / f"pearson_pair_vs_loc_dist{args.dist}.tsv"
    corr.to_csv(out_corr_full, sep="\t", index=False)
    print(f"[OK] wrote {out_corr_full}")

    # ---------- compact summary: top pairs for nucleus ----------
    if "nucleus" in loc2.columns:
        top_nuc = (
            corr[corr["localization"] == "nucleus"]
            .sort_values(["q", "pearson_r"], ascending=[True, False])
            .head(args.topk_loc)
            .copy()
        )
        out_top_nuc = args.outdir / f"summary_top_pairs_by_localization_nucleus_dist{args.dist}.tsv"
        top_nuc.to_csv(out_top_nuc, sep="\t", index=False)
        print(f"[OK] wrote {out_top_nuc}")

        # plot: bar top nucleus pairs
        plt.figure(figsize=(10, 6))
        vals = top_nuc["pearson_r"].values
        labs = top_nuc["feature"].values
        plt.barh(np.arange(len(vals))[::-1], vals[::-1])
        plt.yticks(np.arange(len(vals))[::-1], labs[::-1], fontsize=6)
        plt.xlabel("Pearson r")
        plt.title(f"Top {len(top_nuc)} grammar pairs correlated with nucleus fraction (dist<={args.dist})")
        plt.tight_layout()
        p_bar = args.outdir / f"bar_top_pairs_nucleus_dist{args.dist}.png"
        plt.savefig(p_bar, dpi=300)
        plt.close()
        print(f"[OK] saved {p_bar}")

        # plot: histogram r for nucleus
        nuc_r = corr[corr["localization"] == "nucleus"]["pearson_r"].dropna().values
        plt.figure()
        plt.hist(nuc_r,density=True, bins=50)
        plt.xlabel("Pearson r")
        plt.ylabel("Density")
        plt.title(f"Pearson r distribution: pair@<={args.dist} vs nucleus (clusters>= {args.min_unique_genes} genes)")
        plt.tight_layout()
        p_hist = args.outdir / f"hist_pearson_nucleus_dist{args.dist}.png"
        plt.savefig(p_hist, dpi=300)
        plt.close()
        print(f"[OK] saved {p_hist}")
    else:
        print("[WARN] 'nucleus' column not found in cluster_loc_tsv; skipping nucleus-specific summaries/plots.")

    # ---------- heatmap: top features (by nucleus q then r if nucleus available, else overall) ----------
    if "nucleus" in loc2.columns:
        rank_feats = (
            corr[corr["localization"] == "nucleus"]
            .sort_values(["q", "pearson_r"], ascending=[True, False])["feature"]
            .head(args.max_heatmap_features)
            .tolist()
        )
    else:
        rank_feats = (
            corr.sort_values(["q", "pearson_r"], ascending=[True, False])["feature"]
            .head(args.max_heatmap_features)
            .tolist()
        )

    # matrix: features x localizations
    loc_cols = loc2.columns.tolist()
    mat = np.zeros((len(rank_feats), len(loc_cols)), dtype=float)
    for i, feat in enumerate(rank_feats):
        for j, lc in enumerate(loc_cols):
            sub = corr[(corr["feature"] == feat) & (corr["localization"] == lc)]
            mat[i, j] = float(sub["pearson_r"].iloc[0]) if len(sub) else 0.0

    plt.figure(figsize=(10, 8))
    plt.imshow(mat, aspect="auto")
    plt.yticks(np.arange(len(rank_feats)), rank_feats, fontsize=6)
    plt.xticks(np.arange(len(loc_cols)), loc_cols, rotation=45, ha="right")
    plt.colorbar(label="Pearson r")
    plt.title(f"Top grammar pairs (@<={args.dist}) vs localization fractions (clusters>= {args.min_unique_genes} genes)")
    plt.tight_layout()
    p_hm = args.outdir / f"heatmap_top_pairs_vs_localizations_dist{args.dist}.png"
    plt.savefig(p_hm, dpi=300)
    plt.close()
    print(f"[OK] saved {p_hm}")

    # ---------- nucleus-high vs low enrichment on cluster fractions ----------
    if "nucleus" in loc2.columns:
        nuc = loc2["nucleus"].values.astype(float)
        thresh = float(np.quantile(nuc, args.nucleus_high_q))
        high = nuc >= thresh

        enrich_rows = []
        for feat in feat_cols:
            a = cluster_pair2.loc[high, feat].values
            b = cluster_pair2.loc[~high, feat].values
            stat, p = ranksums(a, b)
            enrich_rows.append((
                feat,
                float(np.mean(a) - np.mean(b)),
                float(np.mean(a)),
                float(np.mean(b)),
                float(stat),
                float(p),
            ))

        enrich = pd.DataFrame(enrich_rows, columns=["feature","mean_diff","mean_high","mean_low","z","p"])
        enrich["q"] = bh_fdr(enrich["p"].values)
        enrich = enrich.sort_values(["q","mean_diff"], ascending=[True, False])

        out_enrich = args.outdir / f"nucleus_high_enrichment_dist{args.dist}.tsv"
        enrich.head(200).to_csv(args.outdir / f"summary_nucleus_high_enrichment_top200_dist{args.dist}.tsv",
                               sep="\t", index=False)
        enrich.to_csv(out_enrich, sep="\t", index=False)
        print(f"[OK] wrote {out_enrich} + summary_top200")

    # ---------- top N "driver" pairs per cluster (enrichment vs global) ----------
    eps = 1e-6
    global_frac = cluster_pair2.mean(axis=0)  # cluster-average background

    top_rows = []
    for cid in cluster_pair2.index:
        v = cluster_pair2.loc[cid]
        score = np.log2((v + eps) / (global_frac + eps))
        top_feats = score.sort_values(ascending=False).head(args.topn_per_cluster)
        for feat, sc in top_feats.items():
            top_rows.append((int(cid), feat, float(sc), float(v[feat]), float(global_frac[feat])))

    top_df = pd.DataFrame(top_rows, columns=["cluster","feature","log2_enrichment","cluster_frac","global_frac"])
    top_df = top_df.sort_values(["cluster","log2_enrichment"], ascending=[True, False])

    out_top = args.outdir / f"summary_top{args.topn_per_cluster}_pairs_per_cluster_dist{args.dist}.tsv"
    top_df.to_csv(out_top, sep="\t", index=False)
    print(f"[OK] wrote {out_top}")

    # Overview plot: how many unique top features per cluster (quick sanity)
    uniq_per_cluster = top_df.groupby("cluster")["feature"].nunique().sort_values(ascending=False)
    plt.figure()
    plt.hist(uniq_per_cluster.values, bins=30)
    plt.xlabel(f"# unique features in top{args.topn_per_cluster} list")
    plt.ylabel("clusters")
    plt.title("Diversity of top grammar pairs per cluster")
    plt.tight_layout()
    p_div = args.outdir / f"hist_top_pairs_diversity_dist{args.dist}.png"
    plt.savefig(p_div, dpi=300)
    plt.close()
    print(f"[OK] saved {p_div}")

    # ---------- mechanistic proxy: close vs far-only within broader distance ----------
    # Uses transcript-level labels (contains nucleus) and pair features at dist and dist_far.
    close_suffix = f"@<={args.dist}"
    far_suffix = f"@<={args.dist_far}"
    close_cols = [c for c in X.columns if c.endswith(close_suffix)]
    far_cols = [c for c in X.columns if c.endswith(far_suffix)]
    if len(far_cols) == 0:
        print(f"[WARN] No far-distance columns found ending with {far_suffix}; skipping close-vs-far test.")
        return

    # restrict transcripts to kept clusters
    df_all = X.loc[tids_keep].copy()
    labels_str = ysub_k["label"].astype(str)
    pos = labels_str.str.contains("nucleus").fillna(False).values  # nucleus-containing transcripts

    def base_pair(c): return c.split("@<=")[0]
    close_map = {base_pair(c): c for c in close_cols}
    far_map = {base_pair(c): c for c in far_cols}

    mech_rows = []
    for pair, close_col in close_map.items():
        if pair not in far_map:
            continue
        far_col = far_map[pair]

        close = (df_all[close_col].fillna(0).values > 0)
        far = (df_all[far_col].fillna(0).values > 0)
        far_only = far & (~close)

        universe = far  # "pair occurs within dist_far"
        if int(universe.sum()) < args.min_feature_support:
            continue
        if int(close.sum()) == 0 or int(far_only.sum()) == 0:
            continue

        a = int(np.sum(close & pos & universe))
        b = int(np.sum(close & (~pos) & universe))
        c = int(np.sum(far_only & pos & universe))
        d = int(np.sum(far_only & (~pos) & universe))

        # skip degenerate
        if (a + b) == 0 or (c + d) == 0:
            continue

        odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        mech_rows.append((pair, a, b, c, d, float(odds), float(p), int(universe.sum()),
                          float(a / (a + b)), float(c / (c + d))))

    mech = pd.DataFrame(
        mech_rows,
        columns=["pair","close_pos","close_neg","far_pos","far_neg","odds_ratio","p","universe_n",
                 "p_nucleus_close","p_nucleus_far_only"]
    )
    if len(mech) > 0:
        mech["q"] = bh_fdr(mech["p"].values)
        mech = mech.sort_values(["q","odds_ratio"], ascending=[True, False])

    out_mech = args.outdir / f"mechanistic_close_vs_far_close{args.dist}_within{args.dist_far}.tsv"
    mech.to_csv(out_mech, sep="\t", index=False)
    print(f"[OK] wrote {out_mech} rows={len(mech)}")

    # Summary plot: top mechanistic pairs by odds ratio
    if len(mech) > 0:
        topm = mech.head(30).copy()
        plt.figure(figsize=(10, 6))
        vals = topm["odds_ratio"].values
        labs = topm["pair"].values
        plt.barh(np.arange(len(vals))[::-1], vals[::-1])
        plt.yticks(np.arange(len(vals))[::-1], labs[::-1], fontsize=6)
        plt.xlabel("Fisher odds ratio (close vs far-only nucleus enrichment)")
        plt.title(f"Top distance-dependent grammar pairs (<= {args.dist} vs <= {args.dist_far})")
        plt.tight_layout()
        p_mech = args.outdir / f"bar_mechanistic_top_pairs_close{args.dist}_within{args.dist_far}.png"
        plt.savefig(p_mech, dpi=300)
        plt.close()
        print(f"[OK] saved {p_mech}")

    # ---------- save compact cluster gene-count summary ----------
    csum = pd.DataFrame({
        "cluster": cluster_gene_counts.loc[keep_clusters].index.astype(int),
        "n_unique_genes": cluster_gene_counts.loc[keep_clusters].values.astype(int),
        "n_transcripts": clsub_k.groupby("cluster").size().reindex(keep_clusters).values.astype(int),
    }).sort_values("n_unique_genes", ascending=False)
    out_csum = args.outdir / "summary_cluster_sizes.tsv"
    csum.to_csv(out_csum, sep="\t", index=False)
    print(f"[OK] wrote {out_csum}")

if __name__ == "__main__":
    main()
