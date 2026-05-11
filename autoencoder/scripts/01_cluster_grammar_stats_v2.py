#!/usr/bin/env python3
"""
cluster_grammar_stats_v3_nucleus_vs_cytosol.py

Goal (exactly as requested):
- Keep only clusters with > 5 unique gene_ids
- Define TWO groups of clusters:
    1) nucleus-enriched clusters: top-K clusters by cluster_loc['nucleus']
    2) cytosol-enriched clusters: top-K clusters by cluster_loc['cytosol']
  where K = N_TOP_CLUSTERS_PER_GROUP (default 2)
- For each group:
    - Find top-N (default 2) RBP-pair features "driving" clusters in that group,
      defined as enrichment vs global background using gene-weighted cluster pair fractions:
        score = log2((cluster_frac + eps) / (global_frac + eps))
- Compare the top pairs between nucleus vs cytosol groups, and write concise summaries + plots.

Inputs:
- --clusters_tsv: transcript_id, cluster, gene_id, ... (your updated file)
- --cluster_loc_tsv: cluster localization fractions TSV with columns including 'cluster', 'nucleus', 'cytosol'
- --pair_features_csv: index=transcript_id, columns like RBP1|RBP2@<=50 (counts)
- --labels_tsv: transcript_id<TAB>label (kept as-is; used only for optional context summaries)

Outputs (outdir):
- nucleus_clusters.tsv / cytosol_clusters.tsv (which clusters are selected, with sizes and loc fractions)
- top_pairs_nucleus.tsv / top_pairs_cytosol.tsv (top-N pairs per cluster)
- top_pairs_group_summary.tsv (group-level aggregated enrichment ranking)
- compare_top_pairs.tsv (side-by-side nucleus vs cytosol)
- plots:
    - compare_bar_top_pairs.png (nucleus vs cytosol top pairs)
    - heatmap_top_pairs_two_groups.png (pairs x clusters, nucleus + cytosol)
    - loc_fraction_selected_clusters.png (bar plot of nucleus/cytosol fraction for selected clusters)
"""
#  python scripts/01_cluster_grammar_stats_v2.py --clusters_tsv contrastive_out3/clustering/affinity_propagation_out/best/detailed_cluster_labels.tsv --cluster_loc_tsv analyse/cluster_localization_fraction.tsv --labels_tsv data/labels/localization/K562_tids_loc_labeled.txt --pair_features_csv 01_motif-loc_dependence/pair_features.csv --outdir 01_motif-loc_dependence/nucleusVcytosol_stats --dist 25 --n_top_clusters_per_group 10 --topk_group_summary 40
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------ helpers ------------------
def gene_weighted_mean_binary(feat_bin: pd.DataFrame, gene_ids: pd.Series) -> np.ndarray:
    """
    Gene-weighted mean: within a cluster, each gene contributes total weight 1 regardless of isoform count.
    feat_bin: rows=transcripts, cols=features, values 0/1
    gene_ids: aligned to feat_bin.index
    """
    tmp = feat_bin.copy()
    tmp["gene_id"] = gene_ids.reindex(tmp.index)
    tmp = tmp.dropna(subset=["gene_id"])
    if len(tmp) == 0:
        return np.zeros(feat_bin.shape[1], dtype=float)

    counts = tmp.groupby("gene_id").size().to_dict()
    w = tmp["gene_id"].map(lambda g: 1.0 / counts[g]).astype(float).values
    W = float(w.sum()) if float(w.sum()) > 0 else 1.0
    X = tmp.drop(columns=["gene_id"]).values.astype(float)
    return (w[:, None] * X).sum(axis=0) / W

def log2_enrichment(cluster_frac: pd.Series, global_frac: pd.Series, eps=1e-6) -> pd.Series:
    return np.log2((cluster_frac + eps) / (global_frac + eps))

def safe_read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")

# ------------------ main ------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters_tsv", required=True, type=Path,
                    help="Updated mapping file with columns: transcript_id, cluster, gene_id")
    ap.add_argument("--cluster_loc_tsv", required=True, type=Path,
                    help="Cluster localization fractions TSV with column 'cluster' and cols 'nucleus','cytosol'")
    ap.add_argument("--pair_features_csv", required=True, type=Path,
                    help="CSV with index=transcript_id, columns like A|B@<=50 (counts)")
    ap.add_argument("--labels_tsv", required=True, type=Path,
                    help="TSV transcript_id<TAB>label (kept as-is; optional context)")
    ap.add_argument("--outdir", required=True, type=Path)

    ap.add_argument("--dist", type=int, default=50, help="Use only pair columns ending with @<=dist (default 50)")
    ap.add_argument("--min_unique_genes", type=int, default=5, help="Keep clusters with > this many unique genes")
    ap.add_argument("--n_top_clusters_per_group", type=int, default=2, help="How many most-enriched clusters per group")
    ap.add_argument("--topn_pairs_per_cluster", type=int, default=2, help="Top N driver pairs per cluster")
    ap.add_argument("--topk_group_summary", type=int, default=20, help="Top K pairs in group aggregated summary")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    # ---------- load ----------
    clmap = safe_read_tsv(args.clusters_tsv)
    req = {"transcript_id", "cluster", "gene_id"}
    if not req.issubset(clmap.columns):
        raise ValueError(f"--clusters_tsv must contain {req}; got {set(clmap.columns)}")
    clmap["cluster"] = clmap["cluster"].astype(int)
    clmap = clmap.set_index("transcript_id")

    loc = safe_read_tsv(args.cluster_loc_tsv)
    if "cluster" not in loc.columns:
        raise ValueError("--cluster_loc_tsv must have column 'cluster'")
    loc["cluster"] = loc["cluster"].astype(int)
    loc = loc.set_index("cluster")

    if "nucleus" not in loc.columns or "cytosol" not in loc.columns:
        raise ValueError("cluster_loc_tsv must include both 'nucleus' and 'cytosol' columns")

    X = pd.read_csv(args.pair_features_csv, index_col=0)
    y = safe_read_tsv(args.labels_tsv).set_index("transcript_id")  # kept as-is; not central

    # ---------- align transcripts ----------
    common_tids = X.index.intersection(clmap.index)
    X = X.loc[common_tids]
    clsub = clmap.loc[common_tids]

    # ---------- feature subset for chosen dist ----------
    dist_suffix = f"@<={args.dist}"
    feat_cols = [c for c in X.columns if c.endswith(dist_suffix)]
    if len(feat_cols) == 0:
        raise ValueError(f"No pair features end with '{dist_suffix}'. Check pair_features naming.")
    Xk = X[feat_cols]
    Xk_bin = (Xk > 0).astype(int)

    # ---------- filter clusters by unique genes (> min_unique_genes) ----------
    gene_counts = clsub.groupby("cluster")["gene_id"].nunique().sort_values(ascending=False)
    keep_clusters = gene_counts[gene_counts > args.min_unique_genes].index.astype(int)
    keep_clusters = pd.Index(keep_clusters).intersection(loc.index)

    if len(keep_clusters) == 0:
        raise ValueError(f"No clusters remain after filtering > {args.min_unique_genes} unique genes.")

    # restrict transcript set to kept clusters
    tids_keep = clsub.index[clsub["cluster"].isin(keep_clusters)]
    clsub_k = clsub.loc[tids_keep]
    Xk_bin = Xk_bin.loc[tids_keep]

    # ---------- compute gene-weighted cluster pair fractions ----------
    cluster_pair_rows = []
    for cid, idx in clsub_k.groupby("cluster").groups.items():
        sub_bin = Xk_bin.loc[idx]
        genes = clsub_k.loc[idx, "gene_id"]
        vals = gene_weighted_mean_binary(sub_bin, genes)
        cluster_pair_rows.append((int(cid), *vals))

    cluster_pair = pd.DataFrame(cluster_pair_rows, columns=["cluster"] + feat_cols).set_index("cluster").sort_index()

    # global background (cluster-average)
    global_frac = cluster_pair.mean(axis=0)

    # ---------- select top nucleus clusters & top cytosol clusters ----------
    loc2 = loc.loc[keep_clusters].copy()

    nucleus_clusters = loc2["nucleus"].sort_values(ascending=False).head(args.n_top_clusters_per_group).index.astype(int)
    cytosol_clusters = loc2["cytosol"].sort_values(ascending=False).head(args.n_top_clusters_per_group).index.astype(int)

    # In case overlap, we still keep both labels but note it.
    overlap = set(nucleus_clusters).intersection(set(cytosol_clusters))

    # ---------- write selected cluster summaries ----------
    def cluster_summary_df(cids, group_name):
        sub = loc2.loc[cids, ["nucleus","cytosol"]].copy()
        sub["n_unique_genes"] = gene_counts.reindex(cids).values
        sub["n_transcripts"] = clsub_k.groupby("cluster").size().reindex(cids).values
        sub = sub.reset_index().rename(columns={"cluster":"cluster_id"})
        sub["group"] = group_name
        return sub

    nuc_sum = cluster_summary_df(nucleus_clusters, "nucleus")
    cyt_sum = cluster_summary_df(cytosol_clusters, "cytosol")

    nuc_path = args.outdir / "nucleus_clusters.tsv"
    cyt_path = args.outdir / "cytosol_clusters.tsv"
    nuc_sum.to_csv(nuc_path, sep="\t", index=False)
    cyt_sum.to_csv(cyt_path, sep="\t", index=False)
    print(f"[OK] wrote {nuc_path}")
    print(f"[OK] wrote {cyt_path}")
    if overlap:
        (args.outdir / "cluster_group_overlap.txt").write_text("Overlapping clusters: " + ",".join(map(str, sorted(overlap))) + "\n")
        print(f"[WARN] nucleus/cytosol selected clusters overlap: {sorted(overlap)}")

    # ---------- top-N driver pairs per cluster (log2 enrichment vs global) ----------
    def top_pairs_for_cluster(cid: int, topn: int):
        v = cluster_pair.loc[cid]
        score = log2_enrichment(v, global_frac)
        top = score.sort_values(ascending=False).head(topn)
        out = pd.DataFrame({
            "cluster": cid,
            "feature": top.index,
            "log2_enrichment": top.values,
            "cluster_frac": v.reindex(top.index).values,
            "global_frac": global_frac.reindex(top.index).values
        })
        return out

    nuc_top = pd.concat([top_pairs_for_cluster(int(c), args.topn_pairs_per_cluster) for c in nucleus_clusters], ignore_index=True)
    nuc_top["group"] = "nucleus"
    cyt_top = pd.concat([top_pairs_for_cluster(int(c), args.topn_pairs_per_cluster) for c in cytosol_clusters], ignore_index=True)
    cyt_top["group"] = "cytosol"

    out_nuc_top = args.outdir / f"top_pairs_nucleus_top{args.topn_pairs_per_cluster}_per_cluster.tsv"
    out_cyt_top = args.outdir / f"top_pairs_cytosol_top{args.topn_pairs_per_cluster}_per_cluster.tsv"
    nuc_top.to_csv(out_nuc_top, sep="\t", index=False)
    cyt_top.to_csv(out_cyt_top, sep="\t", index=False)
    print(f"[OK] wrote {out_nuc_top}")
    print(f"[OK] wrote {out_cyt_top}")

    # ---------- group-level aggregated summary ----------
    # Aggregate by taking mean enrichment across clusters in the group
    def group_summary(cids, group_name):
        sub = cluster_pair.loc[cids]
        # compute log2 enrichment per cluster, then average
        scores = (np.log2((sub + 1e-6) / (global_frac + 1e-6))).mean(axis=0)
        out = scores.sort_values(ascending=False).head(args.topk_group_summary).reset_index()
        out.columns = ["feature","mean_log2_enrichment"]
        out["group"] = group_name
        return out

    gs_nuc = group_summary(nucleus_clusters, "nucleus")
    gs_cyt = group_summary(cytosol_clusters, "cytosol")

    out_group = args.outdir / f"top_pairs_group_summary_top{args.topk_group_summary}.tsv"
    pd.concat([gs_nuc, gs_cyt], ignore_index=True).to_csv(out_group, sep="\t", index=False)
    print(f"[OK] wrote {out_group}")

    # ---------- side-by-side compare table ----------
    # union of top features from both groups
    feat_union = sorted(set(gs_nuc["feature"]).union(set(gs_cyt["feature"])))
    comp = pd.DataFrame({"feature": feat_union})
    comp = comp.merge(gs_nuc[["feature","mean_log2_enrichment"]].rename(columns={"mean_log2_enrichment":"nucleus_mean_log2_enrichment"}),
                      on="feature", how="left")
    comp = comp.merge(gs_cyt[["feature","mean_log2_enrichment"]].rename(columns={"mean_log2_enrichment":"cytosol_mean_log2_enrichment"}),
                      on="feature", how="left")
    comp = comp.fillna(0.0)
    comp["delta_nuc_minus_cyt"] = comp["nucleus_mean_log2_enrichment"] - comp["cytosol_mean_log2_enrichment"]
    comp = comp.sort_values("delta_nuc_minus_cyt", ascending=False)

    out_comp = args.outdir / "compare_top_pairs_nucleus_vs_cytosol.tsv"
    comp.to_csv(out_comp, sep="\t", index=False)
    print(f"[OK] wrote {out_comp}")

    # ---------- plots ----------
    # (1) localization fraction bar for selected clusters
    sel = pd.concat([nuc_sum, cyt_sum], ignore_index=True)
    sel = sel.sort_values(["group","cluster_id"])
    plt.figure(figsize=(10, 4))
    x = np.arange(len(sel))
    plt.bar(x - 0.2, sel["nucleus"].values, width=0.4, label="nucleus_frac")
    plt.bar(x + 0.2, sel["cytosol"].values, width=0.4, label="cytosol_frac")
    plt.xticks(x, sel["group"].astype(str) + ":" + sel["cluster_id"].astype(str), rotation=45, ha="right", fontsize=8)
    plt.ylabel("fraction")
    plt.title(f"Selected clusters (filtered >{args.min_unique_genes} unique genes): nucleus-top{args.n_top_clusters_per_group} vs cytosol-top{args.n_top_clusters_per_group}")
    plt.legend()
    plt.tight_layout()
    p_loc = args.outdir / "loc_fraction_selected_clusters.png"
    plt.savefig(p_loc, dpi=300)
    plt.close()
    print(f"[OK] saved {p_loc}")

    # (2) compare bar plot of group-level top pairs (union)
    # show top 15 by absolute delta
    comp2 = comp.copy()
    comp2["abs_delta"] = np.abs(comp2["delta_nuc_minus_cyt"])
    comp2 = comp2.sort_values("abs_delta", ascending=False).head(15)

    plt.figure(figsize=(10, 6))
    x = np.arange(len(comp2))
    plt.barh(x - 0.2, comp2["nucleus_mean_log2_enrichment"].values, height=0.4, label="nucleus")
    plt.barh(x + 0.2, comp2["cytosol_mean_log2_enrichment"].values, height=0.4, label="cytosol")
    plt.yticks(x, comp2["feature"].values, fontsize=7)
    plt.xlabel("mean log2 enrichment vs global")
    plt.title("Top discriminative RBP-pair grammar features: nucleus vs cytosol clusters")
    plt.legend()
    plt.tight_layout()
    p_cmp = args.outdir / "compare_bar_top_pairs.png"
    plt.savefig(p_cmp, dpi=300)
    plt.close()
    print(f"[OK] saved {p_cmp}")

    # (3) heatmap-like matrix (pairs x selected clusters) for interpretability
    # Use union of top pairs per cluster (topn) + group topk summary features
    union_feats = set(nuc_top["feature"]).union(set(cyt_top["feature"])).union(set(gs_nuc["feature"])).union(set(gs_cyt["feature"]))
    union_feats = sorted(union_feats)
    sel_clusters = list(nucleus_clusters) + list(cytosol_clusters)

    M = []
    for f in union_feats:
        row = []
        for cid in sel_clusters:
            row.append(float(cluster_pair.loc[cid, f]) if f in cluster_pair.columns else 0.0)
        M.append(row)
    M = np.array(M)

    plt.figure(figsize=(10, 8))
    plt.imshow(M, aspect="auto")
    plt.yticks(np.arange(len(union_feats)), union_feats, fontsize=6)
    plt.xticks(np.arange(len(sel_clusters)),
               [f"N:{c}" for c in nucleus_clusters] + [f"C:{c}" for c in cytosol_clusters],
               rotation=45, ha="right", fontsize=8)
    plt.colorbar(label=f"cluster pair fraction (gene-weighted), dist<={args.dist}")
    plt.title("RBP-pair grammar fractions across selected nucleus vs cytosol clusters")
    plt.tight_layout()
    p_hm = args.outdir / "heatmap_top_pairs_two_groups.png"
    plt.savefig(p_hm, dpi=300)
    plt.close()
    print(f"[OK] saved {p_hm}")

    # ---------- compact README for outputs ----------
    readme = f"""Outputs summary:
- nucleus_clusters.tsv / cytosol_clusters.tsv:
    selected clusters (top {args.n_top_clusters_per_group} by nucleus/cytosol fraction) after filtering clusters with > {args.min_unique_genes} unique genes
- top_pairs_*:
    top {args.topn_pairs_per_cluster} driver pairs per selected cluster (log2 enrichment vs global background)
- top_pairs_group_summary_top{args.topk_group_summary}.tsv:
    group-level ranking by mean log2 enrichment across clusters in group
- compare_top_pairs_nucleus_vs_cytosol.tsv:
    side-by-side nucleus vs cytosol group enrichment and delta

Plots:
- loc_fraction_selected_clusters.png: nucleus/cytosol fractions for selected clusters
- compare_bar_top_pairs.png: nucleus vs cytosol mean log2 enrichment for most discriminative features
- heatmap_top_pairs_two_groups.png: gene-weighted cluster pair fractions for selected clusters and union of top pairs
"""
    (args.outdir / "README_outputs.txt").write_text(readme)
    print(f"[OK] wrote {args.outdir/'README_outputs.txt'}")

if __name__ == "__main__":
    main()
