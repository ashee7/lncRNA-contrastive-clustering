import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------------------------------------------------------------------------------------
# PATH = "contrastive_out3/clustering/affinity_propagation_out/best/detailed_cluster_labels.tsv"
PATH = 'HepG2_contrastive/seed12/clustering/affinity_propagation_out/best/detailed_cluster_labels.tsv'
outdir = Path("HepG2_analyse")
outdir.mkdir(parents=True, exist_ok=True)
localization_path = Path("data/labels_HepG2/localization/HepG2_tids_loc_labeled.txt")      
rbp_binary_path = Path("data/labels/RBP_binding/K562_labels_118/lncRNA_labels_all.csv")
# -------------------------------------------------------------------------------------------------

df = pd.read_csv(PATH, sep="\t")

print(df.head())
gene_summary = (
    df.groupby("cluster")
      .agg(
          n_transcripts=("transcript_id", "count"),
          n_unique_genes=("gene_name", pd.Series.nunique),
          top_gene=("gene_name", lambda x: x.value_counts().idxmax()),
          top_gene_frac=("gene_name", lambda x: x.value_counts().max() / len(x))
      ).reset_index())
gene_summary.sort_values(by=['n_unique_genes','top_gene_frac'],ascending = [False,False],inplace = True)
gene_summary.to_csv(f"{outdir}/cluster_gene_summary.tsv", sep="\t", index=False)

vals = gene_summary["n_unique_genes"].values
flag = False
if flag:
    # Percentiles to mark
    percentiles = [50,75, 95, 99]
    perc_vals = np.percentile(vals, percentiles)

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(9, 5))

    # Histogram
    ax.hist(
        vals,
        bins=20,
        edgecolor="black",
        alpha=0.8)

    # Percentile lines
    for p, v in zip(percentiles, perc_vals):
        ax.axvline(v,
            linestyle="-",
            linewidth=1,label=f"{p}th percentile = {int(v)}")

    # Labels & title
    ax.set_xlabel("Number of unique gene IDs per cluster")
    ax.set_ylabel("Number of clusters")
    ax.set_title("Distribution of gene diversity across clusters")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(f"{outdir}/fig_hist_unique_genes_per_cluster.pdf")
    plt.savefig(f"{outdir}/fig_hist_unique_genes_per_cluster.png", dpi=300)
    plt.close()
    print("Saved histogram with percentile lines.")
#---------------------------------------------------------


# -------------------------
# Helper plotting functions
# -------------------------
def save_fig(fig, out_base: Path):
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    plt.close(fig)

def sort_rows_by_dominant_column(mat: pd.DataFrame) -> pd.DataFrame:
    A = mat.values
    argmax_col = np.argmax(A, axis=1)  # dominant column index per row
    max_val = A[np.arange(A.shape[0]), argmax_col]

    sort_df = pd.DataFrame({
        "_argmax": argmax_col,
        "_maxval": max_val
    }, index=mat.index)

    # append all columns as tie-breakers (in original column order)
    for j, col in enumerate(mat.columns):
        sort_df[f"_c{j}"] = mat[col].values

    # sort: argmax ascending (grouped), then maxval desc, then remaining cols desc
    sort_cols = ["_argmax", "_maxval"] + [f"_c{j}" for j in range(mat.shape[1])]
    ascending = [True, False] + [False] * mat.shape[1]

    ordered_index = sort_df.sort_values(sort_cols, ascending=ascending).index
    return mat.loc[ordered_index]

def plot_heatmap_with_rowbar(
    mat: pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    out_base: Path,
    row_bar: pd.Series = None,          # values indexed by mat.index (fallback simple bar)
    row_bar_label: str = "n",
    row_bar_stacked: pd.DataFrame = None,  # NEW: rows=clusters, cols=genes, values=counts
    cmap: str = "Blues",
    mask_zeros: bool = True,
    mask_below: float = None,
    figsize=(10, 6),
    xtick_rotation=45,
    cbar_label="Fraction",
    bar_width_ratio: float = 0.25
):
    data = mat.values.astype(float)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        height_ratios=[0.08, 1.0],
        width_ratios=[1.0, bar_width_ratio],
        hspace=0.05,
        wspace=0.05
    )

    ax_cbar = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[1, 1]) if (row_bar is not None or row_bar_stacked is not None) else None

    # ---- heatmap ----
    im = ax.imshow(data, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels(mat.columns.tolist(), rotation=xtick_rotation, ha="right")
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels([str(i) for i in mat.index.tolist()])
    ax.tick_params(axis="both", length=0)
    ax.set_facecolor("lightgrey")

    # ---- colorbar ----
    cbar = fig.colorbar(im, cax=ax_cbar, orientation="horizontal")
    cbar.set_label(cbar_label)
    ax_cbar.xaxis.set_ticks_position("top")
    ax_cbar.xaxis.set_label_position("top")

    # ---- row barplot (RIGHT) ----
    if ax_bar is not None:
        y = np.arange(len(mat.index))

        if row_bar_stacked is not None:
            stacked = row_bar_stacked.reindex(mat.index).fillna(0)

            # Assign a unique color to each gene
            n_genes = stacked.shape[1]
            palette = plt.cm.Pastel1.colors if n_genes <= 20 else [
                plt.cm.hsv(i / n_genes) for i in range(n_genes)
            ]

            left = np.zeros(len(stacked))
            for i, col in enumerate(stacked.columns):
                vals = stacked[col].values
                ax_bar.barh(y, vals, left=left, color=palette[i % len(palette)], height=0.8)
                left += vals

        else:
            # Fallback: simple bar
            rb = row_bar.reindex(mat.index).fillna(0)
            ax_bar.barh(y, rb.values, height=0.7)

        ax_bar.invert_yaxis()
        ax_bar.set_yticks([])
        ax_bar.set_xlabel(row_bar_label)
        ax_bar.grid(axis="x", linestyle=":", linewidth=0.8, alpha=0.6)
        ax_bar.set_ylim(ax.get_ylim())

        if row_bar_stacked is not None:
            ax_bar.legend(
                loc="lower right",
                bbox_to_anchor=(1.0, 1.02),
                fontsize=8,
                ncol=1,
                frameon=False,
                title="Gene",
                title_fontsize=10
            )

    save_fig(fig, out_base)

df["transcript_id"] = df["transcript_id"].astype(str)
df["cluster"] = df["cluster"].astype(str)

gene_summary["cluster"] = gene_summary["cluster"].astype(str)

good_clusters = gene_summary.loc[gene_summary["n_unique_genes"] > 5, "cluster"].astype(str).tolist()
print(f"Clusters with >5 unique genes: {len(good_clusters)}")

df_good = df[df["cluster"].isin(good_clusters)].copy()
good_tids = set(df_good["transcript_id"].tolist())
print(f"Transcripts retained: {len(good_tids)}")
cluster_order = df_good["cluster"].value_counts().index.tolist()
cluster_sizes = df_good["cluster"].value_counts()

flag = True
if flag:
    # -------------------------
    # 2
    # -------------------------
    loc = pd.read_csv(localization_path,engine = 'python',sep = None)
    if "localization" not in loc.columns:
        if "label" in loc.columns:
            loc = loc.rename(columns={"label": "localization"})
        elif '0' in loc.columns:
            loc = loc.rename(columns={"0": "localization"})
        else:
            raise ValueError("localization file must have a 'localization' or 'label' column.")

    loc["transcript_id"] = loc["transcript_id"].astype(str)
    loc["localization"] = loc["localization"].astype(str)

    loc_sub = loc[loc["transcript_id"].isin(good_tids)].merge(
        df_good[["transcript_id", "cluster"]],
        on="transcript_id",how="inner")

    loc_counts = (loc_sub.groupby(["cluster", "localization"]).size().unstack(fill_value=0))

    loc_frac = loc_counts.div(loc_counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    loc_frac = loc_frac.reindex(cluster_order)
    loc_order = ["K562_nucleus", "K562_cytoplasm","K562_membrane", "K562_insoluble"]  
    col_to_exclude = "nan" 
    loc_frac = loc_frac.drop(columns=[col_to_exclude], errors="ignore")
    loc_frac_sorted = sort_rows_by_dominant_column(loc_frac)

    gene_stack = (
        df_good[df_good["cluster"].isin(loc_frac_sorted.index)]
        .groupby(["cluster", "gene_name"])
        .size()
        .unstack(fill_value=0)
    )

    plot_heatmap_with_rowbar(
        loc_frac_sorted,
        title="Localization fraction per cluster (clusters with >5 unique genes)",
        xlabel="Localization",
        ylabel="Cluster",
        out_base=outdir / "fig_localization_heatmap_gt5genes_stacked",
        row_bar_stacked=gene_stack,          # <-- stacked by gene
        # row_bar=cluster_sizes,
        row_bar_label="n transcripts",
        cmap="Blues",
        figsize=(10, max(3, 0.25 * loc_frac_sorted.shape[0])),
        xtick_rotation=45,
        cbar_label="Fraction"
    )
    loc_frac.to_csv(outdir / "cluster_localization_fraction_gt5genes_stacked.tsv", sep="\t")
    print("Saved localization heatmap + table.")

# -------------------------
# 2
# -------------------------
flag = False
if flag: 
    b = pd.read_csv(rbp_binary_path, sep=None, engine = 'python') 
    b["transcript_id"] = b["transcript_id"].astype(str)

    print("RBP wide matrix shape:", b.shape)
    print("Unique tids in RBP matrix:", b["transcript_id"].nunique())

    # Keep only tids in good clusters
    b = b[b["transcript_id"].isin(good_tids)].copy()
    print("After filtering to good_tids:", b.shape)

    # Merge cluster labels
    b = b.merge(df_good[["transcript_id", "cluster"]], on="transcript_id", how="inner")
    print("After merge with cluster:", b.shape)

    # Identify RBP columns (everything except transcript_id + cluster)
    rbp_cols = [c for c in b.columns if c not in ["transcript_id", "cluster"]]
    if len(rbp_cols) == 0:
        raise ValueError("No RBP columns found after removing transcript_id and cluster.")

    b[rbp_cols] = b[rbp_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    b[rbp_cols] = (b[rbp_cols] > 0).astype(float)

    rbp_mat = b.groupby("cluster")[rbp_cols].mean()
    rbp_mat = rbp_mat.reindex(cluster_order)

    TOP_RBPS = 20
    top_rbps = rbp_mat.sum(axis=0).sort_values(ascending=False).head(TOP_RBPS).index.tolist()
    rbp_mat_top = rbp_mat[top_rbps]
    rbp_mat_top = sort_rows_by_dominant_column(rbp_mat_top)
    # print(rbp_mat_top.head())


    gene_stack = (
        df_good[df_good["cluster"].isin(rbp_mat_top.index)]
        .groupby(["cluster", "gene_name"])
        .size()
        .unstack(fill_value=0)
    )

    
    plot_heatmap_with_rowbar(
        rbp_mat_top,
        title=f"Cluster × RBP mean presence (top {TOP_RBPS})\n(only clusters with >5 unique genes)",
        xlabel="RBP",
        ylabel="Cluster",
        out_base=outdir / "fig_rbp_heatmap_gt5genes_stacked",
        row_bar_stacked=gene_stack,          # ✅ use stacked
        # row_bar=df_good["cluster"].value_counts(),
        row_bar_label="n transcripts",
        figsize=(15, max(3, 0.25 * rbp_mat_top.shape[0])),
        xtick_rotation=90,
        cbar_label="Mean presence"
    )
    rbp_mat.to_csv(outdir / "cluster_rbp_presence_gt5genes_stacked.tsv", sep="\t")
    print("Saved RBP heatmap + table.")
