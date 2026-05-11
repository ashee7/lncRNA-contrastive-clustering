#!/usr/bin/env python3
# rbp_vs_loc_corr_small_sorted_blocks.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

RBP_CLUSTER_TSV = "analyse/cluster_rbp_presence_gt5genes.tsv"
LOC_CLUSTER_TSV = "analyse/cluster_localization_fraction_gt5genes.tsv"
OUTDIR = "analyse"

MIN_CLUSTER_PRESENCE = 0.05
TOPK_BAR = 10

NUC_COL = "K562_nucleus"
CYT_COL = "K562_cytosol"

# NEW: add these (edit names if your columns differ)
MEM_COL = "K562_membrane"
INS_COL = "K562_insoluble"

KEEP_LOC_COLS = None
CMAP = "Greens"


def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranks = np.empty(n, int)
    ranks[order] = np.arange(1, n + 1)
    q = p * n / ranks
    q_sorted = q[order]
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    out = np.empty(n, float)
    out[order] = np.clip(q_sorted, 0, 1)
    return out


def save_top_barplot(res: pd.DataFrame, loc_name: str, out_pdf: str, out_tsv: str, topk: int):
    sub = res[res["localization"] == loc_name].sort_values("spearman_r", ascending=False).head(topk)
    sub.to_csv(out_tsv, sep="\t", index=False)

    plt.figure(figsize=(7, max(4, 0.25 * len(sub))))
    plt.barh(sub["RBP"][::-1], sub["spearman_r"][::-1])
    plt.xlabel(f"Spearman rho with {loc_name}")
    plt.title(f"Top {len(sub)} RBPs correlated with {loc_name}")
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=300)
    plt.close()


def assign_block_by_max(mat: pd.DataFrame, priority_cols: list[str], tie_break_to_later: bool = True):
    """
    Assign each row to the localization (among priority_cols) that attains the maximum.
    Tie-break: if multiple cols share the max, pick the LATER one in priority_cols.
    Returns:
      block_label: pd.Series (index=mat.index) with chosen localization name
      block_rank:  pd.Series with integer rank (0..)
    """
    sub = mat[priority_cols].copy()

    # For safety: treat NaN as -inf so they never win max
    sub = sub.fillna(-np.inf)

    vals = sub.to_numpy()
    row_max = np.max(vals, axis=1)

    # mask of ties (exact equality is fine here because values are from spearman)
    tie_mask = (vals == row_max[:, None])

    if tie_break_to_later:
        # pick last True in each row
        # compute indices of True positions; last True is max index among ties
        tie_idx = np.where(tie_mask, np.arange(tie_mask.shape[1])[None, :], -1)
        chosen = tie_idx.max(axis=1)
    else:
        # pick first True in each row
        tie_idx = np.where(tie_mask, np.arange(tie_mask.shape[1])[None, :], tie_mask.shape[1] + 1)
        chosen = tie_idx.min(axis=1)

    block_label = pd.Series([priority_cols[i] if i >= 0 else "unassigned" for i in chosen], index=mat.index)
    block_rank = pd.Series(chosen, index=mat.index)
    return block_label, block_rank


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    rbp = pd.read_csv(RBP_CLUSTER_TSV, sep="\t", index_col=0)
    loc = pd.read_csv(LOC_CLUSTER_TSV, sep="\t", index_col=0)

    # align clusters
    common = rbp.index.intersection(loc.index)
    rbp = rbp.loc[common]
    loc = loc.loc[common]

    # optionally restrict localization columns
    if KEEP_LOC_COLS is not None:
        missing = [c for c in KEEP_LOC_COLS if c not in loc.columns]
        if missing:
            raise ValueError(f"KEEP_LOC_COLS missing columns: {missing}")
        loc = loc[KEEP_LOC_COLS]

    # filter rare RBPs
    keep = ((rbp > 0).mean(axis=0) >= MIN_CLUSTER_PRESENCE)
    rbp = rbp.loc[:, keep]

    print(f"[INFO] clusters={len(common)} | RBPs_kept={rbp.shape[1]} | loc_cols={loc.shape[1]}")

    # compute Spearman correlations
    rows = []
    for rname in rbp.columns:
        x = rbp[rname].values.astype(float)
        for lname in loc.columns:
            y = loc[lname].values.astype(float)
            if np.std(x) == 0 or np.std(y) == 0:
                r, p = np.nan, 1.0
            else:
                r, p = spearmanr(x, y)
                if np.isnan(r) or np.isnan(p):
                    r, p = np.nan, 1.0
            rows.append((rname, lname, r, p))

    res = pd.DataFrame(rows, columns=["RBP", "localization", "spearman_r", "p"])
    res["q"] = bh_fdr(res["p"].values)
    res.to_csv(f"{OUTDIR}/rbp_vs_loc_spearman.tsv", sep="\t", index=False)

    # matrix for heatmap
    mat = res.pivot(index="RBP", columns="localization", values="spearman_r")

    # ---- enforce heatmap COLUMN order: nucleus, cytosol, membrane, insolublefraction, then others ----
    priority_cols = [NUC_COL, CYT_COL, MEM_COL, INS_COL]
    missing_priority = [c for c in priority_cols if c not in mat.columns]
    if missing_priority:
        raise ValueError(
            f"Missing expected localization cols: {missing_priority}\n"
            f"Available loc columns: {list(mat.columns)}\n"
            f"Fix NUC_COL/CYT_COL/MEM_COL/INS_COL to match your file."
        )

    other_cols = [c for c in mat.columns if c not in priority_cols]
    ordered_cols = priority_cols + other_cols
    mat = mat[ordered_cols]

    # ---- NEW: block sorting across ALL priority localizations ----
    # Assign each RBP to whichever localization is the max, with ties going to later blocks.
    block_label, block_rank = assign_block_by_max(mat, priority_cols, tie_break_to_later=True)

    ordered_rows = []
    for col in priority_cols:
        idx = block_label[block_label == col].index
        # sort within block by that column descending
        idx_sorted = mat.loc[idx, col].fillna(-np.inf).sort_values(ascending=False).index.tolist()
        ordered_rows.extend(idx_sorted)

    # Optional: if you have extra localization columns beyond the 4, append them as additional blocks
    # based on which "other col" is max among other_cols (ties go to later among other_cols).
    if len(other_cols) > 0:
        other_block_label, _ = assign_block_by_max(mat, other_cols, tie_break_to_later=True)
        # preserve a stable order over other_cols
        for col in other_cols:
            idx = other_block_label[other_block_label == col].index
            idx_sorted = mat.loc[idx, col].fillna(-np.inf).sort_values(ascending=False).index.tolist()
            ordered_rows.extend([r for r in idx_sorted if r not in ordered_rows])

    mat = mat.loc[ordered_rows]

    # save ordering table (include the chosen block)
    order_df = pd.DataFrame({"RBP": ordered_rows})
    for c in priority_cols:
        order_df[f"{c}_rho"] = mat[c].values
    order_df["block"] = block_label.loc[ordered_rows].values
    order_df.to_csv(f"{OUTDIR}/rbp_row_order_blocks.tsv", sep="\t", index=False)

    # heatmap plot
    plt.figure(figsize=(15, max(10, 0.3 * mat.shape[0])))
    plt.rcParams.update({
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "figure.titlesize": 18
    })
    plt.imshow(mat.values, aspect="auto", cmap=CMAP)
    rows_n, cols_n = mat.shape
    for i in range(rows_n):
        for j in range(cols_n):
            plt.text(j, i, f"{float(mat.iloc[i, j]):.2f}", ha="center", va="center", color="black")

    plt.xticks(np.arange(mat.shape[1]), mat.columns, rotation=45, ha="right")
    plt.yticks(np.arange(mat.shape[0]), mat.index)
    plt.colorbar(label="Spearman rho")
    plt.title("Cluster-level Spearman Correlation: RBPs grouped by strongest localization (nucleus→cytosol→membrane→insoluble)")
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/rbp_vs_loc_heatmap_sorted_blocks.pdf", dpi=300)
    plt.close()
    print(f"[OK] saved {OUTDIR}/rbp_vs_loc_heatmap_sorted_blocks.pdf")

    # barplots for all localization columns
    for loc_name in ordered_cols:
        save_top_barplot(
            res, loc_name,
            f"{OUTDIR}/rbp_{loc_name}_top_bar.pdf",
            f"{OUTDIR}/rbp_{loc_name}_top.tsv",
            TOPK_BAR
        )

    print("[DONE] Outputs:")
    print(f" - {OUTDIR}/rbp_vs_loc_spearman.tsv")
    print(f" - {OUTDIR}/rbp_vs_loc_heatmap_sorted_blocks.pdf")
    print(f" - {OUTDIR}/rbp_row_order_blocks.tsv")
    print(f" - {OUTDIR}/rbp_<each localization>_top_bar.pdf (+ TSV)")


if __name__ == "__main__":
    main()
