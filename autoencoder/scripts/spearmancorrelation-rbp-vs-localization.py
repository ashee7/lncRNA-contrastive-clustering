#!/usr/bin/env python3
'''
Run it like this:

python rbp_loc_spearman_heatmap.py \
  --loc_file k562_localization.tsv \
  --rbp_file k562_rbp.tsv \
  --out_prefix k562_rbp_loc \
  --title "K562: RBP vs localization Spearman correlation"

Or with values written inside the cells:

python rbp_loc_spearman_heatmap.py \
  --loc_file k562_localization.tsv \
  --rbp_file k562_rbp.tsv \
  --out_prefix k562_rbp_loc \
  --title "K562: RBP vs localization Spearman correlation" \
  --annotate
'''
#!/usr/bin/env python3

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


def read_table(path):
    """
    Read whitespace- or tab-delimited file.
    """
    df = pd.read_csv(path, sep=r"\s+", engine="python")
    if "cluster" not in df.columns:
        raise ValueError(f"'cluster' column not found in {path}")
    return df


def prepare_and_align(loc_df, rbp_df):
    """
    Merge localization and RBP tables on cluster.
    """
    merged = pd.merge(loc_df, rbp_df, on="cluster", how="inner")
    if merged.empty:
        raise ValueError("No overlapping clusters found between the two files.")

    localization_cols = [c for c in loc_df.columns if c != "cluster"]
    rbp_cols = [c for c in rbp_df.columns if c != "cluster"]

    for col in localization_cols + rbp_cols:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    return merged, localization_cols, rbp_cols


def compute_spearman_matrix(merged, localization_cols, rbp_cols, min_nonzero_points=2):
    """
    Compute Spearman correlation matrix: rows = RBPs, cols = localization.

    Drops RBPs that:
    - are all NaN
    - are all zero
    - have too few nonzero values
    - result in all-NaN correlation rows
    """
    corr_mat = pd.DataFrame(index=rbp_cols, columns=localization_cols, dtype=float)
    pval_mat = pd.DataFrame(index=rbp_cols, columns=localization_cols, dtype=float)

    kept_rbps = []

    for rbp in rbp_cols:
        x = merged[rbp]

        if x.notna().sum() == 0:
            continue

        x_vals = x.values.astype(float)
        if np.all(np.isnan(x_vals)):
            continue

        if np.nanmax(np.abs(x_vals)) == 0:
            continue

        if (x.fillna(0) != 0).sum() < min_nonzero_points:
            continue

        row_has_valid_value = False

        for loc in localization_cols:
            y = merged[loc]

            valid = x.notna() & y.notna()
            xv = x[valid].values
            yv = y[valid].values

            if len(xv) < 3:
                corr, pval = np.nan, np.nan
            elif np.all(xv == xv[0]) or np.all(yv == yv[0]):
                corr, pval = np.nan, np.nan
            else:
                corr, pval = spearmanr(xv, yv)

            corr_mat.loc[rbp, loc] = corr
            pval_mat.loc[rbp, loc] = pval

            if pd.notna(corr):
                row_has_valid_value = True

        if row_has_valid_value:
            kept_rbps.append(rbp)

    corr_mat = corr_mat.loc[kept_rbps]
    pval_mat = pval_mat.loc[kept_rbps]

    corr_mat = corr_mat.dropna(axis=0, how="all")
    pval_mat = pval_mat.loc[corr_mat.index]

    return corr_mat, pval_mat


def sort_heatmap_rows(corr_mat):
    """
    Sort RBPs in two blocks:

    Block 1:
        RBPs where nucleus >= cytosol
        sorted by nucleus descending

    Block 2:
        RBPs where cytosol > nucleus
        sorted by cytosol descending

    Within each block, use the other column and row mean as tie-breakers.
    If nucleus or cytosol do not exist, fall back safely.
    """
    if corr_mat.empty:
        return corr_mat

    tmp = corr_mat.copy()

    tmp["_nucleus"] = tmp["nucleus"] if "nucleus" in tmp.columns else 0
    tmp["_cytosol"] = tmp["cytosol"] if "cytosol" in tmp.columns else 0
    tmp["_mean"] = tmp.mean(axis=1, skipna=True)

    # Block 1: nucleus-dominant or equal
    block1 = tmp[tmp["_nucleus"] >= tmp["_cytosol"]].copy()
    block1 = block1.sort_values(
        by=["_nucleus", "_cytosol", "_mean"],
        ascending=[False, False, False]
    )

    # Block 2: cytosol-dominant
    block2 = tmp[tmp["_cytosol"] > tmp["_nucleus"]].copy()
    block2 = block2.sort_values(
        by=["_cytosol", "_nucleus", "_mean"],
        ascending=[False, False, False]
    )

    tmp = pd.concat([block1, block2], axis=0)
    tmp = tmp.drop(columns=["_nucleus", "_cytosol", "_mean"])

    return tmp


def sort_heatmap_columns(corr_mat):
    """
    Put nucleus and cytosol first if present, then keep the rest in original order.
    """
    priority = ["nucleus", "cytosol"]
    cols = list(corr_mat.columns)

    ordered = [c for c in priority if c in cols]
    ordered += [c for c in cols if c not in ordered]

    return corr_mat.loc[:, ordered]


def save_tables(corr_mat, pval_mat, out_prefix):
    corr_path = f"{out_prefix}_spearman_corr.tsv"
    pval_path = f"{out_prefix}_spearman_pvals.tsv"
    corr_mat.to_csv(corr_path, sep="\t")
    pval_mat.to_csv(pval_path, sep="\t")
    print(f"Saved correlation matrix: {corr_path}")
    print(f"Saved p-value matrix:     {pval_path}")


def plot_heatmap(
    corr_mat,
    out_png,
    title="Spearman correlation: RBP vs localization",
    cmap="Greens",
    annotate=False,
):
    if corr_mat.empty:
        raise ValueError("Correlation matrix is empty after filtering RBPs.")

    n_rows, n_cols = corr_mat.shape
    fig_w = max(8, n_cols * 0.8)
    fig_h = max(8, n_rows * 0.22)

    vmin = np.nanmin(corr_mat.values)
    vmax = np.nanmax(corr_mat.values)

    # fallback in case all values are identical
    if np.isclose(vmin, vmax, equal_nan=False):
        vmax = vmin + 1e-9

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(
        corr_mat.values,
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax
    )

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(corr_mat.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(corr_mat.index)

    ax.set_xlabel("Localization")
    ax.set_ylabel("RBP")
    ax.set_title(title)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Spearman rho")

    if annotate:
        for i in range(n_rows):
            for j in range(n_cols):
                val = corr_mat.iloc[i, j]
                if pd.notna(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved heatmap: {out_png}")


def main():
    parser = argparse.ArgumentParser(
        description="Compute Spearman correlation heatmap between RBP table and localization table."
    )
    parser.add_argument("--loc_file", required=True, help="Localization table")
    parser.add_argument("--rbp_file", required=True, help="RBP table")
    parser.add_argument("--out_prefix", required=True, help="Output prefix")
    parser.add_argument(
        "--title",
        default="Spearman correlation: RBP vs localization",
        help="Plot title"
    )
    parser.add_argument(
        "--annotate",
        action="store_true",
        help="Annotate heatmap cells with correlation values"
    )

    args = parser.parse_args()

    loc_df = read_table(args.loc_file)
    rbp_df = read_table(args.rbp_file)

    merged, localization_cols, rbp_cols = prepare_and_align(loc_df, rbp_df)
    corr_mat, pval_mat = compute_spearman_matrix(merged, localization_cols, rbp_cols)

    # sort rows with nucleus/cytosol priority
    corr_mat = sort_heatmap_rows(corr_mat)

    # put nucleus and cytosol first in columns
    corr_mat = sort_heatmap_columns(corr_mat)

    # match p-value table to correlation table order
    pval_mat = pval_mat.loc[corr_mat.index, corr_mat.columns]

    save_tables(corr_mat, pval_mat, args.out_prefix)

    plot_heatmap(
        corr_mat=corr_mat,
        out_png=f"{args.out_prefix}_heatmap.pdf",
        title=args.title,
        cmap="Greens",
        annotate=args.annotate,
    )


if __name__ == "__main__":
    main()