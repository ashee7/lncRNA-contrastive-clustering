#!/usr/bin/env python3
# python scripts/clustering_suite/common/get_detailed_results.py --clusters RESULTS/lncRNA_RiRBPS/K562_IsoRem/PCA_TSNE_UMAP/PCA/affinity_propagation_out/best/cluster_labels.csv 
#                                                               --table data/K562_peaks_list_ENCORE.non_coding.txt 
#                                                               --out RESULTS/lncRNA_RiRBPS/K562_IsoRem/PCA_TSNE_UMAP/PCA/affinity_propagation_out/best/detailed_cluster_labels.tsv
import argparse
from pathlib import Path
import pandas as pd

def read_with_third_col_as_index(path: Path, sep: str, ncols: int) -> pd.DataFrame:
    """
    Read a delimited file using only the first `ncols` columns.
    Treat col0 as transcript_id (index). Tolerates ragged rows.
    """
    df = pd.read_csv(
        path,
        sep=sep,
        header=None,
        index_col=0,
        usecols=range(ncols),      # keep only the first ncols
        dtype=str,                 # keep everything as string
        engine="python",           # robust with irregular rows/quotes
        on_bad_lines="skip"        # skip badly malformed lines
    )
    
    df.index = df.index.astype(str).str.strip()
    if df.index.duplicated().any():
        df = df[~df.index.duplicated(keep="first")]

    return df

def read_with_first_col_as_index(path: Path, sep: str, ncols: int) -> pd.DataFrame:
    """
    Read a delimited file using only the first `ncols` columns.
    Treat col0 as transcript_id (index). Tolerates ragged rows.
    """
    df = pd.read_csv(
        path,
        sep=sep,
        header=None,
        index_col=0,
        usecols=range(ncols),      # keep only the first ncols
        dtype=str,                 # keep everything as string
        engine="python",           # robust with irregular rows/quotes
        on_bad_lines="skip"        # skip badly malformed lines
    )
    
    df.index = df.index.astype(str).str.strip()
    if df.index.duplicated().any():
        df = df[~df.index.duplicated(keep="first")]

    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", required=True, help="Input clusters CSV (first col = transcript_id).")
    ap.add_argument("--table",    default = 'data/K562_peaks_list_ENCORE.non_coding.txt', help="Input TSV to merge (first col = transcript_id).")
    ap.add_argument("--out",      required=True, help="Output merged TSV path.")
    ap.add_argument("--join",     choices=["left","inner"], default="left", help="Join type.")
    args = ap.parse_args()

    clusters_path = Path(args.clusters)
    table_path    = Path(args.table)
    out_path      = Path(args.out)

    # Read: clusters -> first 2 columns (tid + cluster label)
    clusters = read_with_third_col_as_index(clusters_path, sep=",", ncols=2)
    # Name the single remaining column "cluster" (defensive if missing/extra)
    if clusters.shape[1] >= 1:
        clusters.columns = ["cluster"] + [f"c{j}" for j in range(2, clusters.shape[1] + 1)]

    # Read: table -> first 6 columns (tid + 5 more)
    table = read_with_first_col_as_index(table_path, sep="\t", ncols=5)
    # Give simple names to the table columns if none
    if table.shape[1] > 0:
        table.columns = [f"col{j}" for j in range(1, table.shape[1] + 1)]

    # Merge and save
    merged = clusters.join(table, how=args.join)
    merged.to_csv(out_path, sep="\t")

if __name__ == "__main__":
    main()
