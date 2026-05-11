#!/usr/bin/env python3
# python scripts/01_grammar_enrichment_by_label.py --pair_features_csv 01_motif-loc_dependence/pair_features.csv --labels_tsv data/labels/localization/K562_tids_loc_labeled.txt --target nucleus --min_support 50 --out_tsv 01_motif-loc_dependence/grammar_enrichment_nucleus.tsv
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n+1)
    q = p * n / ranks
    q_sorted = q[order]
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q_sorted, 0, 1)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair_features_csv", required=True, type=Path)
    ap.add_argument("--labels_tsv", required=True, type=Path)
    ap.add_argument("--target", default="nucleus")
    ap.add_argument("--min_support", type=int, default=50)
    ap.add_argument("--out_tsv", required=True, type=Path)
    args = ap.parse_args()

    X = pd.read_csv(args.pair_features_csv, index_col=0)
    y = pd.read_csv(args.labels_tsv, sep="\t").set_index("transcript_id")

    df = X.join(y, how="inner")
    pos = df["label"].astype(str).str.contains(args.target).values
    print(f"[INFO] positives contains '{args.target}': {pos.sum()} / {len(pos)}")

    rows = []
    for col in X.columns:
        if "@<=" not in col:
            continue
        dist = int(col.split("@<=")[-1])
        v = (df[col].values > 0).astype(int)
        support = int(v.sum())
        if support < args.min_support:
            continue

        a = int(np.sum((v == 1) & pos))
        b = int(np.sum((v == 0) & pos))
        c = int(np.sum((v == 1) & (~pos)))
        d = int(np.sum((v == 0) & (~pos)))

        odds, p = fisher_exact([[a,b],[c,d]], alternative="greater")
        rows.append((col, col.split("@<=")[0], dist, support, odds, p))

    out = pd.DataFrame(rows, columns=["feature","pair","dist","support","odds_ratio","p"])
    out["q"] = bh_fdr(out["p"].values)
    out = out.sort_values(["q","odds_ratio"], ascending=[True, False])

    out.to_csv(args.out_tsv, sep="\t", index=False)
    print(f"[OK] wrote {args.out_tsv} tested={len(out)}")

if __name__ == "__main__":
    main()
