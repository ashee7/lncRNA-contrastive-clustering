#!/usr/bin/env python3
# python scripts/01_select_top_pairs_and_transcripts.py --enrichment_tsv 01_motif-loc_dependence/grammar_enrichment_nucleus.tsv --pair_features_csv 01_motif-loc_dependence/pair_features.csv --dist 50 --topn 10 --outdir 01_motif-loc_dependence/top_pairs
import argparse
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enrichment_tsv", required=True, type=Path)
    ap.add_argument("--pair_features_csv", required=True, type=Path)
    ap.add_argument("--dist", type=int, default=50)
    ap.add_argument("--topn", type=int, default=10)
    ap.add_argument("--outdir", required=True, type=Path)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    enr = pd.read_csv(args.enrichment_tsv, sep="\t")
    X = pd.read_csv(args.pair_features_csv, index_col=0)

    enr = enr[enr["dist"] == args.dist].copy()
    enr = enr.sort_values(["q","odds_ratio"], ascending=[True, False]).head(args.topn)

    (args.outdir / "top_pairs.tsv").write_text(enr.to_csv(sep="\t", index=False))
    print(f"[OK] wrote {args.outdir/'top_pairs.tsv'}")

    for feat in enr["feature"].tolist():
        if feat not in X.columns:
            continue
        tids = X.index[X[feat].values > 0].tolist()
        safe = feat.replace("|","_").replace("@<=","_le_")
        out = args.outdir / f"tids_{safe}.txt"
        pd.Series(tids).to_csv(out, index=False, header=False)
        print(f"[OK] {feat}: n={len(tids)} -> {out}")

if __name__ == "__main__":
    main()
