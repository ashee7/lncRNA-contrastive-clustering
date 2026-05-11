#!/usr/bin/env python3
# python scripts/01_build_pair_distance_features.py --intervals_tsv 01_motif-loc_dependence/peaks_intervals.tsv --dist_bins 25,50,75,100 --min_rbp_prevalence 20 --out_csv 01_motif-loc_dependence/pair_features.csv
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import combinations_with_replacement

def center(start, end):
    return (start + end) / 2.0

def count_close_pairs(a_centers, b_centers, max_dist):
    if len(a_centers) == 0 or len(b_centers) == 0:
        return 0
    ac = np.asarray(a_centers)[:, None]
    bc = np.asarray(b_centers)[None, :]
    return int(np.sum(np.abs(ac - bc) <= max_dist))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intervals_tsv", required=True, type=Path)
    ap.add_argument("--dist_bins", default="25,50,100")
    ap.add_argument("--min_rbp_prevalence", type=int, default=20)
    ap.add_argument("--out_csv", required=True, type=Path)
    args = ap.parse_args()

    bins = sorted({int(x) for x in args.dist_bins.split(",") if x.strip()})

    iv = pd.read_csv(args.intervals_tsv, sep="\t")
    iv["center"] = (iv["start"].values + iv["end"].values) / 2.0

    # prevalence filter: RBPs that appear in >= min_rbp_prevalence transcripts
    prev = iv.groupby("rbp")["transcript_id"].nunique().sort_values(ascending=False)
    keep = set(prev[prev >= args.min_rbp_prevalence].index.tolist())
    iv = iv[iv["rbp"].isin(keep)].copy()
    print(f"[INFO] keep RBPs={len(keep)} (min prevalence={args.min_rbp_prevalence})")

    # build dict: tid -> rbp -> centers list
    tid_groups = {}
    for tid, sub in iv.groupby("transcript_id"):
        rbp_map = {}
        for rbp, rsub in sub.groupby("rbp"):
            rbp_map[rbp] = rsub["center"].astype(float).tolist()
        tid_groups[tid] = rbp_map

    rows, idx = [], []
    for tid, rbp_map in tid_groups.items():
        rbps = sorted(rbp_map.keys())
        if not rbps:
            continue
        feat = {}
        for a, b in combinations_with_replacement(rbps, 2):
            ac = rbp_map[a]
            bc = rbp_map[b]
            for d in bins:
                feat[f"{a}|{b}@<={d}"] = count_close_pairs(ac, bc, d)
        rows.append(feat)
        idx.append(tid)

    df = pd.DataFrame(rows, index=idx).fillna(0).astype(int)
    df.index.name = "transcript_id"
    df.to_csv(args.out_csv)
    print(f"[OK] wrote {args.out_csv} shape={df.shape}")

if __name__ == "__main__":
    main()
