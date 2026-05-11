#!/usr/bin/env python3
# python scripts/01_plot_peak_pair_distance.py --intervals_tsv 01_motif-loc_dependence/peaks_intervals.tsv --outdir 01_motif-loc_dependence/dist_plots --thresholds 25,50,75,100
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

def centers(df):
    return ((df["start"].values + df["end"].values) / 2.0).astype(float)

def min_pair_distance(a_centers, b_centers):
    # returns min |a-b|
    if len(a_centers) == 0 or len(b_centers) == 0:
        return None
    ac = a_centers[:, None]
    bc = b_centers[None, :]
    return float(np.min(np.abs(ac - bc)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intervals_tsv", required=True, type=Path,
                    help="TSV with columns: transcript_id, rbp, start, end (score optional)")
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--max_dist", type=int, default=2000,
                    help="cap distances to avoid huge tails in plot")
    ap.add_argument("--thresholds", default="25,50,75,100")
    ap.add_argument("--min_rbps_per_transcript", type=int, default=2)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    thresholds = [int(x) for x in args.thresholds.split(",") if x.strip()]

    iv = pd.read_csv(args.intervals_tsv, sep="\t")
    required = {"transcript_id","rbp","start","end"}
    if not required.issubset(iv.columns):
        raise ValueError(f"intervals_tsv must contain {required}; got {set(iv.columns)}")

    dist_rows = []
    # Compute min distances per transcript per pair
    for tid, sub in iv.groupby("transcript_id"):
        rbps = sorted(sub["rbp"].unique().tolist())
        if len(rbps) < args.min_rbps_per_transcript:
            continue

        rbp2centers = {}
        for rbp, rsub in sub.groupby("rbp"):
            rbp2centers[rbp] = centers(rsub)

        for a,b in combinations(rbps, 2):
            d = min_pair_distance(rbp2centers[a], rbp2centers[b])
            if d is None:
                continue
            if d > args.max_dist:
                continue
            dist_rows.append((tid, a, b, d))

    dist_df = pd.DataFrame(dist_rows, columns=["transcript_id","rbp_a","rbp_b","min_dist"])
    out_tsv = args.outdir / "pair_min_distances.tsv"
    dist_df.to_csv(out_tsv, sep="\t", index=False)
    print(f"[OK] wrote {out_tsv} rows={len(dist_df)}")

    if len(dist_df) == 0:
        print("[WARN] No distances computed (check input / min_rbps_per_transcript).")
        return

    dists = dist_df["min_dist"].values.astype(float)

    # Percentiles

    p5,p25,p50, p95, p99 = np.percentile(dists, [5,25, 50, 95,99])
    (args.outdir / "distance_percentiles.txt").write_text(
        f"p5\t{p5}\n"
        f"p25\t{p25}\n"
        f"p50\t{p50}\n"
        f"p95\t{p95}\n"
        f"n\t{len(dists)}\n"
    )
    print(f"[OK] p5={p5:.2f} p25={p25:.2f} p50={p50:.2f} p95={p95:.2f} p99={p99:.2f}")

    # Density histplot (counts histogram; optionally normalize)
    # Percentiles to mark
    percentiles = [5,25,50, 75, 95]
    perc_vals = np.percentile(dists, percentiles)
    colors = ["tab:pink", "tab:green", "tab:orange", "tab:red","tab:gray"]


    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(7, 5))

    # Histogram
    ax.hist(
        dists,
        bins=80,
        density=True,
        edgecolor="black",
        alpha=0.8
    )

    # Percentile lines with different colors
    for p, v, c in zip(percentiles, perc_vals, colors):
        ax.axvline(
            v,
            linestyle="-",
            linewidth=1.5,
            color=c,
            label=f"{p}th percentile = {int(v):,}"
        )

    # Labels & title
    ax.set_xlabel("Minimum distance between RBP peak pairs (nt)")
    ax.set_ylabel("Density")  
    ax.set_title("RBP peak-pair distances")
    ax.legend(frameon=False)

    plt.tight_layout()
    p_hist = args.outdir / "hist_min_dist_with_percentiles.png"
    plt.savefig(p_hist, dpi=300)
    plt.close()
    print(f"[OK] saved {p_hist}")


    # Barplot: number of peak pairs under thresholds
    counts = []
    for i, t in enumerate(thresholds):
        if i == 0:
            counts.append(int(np.sum(dists < t)))
        else:
            counts.append(int(np.sum(dists < t)) - int(np.sum(dists < thresholds[i-1])))

    # x-axis labels as ranges
    x_labels = []
    for i, t in enumerate(thresholds):
        if i == 0:
            x_labels.append(f"< {t}")
        else:
            x_labels.append(f"{thresholds[i-1]}–{t}")

    total = len(dists)  # total number of peak pairs (distances)
    pct = [(c / total * 100.0) if total > 0 else 0.0 for c in counts]

    plt.figure(figsize=(6,4))
    bars = plt.bar(x_labels, counts)

    # Annotate percentages on bars
    for bar, p in zip(bars, pct):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{p:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10
        )

    plt.title("RBP peak-pair minimum distance distribution (binned)")
    plt.xlabel("Distance range (nt)")
    plt.ylabel("Pair count")  # keep counts on y-axis, % is annotated
    plt.tight_layout()

    p_bar = args.outdir / "bar_count_under_thresholds.png"
    plt.savefig(p_bar, dpi=300)
    plt.close()
    print(f"[OK] saved {p_bar}")


if __name__ == "__main__":
    main()
