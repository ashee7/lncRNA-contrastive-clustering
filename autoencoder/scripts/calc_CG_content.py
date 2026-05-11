#!/usr/bin/env python3
"""
lncRNA_CG_stats_from_list.py

Filter transcripts using a CSV/TSV file that contains a column called:
    transcript_id

Then compute:
- GC%, C%, G%
- CpG count
- CpG dinucleotide %
- CpG per kb
- Expected CpG
- CpG observed/expected (O/E)
- CpG enrichment ratio
- Full summary statistics

Outputs:
- Per-transcript TSV sorted by CpG_dinuc_percent
- Global statistics summary TXT
"""

from Bio import SeqIO
import math
import statistics as stats
import pandas as pd
from pathlib import Path

# =========================
# HARD-CODE PATHS
# =========================

FASTA_IN = "/home/pi/mahajana/data/RBPs/ENCORE/autoencoder/data/gencode.v45.transcripts.fa"    
ID_TABLE = "contrastive_out3/clustering/affinity_propagation_out/best/detailed_cluster_labels.tsv"    
OUT_TSV  = "lncRNA_cg_percent.tsv"   
OUT_SUM  = "lncRNA_cpg_summary.txt"  
# =========================
# Load transcript list
# =========================
ext = Path(ID_TABLE).suffix.lower()
if ext == ".csv":
    id_df = pd.read_csv(ID_TABLE)
elif ext in [".tsv", ".txt"]:
    id_df = pd.read_csv(ID_TABLE, sep="\t")
else:
    raise ValueError("ID_TABLE must be .csv or .tsv")

if "transcript_id" not in id_df.columns:
    raise ValueError("ID_TABLE must contain column: transcript_id")

VALID_IDS = set(id_df["transcript_id"].astype(str))
print(f"[INFO] Loaded {len(VALID_IDS)} transcript IDs")

# =========================
# Utility functions
# =========================

def safe_div(a, b):
    return a / b if b not in (0, 0.0) else float("nan")

def percentile(sorted_vals, p):
    if not sorted_vals:
        return float("nan")
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    r = (p / 100) * (n - 1)
    lo, hi = int(math.floor(r)), int(math.ceil(r))
    if lo == hi:
        return float(sorted_vals[lo])
    return sorted_vals[lo] * (1 - (r - lo)) + sorted_vals[hi] * (r - lo)

def summarize(vals):
    clean = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
    if not clean:
        return None
    clean.sort()
    return {
        "n": len(clean),
        "mean": stats.fmean(clean),
        "median": stats.median(clean),
        "std": stats.pstdev(clean) if len(clean) > 1 else 0.0,
        "min": clean[0],
        "q1": percentile(clean, 25),
        "q3": percentile(clean, 75),
        "iqr": percentile(clean, 75) - percentile(clean, 25),
        "p5": percentile(clean, 5),
        "p95": percentile(clean, 95),
        "max": clean[-1],
    }

def cg_metrics(seq):
    s = seq.upper()
    L = len(s)
    A, C, G, T = s.count("A"), s.count("C"), s.count("G"), s.count("T")

    CpG = sum(1 for i in range(L - 1) if s[i] == "C" and s[i + 1] == "G")
    dinuc = max(L - 1, 1)

    GC = C + G
    pC = safe_div(C, L)
    pG = safe_div(G, L)

    CpG_pct = 100 * safe_div(CpG, dinuc)
    CpG_kb = 1000 * safe_div(CpG, L)
    Exp_CpG = safe_div(C * G, L)
    CpG_OE = safe_div(CpG, Exp_CpG)
    Exp_pct = 100 * (pC * pG)
    Enrich = safe_div(CpG_pct, Exp_pct)

    return {
        "length": L,
        "A": A, "C": C, "G": G, "T": T,
        "GC_percent": 100 * safe_div(GC, L),
        "C_percent": 100 * safe_div(C, L),
        "G_percent": 100 * safe_div(G, L),
        "CpG_count": CpG,
        "CpG_dinuc_percent": CpG_pct,
        "CpG_per_kb": CpG_kb,
        "Expected_CpG": Exp_CpG,
        "CpG_OE": CpG_OE,
        "Expected_CpG_percent": Exp_pct,
        "CpG_enrichment": Enrich
    }

# =========================
# Main
# =========================
rows = []
total = 0
kept = 0
bases = 0

for rec in SeqIO.parse(FASTA_IN, "fasta"):
    total += 1
    recid = rec.id
    tid = recid.split('|')[0]
    if tid not in VALID_IDS:
        continue

    kept += 1
    seq = str(rec.seq)
    m = cg_metrics(seq)
    bases += m["length"]

    rows.append({
        "transcript_id": tid,
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in m.items()},
        "header": rec.description
    })

# Sort by CpG dinucleotide %
rows.sort(key=lambda x: (x["CpG_dinuc_percent"], x["length"]), reverse=True)

# Write per-transcript TSV
pd.DataFrame(rows).to_csv(OUT_TSV, sep="\t", index=False)

# Global summaries
lengths = [r["length"] for r in rows]
cpg = [r["CpG_dinuc_percent"] for r in rows]
oe = [r["CpG_OE"] for r in rows]
gc = [r["GC_percent"] for r in rows]

with open(OUT_SUM, "w") as f:
    f.write(f"Total FASTA records: {total}\n")
    f.write(f"Filtered transcripts: {kept}\n")
    f.write(f"Total bases: {bases}\n\n")

    for name, vec in [
        ("Length", lengths),
        ("GC%", gc),
        ("CpG_dinuc_percent", cpg),
        ("CpG_OE", oe)
    ]:
        s = summarize(vec)
        f.write(f"{name}: {s}\n")

print(f"[DONE] Parsed={total} | Kept={kept}")
print(f"[WROTE] {OUT_TSV}")
print(f"[WROTE] {OUT_SUM}")
