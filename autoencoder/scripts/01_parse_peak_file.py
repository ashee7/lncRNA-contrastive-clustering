#!/usr/bin/env python3
#python scripts/01_parse_peak_file.py --in_txt ../data/RBPs/ENCORE/peak_mapping/mapped_peaks_GENCODE.v45/K562_peaks_list_ENCORE.non_coding.txt --out_tsv 01_motif-loc_dependence/peaks_intervals.tsv
import argparse
import re
from pathlib import Path
import pandas as pd

# Matches: RBP:529-575:3.67 
PEAK_RE = re.compile(r"(?P<rbp>[^:\s]+):(?P<start>\d+)-(?P<end>\d+)(?::(?P<score>[-+]?[\d.]+(?:e[-+]?\d+)?))?")

def normalize_lines(raw: str):
    """
    Your example shows line breaks mid-record.
    We treat lines that do NOT start with ENST as continuation of previous record.
    """
    out = []
    cur = ""
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("ENST"):
            if cur:
                out.append(cur)
            cur = line
        else:
            cur += " " + line
    if cur:
        out.append(cur)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_txt", required=True, type=Path)
    ap.add_argument("--out_tsv", required=True, type=Path)
    args = ap.parse_args()

    raw = args.in_txt.read_text()
    lines = normalize_lines(raw)

    rows = []
    for ln in lines:
        # transcript_id is first token
        tid = ln.split()[0]
        transcript_type = ln.split()[4]
        if transcript_type!='lncRNA':
            continue
        for m in PEAK_RE.finditer(ln):
            rbp = m.group("rbp")
            start = int(m.group("start"))
            end = int(m.group("end"))
            score = m.group("score")
            score = float(score) if score is not None else None
            rows.append((tid, rbp, start, end, score))

    df = pd.DataFrame(rows, columns=["transcript_id", "rbp", "start", "end", "score"])
    df.to_csv(args.out_tsv, sep="\t", index=False)
    print(f"[OK] wrote {args.out_tsv} rows={len(df)} | tids={df['transcript_id'].nunique()} | rbps={df['rbp'].nunique()}")

if __name__ == "__main__":
    main()
