"""
Script to perform tensor fusion and cross‑attention fusion on RNA
embedding data.

This script loads embeddings from CSV files (RBP binding, localization,
and optionally secondary structure), aligns them by transcript ID, and
computes two types of fused representations:

1. **Tensor fusion**: the high‑dimensional outer product of the
   modality embeddings, capturing unimodal, bimodal and (if present)
   trimodal interactions.

2. **Cross‑attention fusion (CMGA‑style)**: pairwise cross‑attention
   interactions filtered by a forget gate and combined via a
   transformer encoder.

Usage example:

```
python run_fusion.py --rbp rbp_embeddings.csv --loc localization_embeddings.csv \
                     --struct structure_embeddings.csv \
                     --output_prefix fused
```

This will produce two CSV files, `fused_tensor.csv` and
`fused_cross.csv`, containing the tensor‑fusion and cross‑attention
fusion outputs respectively, with transcript IDs as the index.  If
only two modalities are provided (RBP and localization), the script
still works.

Dependencies:
  - pandas
  - numpy
  - torch
  - tensor_cross_fusion.py (must be in the same directory or PYTHONPATH)
"""

import argparse
import pandas as pd
import numpy as np
import torch

from tensor_cross_fusion import (
    load_embeddings,
    merge_embeddings,
    tensor_fusion,
    CrossAttentionFusion,
)


def main(args: argparse.Namespace) -> None:
    # Load embeddings from CSV files.  Missing modalities can be None.
    dfs = []
    if args.rbp:
        dfs.append(load_embeddings(args.rbp, prefix='rbp'))
    if args.loc:
        dfs.append(load_embeddings(args.loc, prefix='loc'))
    if args.struct:
        dfs.append(load_embeddings(args.struct, prefix='struct'))
    if not dfs or len(dfs) < 2:
        raise ValueError("At least two modalities are required for fusion.")

    # Merge embeddings on transcript IDs
    df_merged = merge_embeddings(dfs)

    # Convert each modality column to a PyTorch tensor
    modality_tensors = []
    for col in df_merged.columns:
        # Each cell is a list of floats; stack them into a 2D array
        arr = np.stack(df_merged[col].to_list())
        modality_tensors.append(torch.tensor(arr, dtype=torch.float32))

    # Compute tensor fusion
    fused_tensor = tensor_fusion(modality_tensors)
    # Save tensor fusion output
    tensor_df = pd.DataFrame(fused_tensor.numpy(), index=df_merged.index)
    tensor_output_path = f"{args.output_prefix}_tensor.csv"
    tensor_df.to_csv(tensor_output_path)
    print(f"Tensor fusion output saved to {tensor_output_path}")

    # Compute cross attention fusion
    embed_dim = modality_tensors[0].shape[1]
    # Initialize fusion model
    caf_model = CrossAttentionFusion(embed_dim=embed_dim, num_heads=args.num_heads)
    # Put model in eval mode (no dropout; not training here)
    caf_model.eval()
    with torch.no_grad():
        fused_cross = caf_model(modality_tensors)
    # Save cross attention fusion output
    cross_df = pd.DataFrame(fused_cross.numpy(), index=df_merged.index)
    cross_output_path = f"{args.output_prefix}_cross.csv"
    cross_df.to_csv(cross_output_path)
    print(f"Cross‑attention fusion output saved to {cross_output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fuse RNA embeddings using tensor fusion and cross attention.")
    parser.add_argument("--rbp", help="Path to CSV file containing RBP binding embeddings.")
    parser.add_argument("--loc", help="Path to CSV file containing localization embeddings.")
    parser.add_argument("--struct", default=None, help="Path to CSV file containing secondary structure embeddings (optional).")
    parser.add_argument("--num-heads", type=int, default=4, help="Number of attention heads for cross attention.")
    parser.add_argument("--output-prefix", default="fused", help="Prefix for output CSV files.")
    args = parser.parse_args()
    main(args)