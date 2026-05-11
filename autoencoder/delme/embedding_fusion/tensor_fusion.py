"""
Utility functions and classes to combine embeddings from multiple models
using Tensor Fusion and Cross‑Attention fusion.

This script assumes that you have embeddings for each transcript stored
in CSV files.  Each CSV must contain a first column with the
`transcript_id` and the remaining columns as embedding values.  The
functions below load these files, align the rows by transcript ID and
return PyTorch tensors.  The fusion methods operate on batches of
embeddings and produce fused representations that can be used for
downstream tasks such as clustering or classification.

Tensor Fusion:
  Implements the Tensor Fusion Network (TFN) described by Zadeh et al.
  Each modality vector has a constant 1 appended and an outer product
  across modalities is computed.  The result is flattened into a
  high‑dimensional vector containing unimodal, bimodal and trimodal
  interactions.  The function is implemented generically for an
  arbitrary number of modalities.

Cross Attention Fusion:
  Implements a simple cross‑attention mechanism with a forget gate
  inspired by cross‑modality gated attention methods【704182441292648†L160-L206】.  For each
  pair of modalities, the second modality attends to the first (via
  MultiheadAttention) and the resulting attended representation is
  filtered by a sigmoid gate before being added back to the original
  modality.  A final self‑attention layer merges the three pairwise
  fused features into a single representation.

Requirements:
  - pandas
  - torch (PyTorch)

Example usage:

```
from tensor_cross_fusion import (
    load_embeddings, merge_embeddings,
    tensor_fusion, CrossAttentionFusion
)

# Paths to embedding CSV files
rbp_path = 'rbp_embeddings.csv'
loc_path = 'localization_embeddings.csv'

df_rbp = load_embeddings(rbp_path)
df_loc = load_embeddings(loc_path)

df_merged = merge_embeddings([df_rbp, df_loc])

# Convert to torch tensors
X_rbp = torch.tensor(df_merged['rbp'].to_list(), dtype=torch.float32)
X_loc = torch.tensor(df_merged['localization'].to_list(), dtype=torch.float32)

# Tensor fusion
fused = tensor_fusion([X_rbp, X_loc])

# Cross attention fusion
fusion_model = CrossAttentionFusion(embed_dim=X_rbp.shape[1], num_heads=4)
fused_cross = fusion_model([X_rbp, X_loc])
```
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import List, Iterable, Tuple
import torch
import torch.nn as nn


def load_embeddings(file_path: str, prefix: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    if df.empty or df.shape[1] < 2:
        raise ValueError(f"File {file_path} must contain at least 2 columns (id + embeddings)")
    # First column as index
    df = df.set_index(df.columns[0])
    # Remaining columns as embedding values
    embed_cols = df.columns
    embeddings = df[embed_cols].astype(float).values
    # Convert each row into a list of floats
    series = pd.Series(list(embeddings), index=df.index)
    name = prefix if prefix is not None else file_path.split('/')[-1].split('.')[0]
    return series.to_frame(name=name)


def merge_embeddings(dfs: List[pd.DataFrame]) -> pd.DataFrame:
    if not dfs:
        raise ValueError("No DataFrames provided for merging")
    # Intersect on indices to keep only transcripts present in all
    merged = dfs[0]
    for df in dfs[1:]:
        merged = merged.join(df, how='inner')
    return merged


def tensor_fusion(vectors: List[torch.Tensor]) -> torch.Tensor:
    """Compute the Tensor Fusion representation for a list of modality vectors.
    Each modality tensor must have shape (N, D_i), where N is the number
    of examples and D_i the dimensionality of that modality.  The
    function appends a constant 1 to each modality vector and computes a
    multi‑fold outer product across modalities.  The resulting tensor is
    flattened to shape (N, D_out), where D_out is the product of the
    augmented dimensions.
    """
    if len(vectors) < 2:
        raise ValueError("Tensor fusion requires at least two modalities")
    # Append a constant 1 to each modality (to capture lower‑order terms)
    augmented = [torch.cat([v, torch.ones(v.shape[0], 1, device=v.device)], dim=1) for v in vectors]
    # Start the result as the first modality
    result = augmented[0]
    for v in augmented[1:]:
        # Compute outer product along the feature dimension and flatten
        # result has shape (N, d1*...*dk), v has shape (N, dk+1)
        result = torch.einsum('bi,bj->bij', result, v).reshape(result.shape[0], -1)
    return result


class CrossAttentionFusion(nn.Module):
    """
    Cross‑attention fusion with a forget gate.

    For a set of modality embeddings, this module computes pairwise
    cross‑attention interactions and filters them via a forget gate
    inspired by CMGA.  The filtered interactions are added back to
    the original modality via a residual connection.  After computing
    interactions for each pair, the three resulting vectors are passed
    through a multi‑head self‑attention (transformer encoder) layer and
    the outputs are concatenated to form the fused representation.

    """
    def __init__(self, embed_dim: int, num_heads: int = 4, ff_dim: int = 128):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        # Multi‑head attention for cross‑attention (query from modality j, key/value from modality i)
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        # Gate to filter cross‑attention output.  Input size is 2*embed_dim
        self.fc_gate = nn.Linear(2 * embed_dim, embed_dim)
        # Transformer encoder for final fusion of the three pairwise outputs
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, modalities: List[torch.Tensor]) -> torch.Tensor:
        """Fuse a list of modality embeddings using cross‑attention.

        Args:
            modalities: List of tensors each of shape (N, D) (N examples,
                       D feature dimension).  There should be at least two
                       modalities.

        Returns:
            Tensor of shape (N, len(pairs) * D) representing fused features.
        """
        if len(modalities) < 2:
            raise ValueError("CrossAttentionFusion requires at least two modalities")
        # Ensure modalities are a list of 2D tensors (N, D)
        batch_size = modalities[0].shape[0]
        pairs = []
        # Compute cross attention for each ordered pair (i, j) with i != j
        for i in range(len(modalities)):
            for j in range(len(modalities)):
                if i == j:
                    continue
                z_i = modalities[i]
                z_j = modalities[j]
                # Cross‑attention: queries from z_j, keys/values from z_i
                # Add sequence dimension of 1 for MultiheadAttention
                query = z_j.unsqueeze(1)  # (N, 1, D)
                key = z_i.unsqueeze(1)    # (N, 1, D)
                value = z_i.unsqueeze(1)  # (N, 1, D)
                attn_output, _ = self.mha(query, key, value)  # (N, 1, D)
                attn_output = attn_output.squeeze(1)  # (N, D)
                # Forget gate: f = sigmoid(W_f [attn_output || z_j])
                gate_input = torch.cat([attn_output, z_j], dim=1)  # (N, 2D)
                f = torch.sigmoid(self.fc_gate(gate_input))  # (N, D)
                # Filter cross‑attention and add residual connection
                h = z_j + attn_output * f  # (N, D)
                pairs.append(h)
        # Stack pairwise fused features into a sequence for transformer
        fused_seq = torch.stack(pairs, dim=1)  # (N, num_pairs, D)
        # Apply transformer encoder to allow interactions among pairs
        fused_out = self.transformer(fused_seq)  # (N, num_pairs, D)
        # Flatten across the pair dimension
        fused_out = fused_out.reshape(batch_size, -1)  # (N, num_pairs * D)
        return fused_out


if __name__ == "__main__":
    pass