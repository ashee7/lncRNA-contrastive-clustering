#!/usr/bin/env python3
"""
Tri-modal Cross-Attention Fusion Trainer (RBP + Localization + Structure)

End-to-end features:
- Uses your fixed train/val/test splits (splits.csv).
- Treats label == unknown_label (default "ENST") as UNLABELED:
  * excluded from supervised loss
  * excluded from val/test metrics
  * still predicted during final inference
- Random hyperparameter search (HPO) across trials.
- Early stopping within each trial on labeled VAL macro-F1.
- Data augmentation in embedding space: L2 normalize, Gaussian noise, modality dropout, MixUp.
- Optional pseudo-label fine-tuning on UNLABELED TRAIN rows (confidence threshold).
- Detailed logging: epoch metrics, gradient norms, attention entropy/max, ablations.

Outputs in --outdir:
- train.log
- trials.csv
- best.pt (checkpoint + label classes + best hparams)
- best_config.json
- eval_test.json (if labeled test exists)
- predictions_all.tsv (predictions for ALL transcripts, including unknown ENST)
- best_pseudolabel.pt (if pseudo-labeling used)

Assumptions:
- Each embeddings CSV has first column transcript_id, remaining columns are float features.
- Labels file contains transcript_id + label column (default 'label').
- Splits file contains transcript_id + split in {train,val,test} (case-insensitive).
"""

import argparse
import json
import logging
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader


# ----------------------------- Logging -----------------------------

def setup_logger(outdir: Path) -> logging.Logger:
    outdir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("fusion")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    fh = logging.FileHandler(outdir / "train.log")
    sh.setFormatter(fmt)
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


# ----------------------------- Reproducibility -----------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------- IO helpers -----------------------------

def read_embed_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "transcript_id"})
    df["transcript_id"] = df["transcript_id"].astype(str)
    return df

def read_labels_table(path: Path, label_col: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python")
    if "transcript_id" not in df.columns:
        df = df.rename(columns={df.columns[0]: "transcript_id"})
    if label_col not in df.columns:
        raise ValueError(f"labels file must contain column '{label_col}'. Columns={df.columns.tolist()}")
    df["transcript_id"] = df["transcript_id"].astype(str)
    df[label_col] = df[label_col].astype(str)
    return df

def read_splits_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "transcript_id" not in df.columns:
        df = df.rename(columns={df.columns[0]: "transcript_id"})
    if "split" not in df.columns:
        raise ValueError(f"splits file must contain 'split' column. Columns={df.columns.tolist()}")
    df["transcript_id"] = df["transcript_id"].astype(str)
    df["split"] = df["split"].astype(str).str.lower().str.strip()
    return df[["transcript_id", "split"]]


# ----------------------------- Metrics -----------------------------

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> Dict[str, float]:
    model.eval()
    ys, ps = [], []
    for batch in loader:
        logits = model(batch["rbp"].to(device), batch["loc"].to(device), batch["struct"].to(device))
        pred = logits.argmax(dim=1)
        ys.append(batch["y"].cpu().numpy())
        ps.append(pred.cpu().numpy())
    y_true = np.concatenate(ys) if ys else np.array([], dtype=np.int64)
    y_pred = np.concatenate(ps) if ps else np.array([], dtype=np.int64)
    if y_true.size == 0:
        return {"acc": float("nan"), "macro_f1": float("nan"), "micro_f1": float("nan")}
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro")),
    }

@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: str) -> Tuple[np.ndarray, List[str]]:
    model.eval()
    probs_all = []
    tids_all: List[str] = []
    for batch in loader:
        logits = model(batch["rbp"].to(device), batch["loc"].to(device), batch["struct"].to(device))
        probs = F.softmax(logits, dim=1).cpu().numpy()
        probs_all.append(probs)
        tids_all.extend(batch["tid"])
    probs_all = np.concatenate(probs_all, axis=0) if probs_all else np.zeros((0, 0), dtype=np.float32)
    return probs_all, tids_all


# ----------------------------- Class weights -----------------------------

def class_weights(y: np.ndarray) -> torch.Tensor:
    classes, cnt = np.unique(y, return_counts=True)
    w = np.zeros(int(classes.max()) + 1, dtype=np.float32)
    for c, n in zip(classes, cnt):
        w[int(c)] = 1.0 / max(int(n), 1)
    w = w / max(w.mean(), 1e-12)
    return torch.tensor(w, dtype=torch.float32)


# ----------------------------- Gradient norm diagnostics -----------------------------

def _param_grad_l2(p: torch.nn.Parameter) -> float:
    if p.grad is None:
        return 0.0
    return float(p.grad.detach().float().norm(2).item())

def module_grad_norm(module: nn.Module) -> float:
    s2 = 0.0
    for p in module.parameters(recurse=True):
        g = _param_grad_l2(p)
        s2 += g * g
    return float(math.sqrt(s2))

def grad_breakdown(model: "TriModalCrossAttentionFusion") -> Dict[str, float]:
    out: Dict[str, float] = {}
    out["grad_tok_rbp"] = module_grad_norm(model.rbp_tok)
    out["grad_tok_loc"] = module_grad_norm(model.loc_tok)
    out["grad_tok_struct"] = module_grad_norm(model.struct_tok)

    g_rbp = 0.0
    g_loc = 0.0
    g_struct = 0.0
    for layer in model.layers:
        g_rbp += module_grad_norm(layer["rbp_from_loc"]) + module_grad_norm(layer["rbp_from_struct"])
        g_loc += module_grad_norm(layer["loc_from_rbp"]) + module_grad_norm(layer["loc_from_struct"])
        g_struct += module_grad_norm(layer["struct_from_rbp"]) + module_grad_norm(layer["struct_from_loc"])
    out["grad_update_rbp"] = g_rbp
    out["grad_update_loc"] = g_loc
    out["grad_update_struct"] = g_struct

    eps = 1e-12
    out["ratio_tok_rbp_over_loc"] = out["grad_tok_rbp"] / (out["grad_tok_loc"] + eps)
    out["ratio_tok_rbp_over_struct"] = out["grad_tok_rbp"] / (out["grad_tok_struct"] + eps)
    out["ratio_update_rbp_over_loc"] = out["grad_update_rbp"] / (out["grad_update_loc"] + eps)
    out["ratio_update_rbp_over_struct"] = out["grad_update_rbp"] / (out["grad_update_struct"] + eps)
    return out


# ----------------------------- Dataset (augmentation-friendly) -----------------------------

class FusionDataset(Dataset):
    def __init__(
        self,
        X_rbp: np.ndarray,
        X_loc: np.ndarray,
        X_struct: np.ndarray,
        y: Optional[np.ndarray],
        tids: List[str],
        train: bool,
        normalize: bool,
        noise_std: float,
        modality_dropout: float,
        mixup_alpha: float,
        num_classes: int,
    ):
        self.X_rbp = X_rbp
        self.X_loc = X_loc
        self.X_struct = X_struct
        self.y = y  # can be None for inference
        self.tids = tids

        self.train = train
        self.normalize = normalize
        self.noise_std = noise_std
        self.modality_dropout = modality_dropout
        self.mixup_alpha = mixup_alpha
        self.num_classes = num_classes

    def __len__(self) -> int:
        return self.X_rbp.shape[0]

    def __getitem__(self, i: int) -> Dict:
        r = torch.from_numpy(self.X_rbp[i])
        l = torch.from_numpy(self.X_loc[i])
        s = torch.from_numpy(self.X_struct[i])

        if self.normalize:
            r = F.normalize(r, p=2, dim=0)
            l = F.normalize(l, p=2, dim=0)
            s = F.normalize(s, p=2, dim=0)

        y = None
        if self.y is not None:
            y = int(self.y[i])

        if self.train:
            if self.noise_std > 0:
                r = r + torch.randn_like(r) * self.noise_std
                l = l + torch.randn_like(l) * self.noise_std
                s = s + torch.randn_like(s) * self.noise_std

            if self.modality_dropout > 0:
                if random.random() < self.modality_dropout:
                    r = torch.zeros_like(r)
                if random.random() < self.modality_dropout:
                    l = torch.zeros_like(l)
                if random.random() < self.modality_dropout:
                    s = torch.zeros_like(s)

            if self.mixup_alpha > 0 and self.y is not None:
                j = random.randrange(0, len(self))
                lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))

                r2 = torch.from_numpy(self.X_rbp[j])
                l2 = torch.from_numpy(self.X_loc[j])
                s2 = torch.from_numpy(self.X_struct[j])

                if self.normalize:
                    r2 = F.normalize(r2, p=2, dim=0)
                    l2 = F.normalize(l2, p=2, dim=0)
                    s2 = F.normalize(s2, p=2, dim=0)

                r = lam * r + (1 - lam) * r2
                l = lam * l + (1 - lam) * l2
                s = lam * s + (1 - lam) * s2

                y2 = int(self.y[j])
                y_one = torch.zeros(self.num_classes, dtype=torch.float32)
                y_one[y] = 1.0
                y_two = torch.zeros(self.num_classes, dtype=torch.float32)
                y_two[y2] = 1.0
                y_soft = lam * y_one + (1 - lam) * y_two
                return {"rbp": r, "loc": l, "struct": s, "y_soft": y_soft, "tid": self.tids[i]}

        if y is None:
            return {"rbp": r, "loc": l, "struct": s, "tid": self.tids[i]}
        return {"rbp": r, "loc": l, "struct": s, "y": torch.tensor(y, dtype=torch.long), "tid": self.tids[i]}


def make_loader(ds: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False, num_workers=0)


# ----------------------------- Model: Tri-modal cross-attention -----------------------------

class TokenizerMLP(nn.Module):
    def __init__(self, d_in: int, d_model: int, n_tokens: int, dropout: float):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.net = nn.Sequential(
            nn.Linear(d_in, n_tokens * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        return self.net(x).view(B, self.n_tokens, self.d_model)

class CrossAttnBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float, ffn_mult: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_mult * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(d_model)

        self.last_entropy: Optional[float] = None
        self.last_max: Optional[float] = None

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        ctx, w = self.attn(q, kv, kv, need_weights=True)
        p = w.clamp_min(1e-9)
        self.last_entropy = float((-p * p.log()).sum(dim=-1).mean().item())
        self.last_max = float(w.max().item())

        x = self.ln1(q + ctx)
        x = self.ln2(x + self.ffn(x))
        return x

class TriModalCrossAttentionFusion(nn.Module):
    def __init__(
        self,
        d_rbp: int,
        d_loc: int,
        d_struct: int,
        n_classes: int,
        d_model: int,
        n_tokens: int,
        num_heads: int,
        dropout: float,
        n_layers: int,
        cls_hidden: int,
    ):
        super().__init__()
        self.rbp_tok = TokenizerMLP(d_rbp, d_model, n_tokens, dropout)
        self.loc_tok = TokenizerMLP(d_loc, d_model, n_tokens, dropout)
        self.struct_tok = TokenizerMLP(d_struct, d_model, n_tokens, dropout)

        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleDict({
                "rbp_from_loc": CrossAttnBlock(d_model, num_heads, dropout),
                "loc_from_rbp": CrossAttnBlock(d_model, num_heads, dropout),
                "rbp_from_struct": CrossAttnBlock(d_model, num_heads, dropout),
                "struct_from_rbp": CrossAttnBlock(d_model, num_heads, dropout),
                "loc_from_struct": CrossAttnBlock(d_model, num_heads, dropout),
                "struct_from_loc": CrossAttnBlock(d_model, num_heads, dropout),
            }))

        self.classifier = nn.Sequential(
            nn.Linear(3 * d_model, cls_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cls_hidden, n_classes),
        )

    @staticmethod
    def pool_mean(x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1)

    def forward(self, rbp: torch.Tensor, loc: torch.Tensor, struct: torch.Tensor) -> torch.Tensor:
        R = self.rbp_tok(rbp)
        L = self.loc_tok(loc)
        S = self.struct_tok(struct)

        for layer in self.layers:
            R = layer["rbp_from_loc"](R, L)
            L = layer["loc_from_rbp"](L, R)

            R = layer["rbp_from_struct"](R, S)
            S = layer["struct_from_rbp"](S, R)

            L = layer["loc_from_struct"](L, S)
            S = layer["struct_from_loc"](S, L)

        fused = torch.cat([self.pool_mean(R), self.pool_mean(L), self.pool_mean(S)], dim=1)
        return self.classifier(fused)

    def get_attn_stats(self) -> Dict[str, float]:
        ents, mxs = [], []
        for layer in self.layers:
            for blk in layer.values():
                if blk.last_entropy is not None:
                    ents.append(blk.last_entropy)
                if blk.last_max is not None:
                    mxs.append(blk.last_max)
        out: Dict[str, float] = {}
        if ents:
            out["attn_entropy_mean"] = float(np.mean(ents))
            out["attn_entropy_min"] = float(np.min(ents))
            out["attn_entropy_max"] = float(np.max(ents))
        if mxs:
            out["attn_max_mean"] = float(np.mean(mxs))
            out["attn_max_min"] = float(np.min(mxs))
            out["attn_max_max"] = float(np.max(mxs))
        return out


# ----------------------------- HPO -----------------------------

@dataclass
class HParams:
    d_model: int
    n_tokens: int
    num_heads: int
    dropout: float
    n_layers: int
    cls_hidden: int
    lr: float
    weight_decay: float
    batch_size: int

def sample_hparams(rng: random.Random) -> HParams:
    d_model = rng.choice([64, 128, 256])
    n_tokens = rng.choice([2, 4, 6])
    num_heads = 1
    dropout = rng.choice([0.05, 0.1, 0.2, 0.3])
    n_layers = rng.choice([1, 2])
    cls_hidden = rng.choice([128, 256, 512])
    lr = 10 ** rng.uniform(-4.3, -3.0)
    weight_decay = 10 ** rng.uniform(-6.0, -2.8)
    batch_size = rng.choice([16, 32, 64])
    return HParams(d_model, n_tokens, num_heads, dropout, n_layers, cls_hidden, lr, weight_decay, batch_size)


# ----------------------------- Training -----------------------------

def weighted_ce_loss(logits: torch.Tensor, y: torch.Tensor, class_w: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, y, weight=class_w)

def soft_ce_loss(logits: torch.Tensor, y_soft: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=1)
    return -(y_soft * logp).sum(dim=1).mean()

def train_one_trial(
    logger: logging.Logger,
    hp: HParams,
    seed: int,
    device: str,
    Xr_tr: np.ndarray, Xl_tr: np.ndarray, Xs_tr: np.ndarray, y_tr: np.ndarray, tids_tr: List[str],
    Xr_va: np.ndarray, Xl_va: np.ndarray, Xs_va: np.ndarray, y_va: np.ndarray, tids_va: List[str],
    n_classes: int,
    max_epochs: int,
    patience: int,
    grad_log_batches: int,
    log_attn_every: int,
    normalize: bool,
    noise_std: float,
    modality_dropout: float,
    mixup_alpha: float,
) -> Tuple[Dict[str, float], Dict[str, float], Dict]:
    set_seed(seed)

    tr_ds = FusionDataset(
        Xr_tr, Xl_tr, Xs_tr, y_tr, tids_tr,
        train=True, normalize=normalize,
        noise_std=noise_std, modality_dropout=modality_dropout,
        mixup_alpha=mixup_alpha, num_classes=n_classes
    )
    va_ds = FusionDataset(
        Xr_va, Xl_va, Xs_va, y_va, tids_va,
        train=False, normalize=normalize,
        noise_std=0.0, modality_dropout=0.0,
        mixup_alpha=0.0, num_classes=n_classes
    )

    tr_loader = make_loader(tr_ds, hp.batch_size, shuffle=True)
    va_loader = make_loader(va_ds, hp.batch_size, shuffle=False)

    model = TriModalCrossAttentionFusion(
        d_rbp=Xr_tr.shape[1],
        d_loc=Xl_tr.shape[1],
        d_struct=Xs_tr.shape[1],
        n_classes=n_classes,
        d_model=hp.d_model,
        n_tokens=hp.n_tokens,
        num_heads=hp.num_heads,
        dropout=hp.dropout,
        n_layers=hp.n_layers,
        cls_hidden=hp.cls_hidden,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
    class_w = class_weights(y_tr).to(device)

    best_val = -1.0
    best_state = None
    bad = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        nb = 0

        grad_accum = None
        grad_batches = 0

        for batch in tr_loader:
            logits = model(batch["rbp"].to(device), batch["loc"].to(device), batch["struct"].to(device))

            if "y_soft" in batch:
                loss = soft_ce_loss(logits, batch["y_soft"].to(device))
            else:
                loss = weighted_ce_loss(logits, batch["y"].to(device), class_w)

            opt.zero_grad(set_to_none=True)
            loss.backward()

            if grad_batches < grad_log_batches:
                stats = grad_breakdown(model)
                if grad_accum is None:
                    grad_accum = {k: 0.0 for k in stats.keys()}
                for k, v in stats.items():
                    grad_accum[k] += float(v)
                grad_batches += 1

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            epoch_loss += float(loss.item())
            nb += 1

        epoch_loss /= max(nb, 1)
        va_metrics = evaluate(model, va_loader, device)

        logger.info(
            f"Epoch {epoch:03d} | train_loss={epoch_loss:.4f} | "
            f"val_macro_f1={va_metrics['macro_f1']:.4f} | val_acc={va_metrics['acc']:.4f}"
        )

        if grad_accum is not None and grad_batches > 0:
            for k in grad_accum:
                grad_accum[k] /= grad_batches
            logger.info(
                "Grad norms | "
                f"tok_rbp={grad_accum['grad_tok_rbp']:.3e} tok_loc={grad_accum['grad_tok_loc']:.3e} tok_struct={grad_accum['grad_tok_struct']:.3e} | "
                f"upd_rbp={grad_accum['grad_update_rbp']:.3e} upd_loc={grad_accum['grad_update_loc']:.3e} upd_struct={grad_accum['grad_update_struct']:.3e} | "
                f"tok_rbp/loc={grad_accum['ratio_tok_rbp_over_loc']:.2f} tok_rbp/struct={grad_accum['ratio_tok_rbp_over_struct']:.2f} "
                f"upd_rbp/loc={grad_accum['ratio_update_rbp_over_loc']:.2f} upd_rbp/struct={grad_accum['ratio_update_rbp_over_struct']:.2f}"
            )

        if log_attn_every > 0 and (epoch % log_attn_every == 0):
            a = model.get_attn_stats()
            if a:
                logger.info("Attn stats | " + " ".join([f"{k}={v:.3f}" for k, v in a.items()]))

        score = va_metrics["macro_f1"]
        if (not math.isnan(score)) and score > best_val + 1e-6:
            best_val = score
            bad = 0
            best_state = {
                "model": model.state_dict(),
                "hparams": asdict(hp),
                "seed": seed,
                "val_metrics": va_metrics,
            }
        else:
            bad += 1
            if bad >= patience:
                logger.info(f"Early stopping at epoch {epoch} (patience={patience})")
                break

    model.load_state_dict(best_state["model"])
    tr_metrics = evaluate(model, tr_loader, device)
    return tr_metrics, best_state["val_metrics"], best_state


@torch.no_grad()
def infer_probs(
    model: nn.Module,
    device: str,
    Xr: np.ndarray, Xl: np.ndarray, Xs: np.ndarray,
    tids: List[str],
    batch_size: int,
    normalize: bool,
    n_classes: int,
) -> np.ndarray:
    ds = FusionDataset(
        Xr, Xl, Xs, y=None, tids=tids,
        train=False, normalize=normalize,
        noise_std=0.0, modality_dropout=0.0,
        mixup_alpha=0.0, num_classes=n_classes
    )
    loader = make_loader(ds, batch_size=batch_size, shuffle=False)
    probs, _ = predict_proba(model, loader, device)
    return probs


# ----------------------------- Main -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rbp_csv", type=Path, required=True)
    ap.add_argument("--loc_csv", type=Path, required=True)
    ap.add_argument("--struct_csv", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--label_col", type=str, default="label")
    ap.add_argument("--unknown_label", type=str, default="ENST")
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)

    # HPO
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)

    # Train
    ap.add_argument("--max_epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Augmentation
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--noise_std", type=float, default=0.0)
    ap.add_argument("--modality_dropout", type=float, default=0.0)
    ap.add_argument("--mixup_alpha", type=float, default=0.0)

    # Diagnostics
    ap.add_argument("--log_attn_every", type=int, default=5)
    ap.add_argument("--grad_log_batches", type=int, default=5)

    # Fallback if val missing
    ap.add_argument("--val_from_train", type=float, default=0.2)

    # Pseudo-labeling
    ap.add_argument("--pseudo_label", action="store_true")
    ap.add_argument("--pl_threshold", type=float, default=0.9)
    ap.add_argument("--pl_weight", type=float, default=0.4)
    ap.add_argument("--pl_epochs", type=int, default=10)

    # Output
    ap.add_argument("--topk", type=int, default=3)

    args = ap.parse_args()
    outdir = args.outdir
    logger = setup_logger(outdir)

    logger.info("Starting tri-modal cross-attention fusion (HPO + early stopping + unknown inference)")
    logger.info(f"device={args.device}")

    set_seed(args.seed)

    rbp_df = read_embed_table(args.rbp_csv)
    loc_df = read_embed_table(args.loc_csv)
    struct_df = read_embed_table(args.struct_csv)
    labels_df = read_labels_table(args.labels, args.label_col)
    splits_df = read_splits_table(args.splits)

    # Inner join to align
    m = splits_df.merge(labels_df[["transcript_id", args.label_col]], on="transcript_id", how="inner") \
                 .merge(rbp_df, on="transcript_id", how="inner") \
                 .merge(loc_df, on="transcript_id", how="inner", suffixes=("", "_loc")) \
                 .merge(struct_df, on="transcript_id", how="inner", suffixes=("", "_struct"))

    m["split"] = m["split"].astype(str).str.lower().str.strip()
    m[args.label_col] = m[args.label_col].astype(str)

    labeled = m[m[args.label_col] != args.unknown_label].copy()
    unlabeled = m[m[args.label_col] == args.unknown_label].copy()

    logger.info(f"Total aligned samples: {len(m)}")
    logger.info(f"Labeled samples: {len(labeled)} | Unlabeled (unknown='{args.unknown_label}') samples: {len(unlabeled)}")

    if len(labeled) == 0:
        raise ValueError("No labeled samples after filtering unknown_label. Check your label_col/unknown_label.")

    le = LabelEncoder()
    labeled["y"] = le.fit_transform(labeled[args.label_col].astype(str))
    n_classes = len(le.classes_)
    logger.info(f"Num classes (labeled): {n_classes}")

    rbp_cols = [c for c in rbp_df.columns if c != "transcript_id"]
    loc_cols = [c for c in loc_df.columns if c != "transcript_id"]
    struct_cols = [c for c in struct_df.columns if c != "transcript_id"]

    tr_lab = labeled[labeled["split"] == "train"].copy()
    va_lab = labeled[labeled["split"] == "val"].copy()
    te_lab = labeled[labeled["split"] == "test"].copy()

    if len(tr_lab) == 0:
        raise ValueError("No labeled TRAIN samples found (split=='train' AND label != unknown_label).")

    if len(va_lab) == 0:
        y_train = tr_lab["y"].to_numpy()
        strat = y_train if len(np.unique(y_train)) > 1 else None
        tr_idx, va_idx = train_test_split(
            np.arange(len(tr_lab)),
            test_size=args.val_from_train,
            random_state=args.seed,
            stratify=strat,
        )
        va_lab = tr_lab.iloc[va_idx].copy()
        tr_lab = tr_lab.iloc[tr_idx].copy()
        logger.info(f"No labeled VAL split found. Created val from labeled train: train={len(tr_lab)} val={len(va_lab)}")

    logger.info(f"Labeled split sizes: train={len(tr_lab)} val={len(va_lab)} test={len(te_lab)}")

    def pack(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        Xr = df[rbp_cols].to_numpy(np.float32)
        Xl = df[loc_cols].to_numpy(np.float32)
        Xs = df[struct_cols].to_numpy(np.float32)
        y = df["y"].to_numpy(np.int64)
        tids = df["transcript_id"].astype(str).tolist()
        return Xr, Xl, Xs, y, tids

    Xr_tr, Xl_tr, Xs_tr, y_tr, tids_tr = pack(tr_lab)
    Xr_va, Xl_va, Xs_va, y_va, tids_va = pack(va_lab)

    rng = random.Random(args.seed)
    trials_rows = []
    best = {"val_macro_f1": -1.0, "state": None, "hp": None, "trial": None}

    for t in range(1, args.trials + 1):
        hp = sample_hparams(rng)
        logger.info(f"\n[trial {t:03d}] hparams={asdict(hp)}")

        tr_metrics, va_metrics, state = train_one_trial(
            logger=logger,
            hp=hp,
            seed=args.seed + t,
            device=args.device,
            Xr_tr=Xr_tr, Xl_tr=Xl_tr, Xs_tr=Xs_tr, y_tr=y_tr, tids_tr=tids_tr,
            Xr_va=Xr_va, Xl_va=Xl_va, Xs_va=Xs_va, y_va=y_va, tids_va=tids_va,
            n_classes=n_classes,
            max_epochs=args.max_epochs,
            patience=args.patience,
            grad_log_batches=args.grad_log_batches,
            log_attn_every=args.log_attn_every,
            normalize=args.normalize,
            noise_std=args.noise_std,
            modality_dropout=args.modality_dropout,
            mixup_alpha=args.mixup_alpha,
        )

        row = {
            "trial": t,
            **asdict(hp),
            "train_acc": tr_metrics["acc"],
            "train_macro_f1": tr_metrics["macro_f1"],
            "val_acc": va_metrics["acc"],
            "val_macro_f1": va_metrics["macro_f1"],
            "val_micro_f1": va_metrics["micro_f1"],
        }
        trials_rows.append(row)
        logger.info(f"[trial {t:03d} done] val_macro_f1={va_metrics['macro_f1']:.4f}")

        if (not math.isnan(va_metrics["macro_f1"])) and va_metrics["macro_f1"] > best["val_macro_f1"]:
            best.update({"val_macro_f1": va_metrics["macro_f1"], "state": state, "hp": hp, "trial": t})
            logger.info(f"New BEST: trial={t} val_macro_f1={best['val_macro_f1']:.4f}")

    trials_df = pd.DataFrame(trials_rows).sort_values("val_macro_f1", ascending=False)
    trials_df.to_csv(outdir / "trials.csv", index=False)

    hp = best["hp"]
    best_payload = {
        "model_state": best["state"]["model"],
        "label_classes": le.classes_.tolist(),
        "hparams": asdict(hp),
        "seed": best["state"]["seed"],
        "val_metrics": best["state"]["val_metrics"],
        "unknown_label": args.unknown_label,
        "label_col": args.label_col,
    }
    torch.save(best_payload, outdir / "best.pt")
    (outdir / "best_config.json").write_text(json.dumps(asdict(hp), indent=2))

    logger.info(f"\nBEST trial={best['trial']} val_macro_f1={best['val_macro_f1']:.4f}")
    logger.info(f"Saved: {outdir / 'best.pt'}")

    # Build best model for eval/inference
    model = TriModalCrossAttentionFusion(
        d_rbp=len(rbp_cols),
        d_loc=len(loc_cols),
        d_struct=len(struct_cols),
        n_classes=n_classes,
        d_model=hp.d_model,
        n_tokens=hp.n_tokens,
        num_heads=hp.num_heads,
        dropout=hp.dropout,
        n_layers=hp.n_layers,
        cls_hidden=hp.cls_hidden,
    ).to(args.device)
    model.load_state_dict(best_payload["model_state"])
    model.eval()

    # Labeled test eval
    if len(te_lab) > 0:
        Xr_te = te_lab[rbp_cols].to_numpy(np.float32)
        Xl_te = te_lab[loc_cols].to_numpy(np.float32)
        Xs_te = te_lab[struct_cols].to_numpy(np.float32)
        y_te = te_lab["y"].to_numpy(np.int64)
        tids_te = te_lab["transcript_id"].astype(str).tolist()

        te_ds = FusionDataset(
            Xr_te, Xl_te, Xs_te, y_te, tids_te,
            train=False, normalize=args.normalize,
            noise_std=0.0, modality_dropout=0.0, mixup_alpha=0.0,
            num_classes=n_classes
        )
        te_loader = make_loader(te_ds, batch_size=hp.batch_size, shuffle=False)
        test_metrics = evaluate(model, te_loader, args.device)
        (outdir / "eval_test.json").write_text(json.dumps(test_metrics, indent=2))
        logger.info(f"[test] {test_metrics}")
    else:
        logger.info("No labeled TEST samples; skipping test evaluation.")

    # Optional pseudo-label fine-tuning
    if args.pseudo_label:
        ul_tr = unlabeled[unlabeled["split"] == "train"].copy()
        if len(ul_tr) == 0:
            logger.info("Pseudo-labeling enabled, but no unlabeled TRAIN rows found. Skipping.")
        else:
            logger.info(f"Pseudo-labeling: scoring unlabeled TRAIN rows (n={len(ul_tr)}) ...")

            Xr_ul = ul_tr[rbp_cols].to_numpy(np.float32)
            Xl_ul = ul_tr[loc_cols].to_numpy(np.float32)
            Xs_ul = ul_tr[struct_cols].to_numpy(np.float32)
            tids_ul = ul_tr["transcript_id"].astype(str).tolist()

            probs_ul = infer_probs(model, args.device, Xr_ul, Xl_ul, Xs_ul, tids_ul, hp.batch_size, args.normalize, n_classes)
            conf = probs_ul.max(axis=1)
            pseudo_y = probs_ul.argmax(axis=1)

            keep = conf >= args.pl_threshold
            kept_n = int(keep.sum())
            logger.info(f"Pseudo-labeling: keeping {kept_n}/{len(ul_tr)} with conf >= {args.pl_threshold}")

            if kept_n > 0:
                Xr_pl = Xr_ul[keep]
                Xl_pl = Xl_ul[keep]
                Xs_pl = Xs_ul[keep]
                y_pl = pseudo_y[keep].astype(np.int64)
                tids_pl = [t for t, k in zip(tids_ul, keep) if k]

                tr_true_ds = FusionDataset(
                    Xr_tr, Xl_tr, Xs_tr, y_tr, tids_tr,
                    train=True, normalize=args.normalize,
                    noise_std=args.noise_std, modality_dropout=args.modality_dropout,
                    mixup_alpha=args.mixup_alpha, num_classes=n_classes
                )
                tr_pl_ds = FusionDataset(
                    Xr_pl, Xl_pl, Xs_pl, y_pl, tids_pl,
                    train=True, normalize=args.normalize,
                    noise_std=args.noise_std, modality_dropout=args.modality_dropout,
                    mixup_alpha=0.0, num_classes=n_classes
                )

                tr_true_loader = make_loader(tr_true_ds, hp.batch_size, shuffle=True)
                tr_pl_loader = make_loader(tr_pl_ds, hp.batch_size, shuffle=True)

                opt = torch.optim.AdamW(model.parameters(), lr=hp.lr * 0.5, weight_decay=hp.weight_decay)
                class_w = class_weights(y_tr).to(args.device)

                logger.info(f"Pseudo-label fine-tuning for {args.pl_epochs} epochs (pl_weight={args.pl_weight})")
                for ep in range(1, args.pl_epochs + 1):
                    model.train()

                    loss_true_acc = 0.0
                    nb_true = 0
                    for b in tr_true_loader:
                        logits = model(b["rbp"].to(args.device), b["loc"].to(args.device), b["struct"].to(args.device))
                        if "y_soft" in b:
                            loss_true = soft_ce_loss(logits, b["y_soft"].to(args.device))
                        else:
                            loss_true = weighted_ce_loss(logits, b["y"].to(args.device), class_w)
                        opt.zero_grad(set_to_none=True)
                        loss_true.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        loss_true_acc += float(loss_true.item())
                        nb_true += 1

                    loss_pl_acc = 0.0
                    nb_pl = 0
                    for b in tr_pl_loader:
                        logits = model(b["rbp"].to(args.device), b["loc"].to(args.device), b["struct"].to(args.device))
                        loss_pl = weighted_ce_loss(logits, b["y"].to(args.device), class_w) * args.pl_weight
                        opt.zero_grad(set_to_none=True)
                        loss_pl.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        loss_pl_acc += float(loss_pl.item())
                        nb_pl += 1

                    # quick val check
                    va_ds = FusionDataset(
                        Xr_va, Xl_va, Xs_va, y_va, tids_va,
                        train=False, normalize=args.normalize,
                        noise_std=0.0, modality_dropout=0.0, mixup_alpha=0.0,
                        num_classes=n_classes
                    )
                    va_loader = make_loader(va_ds, hp.batch_size, shuffle=False)
                    va_metrics = evaluate(model, va_loader, args.device)

                    logger.info(
                        f"PL Epoch {ep:03d} | loss_true={loss_true_acc/max(nb_true,1):.4f} "
                        f"loss_pl={loss_pl_acc/max(nb_pl,1):.4f} | val_macro_f1={va_metrics['macro_f1']:.4f}"
                    )

                torch.save(
                    {**best_payload, "model_state": model.state_dict(),
                     "pseudo_labeling": {"enabled": True, "threshold": args.pl_threshold, "pl_weight": args.pl_weight,
                                        "pl_epochs": args.pl_epochs, "kept": kept_n}},
                    outdir / "best_pseudolabel.pt"
                )
                logger.info(f"Saved pseudo-labeled tuned checkpoint: {outdir / 'best_pseudolabel.pt'}")

    # Final inference on ALL transcripts
    Xr_all = m[rbp_cols].to_numpy(np.float32)
    Xl_all = m[loc_cols].to_numpy(np.float32)
    Xs_all = m[struct_cols].to_numpy(np.float32)
    tids_all = m["transcript_id"].astype(str).tolist()

    probs_all = infer_probs(model, args.device, Xr_all, Xl_all, Xs_all, tids_all, hp.batch_size, args.normalize, n_classes)
    pred_id = probs_all.argmax(axis=1)
    pred_conf = probs_all.max(axis=1)
    pred_label = le.inverse_transform(pred_id)

    k = max(1, int(args.topk))
    topk_idx = np.argsort(-probs_all, axis=1)[:, :k]
    topk_labels = np.array(le.classes_)[topk_idx]
    topk_probs = np.take_along_axis(probs_all, topk_idx, axis=1)

    out = pd.DataFrame({
        "transcript_id": tids_all,
        "split": m["split"].astype(str).tolist(),
        "true_label": m[args.label_col].astype(str).tolist(),
        "is_labeled": (m[args.label_col].astype(str) != args.unknown_label).astype(int),
        "pred_label": pred_label,
        "pred_id": pred_id.astype(int),
        "pred_conf": pred_conf.astype(float),
        f"top{k}_labels": [";".join(row.astype(str)) for row in topk_labels],
        f"top{k}_probs": [";".join([f"{p:.4f}" for p in row]) for row in topk_probs.astype(float)],
    })
    out.to_csv(outdir / "predictions_all.tsv", sep="\t", index=False)
    logger.info(f"Wrote: {outdir / 'predictions_all.tsv'}")

    # Ablation on labeled val
    try:
        logger.info("Ablation on labeled VAL (zeroing one modality) ...")
        base_probs = infer_probs(model, args.device, Xr_va, Xl_va, Xs_va, tids_va, hp.batch_size, args.normalize, n_classes)
        base_pred = base_probs.argmax(axis=1)
        base_f1 = f1_score(y_va, base_pred, average="macro")
        logger.info(f"Ablation VAL base macro-F1={base_f1:.4f}")

        z = np.zeros_like
        for name, Zr, Zl, Zs in [
            ("no_rbp", z(Xr_va), Xl_va, Xs_va),
            ("no_loc", Xr_va, z(Xl_va), Xs_va),
            ("no_struct", Xr_va, Xl_va, z(Xs_va)),
        ]:
            probs = infer_probs(model, args.device, Zr, Zl, Zs, tids_va, hp.batch_size, args.normalize, n_classes)
            pred = probs.argmax(axis=1)
            f1 = f1_score(y_va, pred, average="macro")
            logger.info(f"Ablation VAL {name} macro-F1={f1:.4f} (delta={f1-base_f1:+.4f})")
        logger.info("Ablation done.")
    except Exception as e:
        logger.info(f"Ablation skipped due to error: {e}")


if __name__ == "__main__":
    main()
