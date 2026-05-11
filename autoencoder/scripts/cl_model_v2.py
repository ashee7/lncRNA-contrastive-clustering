#!/usr/bin/env python3
"""
Short contrastive learning runner
(SupCon + warmup cosine + retrieval metrics + early stop optional)
+ W&B logging + hyperparameter sweeps

Outputs (in out_dir):
- metrics_all.csv (one row per epoch with train/val/test prefixes)
- summary.json (best epoch + metrics)
- contrastive_model.pt (+ best_model.pt if early stopping enabled)
- refined_embeddings_{train,val,test}.pt if enabled

Run:
  python contrastive_runner_wandb.py --config config/config.yaml

Sweep:
  wandb sweep sweep.yaml
  wandb agent <ENTITY/PROJECT/SWEEP_ID>
"""

from __future__ import annotations
import argparse
import json, random
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import yaml

try:
    import wandb
except Exception:
    wandb = None


# -------------------- utils --------------------
def set_seed(seed: int, deterministic: bool = True):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try: torch.use_deterministic_algorithms(True)
        except Exception: pass


def deep_update(base: dict, updates: dict) -> dict:
    """Recursively update dict (for merging config + sweep params)."""
    for k, v in (updates or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def apply_dotted_keys(cfg: dict, flat: dict) -> dict:
    """Support sweep keys like 'early_stopping.enabled': true."""
    dotted = {k: v for k, v in flat.items() if "." in k}
    for k in dotted:
        flat.pop(k, None)

    cfg = deep_update(cfg, flat)

    for dk, v in dotted.items():
        cur = cfg
        parts = dk.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return cfg


def load_embeddings(cfg: dict) -> Tuple[List[str], torch.Tensor]:
    e = cfg["embeddings"]
    fmt = e["format"].lower()
    p = Path(e["path"])
    if fmt != "csv":
        raise ValueError("This script supports embeddings.format=csv only.")
    df = pd.read_csv(p)
    id_col = e.get("id_column", "transcript_id")
    if id_col not in df.columns:
        raise ValueError(f"Embeddings CSV missing id_column '{id_col}'")
    ids = df[id_col].astype(str).tolist()

    start = e.get("features_start_col", None)
    if start is not None:
        X = df.iloc[:, int(start):].to_numpy(np.float32)
    else:
        X = df.drop(columns=[id_col]).to_numpy(np.float32)

    return ids, torch.from_numpy(X)


def load_labels(cfg: dict, ids: List[str]) -> np.ndarray:
    lab = (cfg.get("labels", {}) or {})
    lp = lab.get("path", None)
    if not lp:
        return np.array(["__MISSING__"] * len(ids), dtype=object)

    fmt = (lab.get("format", "tsv") or "tsv").lower()
    df = pd.read_csv(lp, sep="\t" if fmt == "tsv" else ",")
    id_col = lab.get("id_column", "transcript_id")
    y_col = lab.get("label_column", "label")
    if id_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Labels must contain '{id_col}' and '{y_col}'")

    m = dict(zip(df[id_col].astype(str), df[y_col].astype(str)))
    exclude = set(lab.get("exclude_labels", []) or [])

    out = []
    for tid in ids:
        v = m.get(tid, "__MISSING__")
        if v in exclude:
            v = "__MISSING__"
        out.append(v)
    return np.array(out, dtype=object)


def load_splits(cfg: dict, ids: List[str]) -> np.ndarray:
    s = cfg["splits"]
    df = pd.read_csv(s["path"])
    id_col = s.get("id_column", "transcript_id")
    sp_col = s.get("split_column", "split")
    m = dict(zip(df[id_col].astype(str), df[sp_col].astype(str)))

    tv, vv, tev = s.get("train_value", "train"), s.get("val_value", "val"), s.get("test_value", "test")
    out = []
    for tid in ids:
        v = m.get(tid, "__MISSING__")
        if v == tv: out.append("train")
        elif v == vv: out.append("val")
        elif v == tev: out.append("test")
        else: out.append("__MISSING__")
    return np.array(out, dtype=object)


def subset(ids, X, y, splits, name):
    idx = np.where(splits == name)[0]
    return [ids[i] for i in idx], X[idx], y[idx]


# -------------------- dataset --------------------
class PairDataset(Dataset):
    """Returns (anchor, positive, idx_anchor, idx_pos). Positives are from same label within split; else noise."""
    def __init__(self, X: torch.Tensor, y: np.ndarray, fallback="noise", noise_std=0.01):
        self.X, self.y = X, y
        self.fallback = str(fallback).lower()
        self.noise_std = float(noise_std)

        tmp: Dict[str, List[int]] = {}
        for i, lab in enumerate(y):
            if lab == "__MISSING__":
                continue
            tmp.setdefault(str(lab), []).append(i)
        self.lab2idx = {k: np.array(v, np.int64) for k, v in tmp.items()}

    def __len__(self): return self.X.shape[0]

    def __getitem__(self, i: int):
        a = self.X[i]
        lab = str(self.y[i])

        if lab == "__MISSING__" or lab not in self.lab2idx or len(self.lab2idx[lab]) < 2:
            if self.fallback == "skip":
                return a, a.clone(), i, i
            return a, a + self.noise_std * torch.randn_like(a), i, i

        cand = self.lab2idx[lab]
        j = int(cand[np.random.randint(0, len(cand))])
        if j == i:
            j = int(cand[0] if cand[0] != i else cand[1])
        return a, self.X[j], i, j


# -------------------- model --------------------
class ContrastiveModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.proj = nn.Linear(hidden, out_dim)

    def forward(self, x, refined: bool = False):
        h = self.backbone(x)
        return h if refined else self.proj(h)


# -------------------- loss + metrics --------------------
def supcon_loss(z1: torch.Tensor, z2: torch.Tensor, y1: np.ndarray, y2: np.ndarray, T: float) -> torch.Tensor:
    """SupCon across 2B views. Missing labels excluded; fallback to SimCLR paired CE if no positives."""
    B = z1.size(0)
    z = F.normalize(torch.cat([z1, z2], 0), dim=1)  # [2B,D]
    logits = (z @ z.T) / T
    diag = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    logits = logits.masked_fill(diag, -1e9)

    labs = np.concatenate([y1, y2], 0).astype(object)
    non_missing = np.array([l != "__MISSING__" for l in labs], dtype=bool)

    ids = np.full(labs.shape[0], -1, dtype=np.int64)
    if non_missing.any():
        ids_nm, _ = pd.factorize(labs[non_missing])
        ids[non_missing] = ids_nm
    lt = torch.from_numpy(ids).to(z.device)

    same = (lt[:, None] == lt[None, :])
    valid = (lt != -1)
    mask = same & valid[:, None] & valid[None, :] & (~diag)

    npos = mask.float().sum(1)
    has_pos = npos > 0
    if has_pos.sum() == 0:
        targets = torch.arange(2 * B, device=z.device)
        targets = (targets + B) % (2 * B)
        return F.cross_entropy(logits, targets)

    log_all = torch.logsumexp(logits, 1)
    log_pos = torch.logsumexp(torch.where(mask, logits, torch.tensor(-1e9, device=z.device)), 1)
    return (-(log_pos - log_all))[has_pos].mean()


@torch.no_grad()
def batch_sims(z1: torch.Tensor, z2: torch.Tensor) -> Dict[str, float]:
    B = z1.size(0)
    z = F.normalize(torch.cat([z1, z2], 0), dim=1)
    sim = z @ z.T
    sim.fill_diagonal_(0.0)
    ar = torch.arange(2 * B, device=z.device)
    pos = sim[ar, (ar + B) % (2 * B)]
    neg_mean = (sim.sum(1) - pos) / (2 * B - 2)
    pos_sim = float(pos.mean().item())
    neg_sim = float(neg_mean.mean().item())
    return {"pos_sim": pos_sim, "neg_sim_all": neg_sim, "gap": pos_sim - neg_sim}


@torch.no_grad()
def retrieval_metrics(model: nn.Module,
                     Xq: torch.Tensor, yq: np.ndarray,
                     Xg: torch.Tensor, yg: np.ndarray,
                     device: torch.device,
                     recall_k: List[int],
                     bs: int) -> Dict[str, float]:
    model.eval()

    # encode gallery
    G = []
    for i in range(0, len(Xg), bs):
        z = F.normalize(model(Xg[i:i + bs].to(device)), dim=1).cpu()
        G.append(z)
    G = torch.cat(G, 0)  # [Ng,D]

    valid = yq != "__MISSING__"
    if int(valid.sum()) == 0:
        out = {"top1_acc": float("nan"), "denom_retrieval": 0.0}
        for k in recall_k:
            out[f"recall@{int(k)}"] = float("nan")
        return out

    Xqv, yqv = Xq[valid], yq[valid]

    # encode queries
    Q = []
    for i in range(0, len(Xqv), bs):
        z = F.normalize(model(Xqv[i:i + bs].to(device)), dim=1).cpu()
        Q.append(z)
    Q = torch.cat(Q, 0)  # [Nq,D]

    sim = Q @ G.T  # [Nq,Ng]
    matches_np = (yqv[:, None] == yg[None, :]) & (yg[None, :] != "__MISSING__")
    matches = torch.from_numpy(matches_np)

    top1 = torch.argmax(sim, 1)
    top1_acc = float(matches[torch.arange(Q.size(0)), top1].float().mean().item())

    out = {"top1_acc": top1_acc, "denom_retrieval": float(Q.size(0))}
    for k in recall_k:
        kk = min(int(k), G.size(0))
        idx = torch.topk(sim, k=kk, dim=1).indices
        hit = matches[torch.arange(Q.size(0))[:, None], idx].any(1).float().mean().item()
        out[f"recall@{int(k)}"] = float(hit)
    return out


class CosineWarmup:
    def __init__(self, opt, warmup_epochs, total_epochs, min_lr=1e-6, warmup_start_lr=1e-7):
        self.opt = opt
        self.w = int(warmup_epochs)
        self.T = int(total_epochs)
        self.min_lr = float(min_lr)
        self.w0 = float(warmup_start_lr)
        self.base = opt.param_groups[0]["lr"]

    def step(self, epoch0: int) -> float:
        if epoch0 < self.w:
            lr = self.w0 + (self.base - self.w0) * (epoch0 / max(1, self.w))
        else:
            prog = (epoch0 - self.w) / max(1, (self.T - self.w))
            lr = self.min_lr + (self.base - self.min_lr) * 0.5 * (1 + np.cos(np.pi * prog))
        for pg in self.opt.param_groups:
            pg["lr"] = lr
        return lr


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0, mode="max"):
        self.p = int(patience); self.d = float(min_delta); self.mode = str(mode)
        self.best = None; self.bad = 0

    def step(self, v: float) -> bool:
        if self.best is None:
            self.best = v
            return False
        improved = (v > self.best + self.d) if self.mode == "max" else (v < self.best - self.d)
        if improved:
            self.best = v
            self.bad = 0
        else:
            self.bad += 1
        return self.bad >= self.p


@torch.no_grad()
def extract_refined(model, X, device):
    model.eval()
    return F.normalize(model(X.to(device), refined=True), dim=1).cpu()


# -------------------- CSV helpers --------------------
def write_csv_header(path: Path, recall_k: List[int]):
    cols = ["epoch", "lr"]
    for split in ("train", "val", "test"):
        cols += [
            f"{split}_loss", f"{split}_pos_sim", f"{split}_neg_sim_all", f"{split}_gap",
            f"{split}_top1_acc",
        ] + [f"{split}_recall@{int(k)}" for k in recall_k] + [f"{split}_denom_retrieval"]
    path.write_text(",".join(cols) + "\n")


def append_csv(path: Path, epoch: int, lr: float, allm: Dict[str, Dict[str, float]], recall_k: List[int]):
    def g(split, key, default=np.nan):
        return allm.get(split, {}).get(key, default)

    row = [str(epoch), f"{lr:.8f}"]
    for split in ("train", "val", "test"):
        row += [
            f"{g(split, 'loss'):.6f}",
            f"{g(split, 'pos_sim'):.6f}",
            f"{g(split, 'neg_sim_all'):.6f}",
            f"{g(split, 'gap'):.6f}",
            f"{g(split, 'top1_acc'):.6f}",
        ]
        for k in recall_k:
            row.append(f"{g(split, f'recall@{int(k)}'):.6f}")
        row.append(str(int(round(g(split, "denom_retrieval", 0.0)))))
    with open(path, "a") as f:
        f.write(",".join(row) + "\n")


def flatten_for_wandb(epoch: int, lr: float, allm: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    d: Dict[str, Any] = {"epoch": epoch, "lr": lr}
    for split, md in allm.items():
        for k, v in md.items():
            d[f"{split}/{k}"] = v
    return d


# -------------------- training --------------------
def run_train_epoch(model, loader, opt, T, device, y_split: np.ndarray) -> Dict[str, float]:
    model.train()
    sums = {"loss": 0.0, "pos_sim": 0.0, "neg_sim_all": 0.0, "gap": 0.0}
    n = 0
    for a, p, ia, ip in loader:
        a = a.to(device, non_blocking=True)
        p = p.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        z1, z2 = model(a), model(p)
        loss = supcon_loss(z1, z2, y_split[ia.numpy()], y_split[ip.numpy()], T)
        loss.backward()
        opt.step()

        sims = batch_sims(z1, z2)
        sums["loss"] += float(loss.item())
        for k in ("pos_sim", "neg_sim_all", "gap"):
            sums[k] += float(sims[k])
        n += 1

    for k in sums:
        sums[k] /= max(1, n)
    return sums


def train_one_run(cfg: dict):
    set_seed(int(cfg.get("seed", 12)), bool(cfg.get("deterministic", True)))

    device_str = cfg.get("device", "cuda")
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")

    # output directory (possibly unique per W&B run)
    out = Path(cfg.get("out_dir", "contrastive_out"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    # load data
    ids, X = load_embeddings(cfg)
    y = load_labels(cfg, ids)
    splits = load_splits(cfg, ids)

    ids_tr, Xtr, ytr = subset(ids, X, y, splits, "train")
    ids_va, Xva, yva = subset(ids, X, y, splits, "val")
    ids_te, Xte, yte = subset(ids, X, y, splits, "test")
    if len(ids_tr) == 0:
        raise ValueError("No train samples.")

    print(f"[INFO] N={len(ids)} D={X.shape[1]} | train={len(ids_tr)} val={len(ids_va)} test={len(ids_te)}")
    if (y == "__MISSING__").all():
        print("[WARN] All labels are __MISSING__. Retrieval metrics will be undefined (denom=0).")

    # model
    in_dim = X.shape[1] if cfg.get("input_dim", None) is None else int(cfg["input_dim"])
    model = ContrastiveModel(
        in_dim=in_dim,
        hidden=int(cfg["hidden_dim"]),
        out_dim=int(cfg["projection_dim"]),
        dropout=float(cfg["dropout"]),
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
    )

    bs = int(cfg.get("batch_size", 256))
    epochs = int(cfg.get("epochs", 100))
    T = float(cfg.get("temperature", 0.1))
    recall_k = list(cfg.get("recall_k", [5, 10]))
    log_every = int(cfg.get("log_every", 5))

    train_loader = DataLoader(
        PairDataset(Xtr, ytr, cfg.get("positive_fallback", "noise"), cfg.get("noise_std", 0.01)),
        batch_size=bs, shuffle=True, drop_last=True, num_workers=0, pin_memory=(device.type == "cuda")
    )

    sched = CosineWarmup(
        opt,
        warmup_epochs=int(cfg.get("warmup_epochs", 0)),
        total_epochs=epochs,
        min_lr=float(cfg.get("min_lr", 1e-6)),
        warmup_start_lr=float(cfg.get("warmup_start_lr", 1e-7)),
    )

    es_cfg = cfg.get("early_stopping", {}) or {}
    use_es = bool(es_cfg.get("enabled", False)) and len(ids_va) > 0
    monitor = str(es_cfg.get("monitor", "val_top1_acc"))
    es = EarlyStopping(
        patience=es_cfg.get("patience", 10),
        min_delta=es_cfg.get("min_delta", 0.001),
        mode=es_cfg.get("mode", "max"),
    ) if use_es else None

    best_path = out / "best_model.pt"
    metrics_csv = out / "metrics_all.csv"
    write_csv_header(metrics_csv, recall_k)

    history_best = {"epoch": None, "monitor": monitor, "value": None}
    best_snapshot = None

    def get_monitor_value(train_m, val_m):
        if monitor.startswith("val_"):
            return float(val_m.get(monitor[4:], np.nan))
        if monitor.startswith("train_"):
            return float(train_m.get(monitor[6:], np.nan))
        # fallback: if val exists, look there; else train
        return float(val_m.get(monitor, np.nan)) if len(ids_va) > 0 else float(train_m.get(monitor, np.nan))

    last_epoch = 0
    for epoch in range(1, epochs + 1):
        last_epoch = epoch
        lr = sched.step(epoch - 1)

        train_m = run_train_epoch(model, train_loader, opt, T, device, ytr)
        train_m.update(retrieval_metrics(model, Xtr, ytr, Xtr, ytr, device, recall_k, bs))

        # val/test retrieval against train gallery
        val_m = {"loss": np.nan, "pos_sim": np.nan, "neg_sim_all": np.nan, "gap": np.nan,
                 "top1_acc": np.nan, "denom_retrieval": 0.0, **{f"recall@{int(k)}": np.nan for k in recall_k}}
        if len(ids_va) > 0:
            val_m.update(retrieval_metrics(model, Xva, yva, Xtr, ytr, device, recall_k, bs))

        test_m = {"loss": np.nan, "pos_sim": np.nan, "neg_sim_all": np.nan, "gap": np.nan,
                  "top1_acc": np.nan, "denom_retrieval": 0.0, **{f"recall@{int(k)}": np.nan for k in recall_k}}
        if len(ids_te) > 0:
            test_m.update(retrieval_metrics(model, Xte, yte, Xtr, ytr, device, recall_k, bs))

        allm = {"train": train_m, "val": val_m, "test": test_m}
        append_csv(metrics_csv, epoch, lr, allm, recall_k)

        if wandb is not None and wandb.run is not None:
            wandb.log(flatten_for_wandb(epoch, lr, allm))

        if epoch == 1 or epoch % log_every == 0:
            msg = f"[INFO] ep {epoch:03d}/{epochs} lr={lr:.6f} train loss={train_m['loss']:.4f} gap={train_m['gap']:.4f} top1={train_m['top1_acc']:.4f}"
            if len(ids_va) > 0: msg += f" | val top1={val_m['top1_acc']:.4f}"
            if len(ids_te) > 0: msg += f" | test top1={test_m['top1_acc']:.4f}"
            print(msg)

        mv = get_monitor_value(train_m, val_m)
        if not np.isnan(mv):
            improved = (history_best["value"] is None) or (
                (es.mode == "max" and mv > history_best["value"]) or (es.mode == "min" and mv < history_best["value"])
            ) if use_es else ((history_best["value"] is None) or (mv > history_best["value"]))

            if improved:
                history_best = {"epoch": epoch, "monitor": monitor, "value": float(mv)}
                best_snapshot = {"train": train_m, "val": val_m, "test": test_m}
                if use_es:
                    torch.save(model.state_dict(), best_path)
                if wandb is not None and wandb.run is not None:
                    wandb.summary["best_epoch"] = epoch
                    wandb.summary["best_monitor"] = monitor
                    wandb.summary["best_value"] = float(mv)

            if use_es and es.step(mv):
                print(f"[INFO] Early stop at epoch {epoch} | best {monitor}={history_best['value']:.4f} @ epoch {history_best['epoch']}")
                break

    # reload best if ES used
    if use_es and best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))

    torch.save(model.state_dict(), out / "contrastive_model.pt")

    summary = {
        "best": history_best,
        "best_metrics": best_snapshot,
        "final_epoch": last_epoch,
        "labels_missing_fraction": float((y == "__MISSING__").mean()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    if bool(cfg.get("save_refined_embeddings", True)):
        torch.save({"ids": ids_tr, "refined": extract_refined(model, Xtr, device)}, out / "refined_embeddings_train.pt")
        if len(ids_va) > 0:
            torch.save({"ids": ids_va, "refined": extract_refined(model, Xva, device)}, out / "refined_embeddings_val.pt")
        if len(ids_te) > 0:
            torch.save({"ids": ids_te, "refined": extract_refined(model, Xte, device)}, out / "refined_embeddings_test.pt")

    # W&B artifacts
    if wandb is not None and wandb.run is not None and bool(cfg.get("wandb_log_artifacts", True)):
        wandb.save(str(out / "config_used.yaml"))
        wandb.save(str(out / "metrics_all.csv"))
        wandb.save(str(out / "summary.json"))
        wandb.save(str(out / "contrastive_model.pt"))
        if use_es and best_path.exists():
            wandb.save(str(best_path))

    print(f"[INFO] Done. Outputs written to: {out}")


def sweep_entry(base_cfg: dict):
    if wandb is None:
        raise RuntimeError("wandb not installed. pip install wandb")

    with wandb.init():
        cfg = deepcopy(base_cfg)
        overrides = dict(wandb.config)
        cfg = apply_dotted_keys(cfg, overrides)

        # unique out dir per run (recommended for sweeps)
        if bool(cfg.get("wandb_make_outdir_unique", True)):
            run_name = wandb.run.name or wandb.run.id
            base_out = Path(cfg.get("out_dir", "contrastive_out"))
            cfg["out_dir"] = str(base_out / run_name)

        wandb.config.update(cfg, allow_val_change=True)
        train_one_run(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config_v2.yaml", help="Path to YAML config")
    ap.add_argument("--no-wandb", action="store_true", help="Disable W&B even if installed")
    ap.add_argument("--sweep", action="store_true", help="Run as a W&B sweep agent entrypoint")
    ap.add_argument("--project", default=None, help="W&B project override")
    ap.add_argument("--entity", default=None, help="W&B entity/team override")
    ap.add_argument("--run-name", default=None, help="W&B run name override")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())

    use_wandb = (not args.no_wandb) and (wandb is not None) and bool((cfg.get("wandb", {}) or {}).get("enabled", True))

    if args.sweep:
        if not use_wandb:
            raise RuntimeError("Sweep mode requested but wandb is disabled or not installed.")
        sweep_entry(cfg)
        return

    if use_wandb:
        wb = cfg.get("wandb", {}) or {}
        wandb.init(
            project=args.project or wb.get("project", None),
            entity=args.entity or wb.get("entity", None),
            name=args.run_name or wb.get("run_name", None),
            tags=wb.get("tags", None),
            notes=wb.get("notes", None),
            config=cfg,
        )

        if bool(cfg.get("wandb_make_outdir_unique", True)):
            run_name = wandb.run.name or wandb.run.id
            base_out = Path(cfg.get("out_dir", "contrastive_out"))
            cfg["out_dir"] = str(base_out / run_name)

        train_one_run(cfg)
        wandb.finish()
    else:
        train_one_run(cfg)


if __name__ == "__main__":
    main()
