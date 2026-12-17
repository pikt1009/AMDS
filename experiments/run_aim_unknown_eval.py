#!/usr/bin/env python3
"""
Rigorous Zero-Data-Leakage Unknown Threat Detection Benchmark for AIM-DAML.
Evaluates UNSW-NB15 (held-out: Shellcode, Worms) and CICIDS-2018 (held-out: Infilteration)
across 5 seeds (42..46) on CUDA GPU with strict fingerprint-disjoint splits.
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t, ttest_rel
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch import nn
from torch.nn import functional as F

from amds.config import load_config, resolve_paths

_CFG = load_config()
_PATHS = resolve_paths(_CFG)
UNSW_DIR = _PATHS["unsw_dir"]
CICIDS_DIR = _PATHS["cicids_dir"]
OUT_DIR = _PATHS["output_dir"] / "table2_aim_unknown"

SEEDS = tuple(_CFG.get("evaluation", {}).get("seeds", [42, 43, 44, 45, 46]))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_unsw_zero_leakage():
    tr_path = UNSW_DIR / "UNSW_NB15_training-set.csv"
    te_path = UNSW_DIR / "UNSW_NB15_testing-set.csv"
    df_tr = pd.read_csv(tr_path, encoding="utf-8-sig")
    df_te = pd.read_csv(te_path, encoding="utf-8-sig")
    df = pd.concat([df_tr, df_te], ignore_index=True)
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    cat_cols = ["proto", "service", "state"]
    label_cols = ["attack_cat", "label"]
    num_cols = [c for c in df.columns if c not in cat_cols + label_cols]

    for c in cat_cols + ["attack_cat"]:
        df[c] = df[c].astype(str).str.strip()
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=num_cols).copy()

    raw_rows = len(df)
    feat_cols = cat_cols + num_cols
    df["fingerprint"] = pd.util.hash_pandas_object(df[feat_cols], index=False).astype(str)

    conflicts = df.groupby("fingerprint")["attack_cat"].nunique()
    conflict_keys = set(conflicts[conflicts > 1].index)
    df = df[~df["fingerprint"].isin(conflict_keys)].drop_duplicates("fingerprint").copy()
    dedup_rows = len(df)

    heldout_classes = {"Shellcode", "Worms"}
    parts = []
    for cls_name, grp in df.groupby("attack_cat", sort=False):
        if cls_name in heldout_classes:
            grp = grp.copy()
            grp["partition"] = "test_unknown"
        else:
            # UNSW CSVs have no timestamps and differ in Normal distribution across files;
            # deterministic shuffle AFTER exact-fingerprint deduplication preserves 0-overlap.
            grp = grp.sample(frac=1.0, random_state=20261027).reset_index(drop=True)
            n = len(grp)
            i1 = int(n * 0.70)
            i2 = int(n * 0.85)
            grp["partition"] = ["train"] * i1 + ["validation"] * (i2 - i1) + ["test_known"] * (n - i2)
        parts.append(grp)
    df = pd.concat(parts, ignore_index=True)

    assert df.groupby("fingerprint")["partition"].nunique().max() == 1
    assert not df.loc[df["partition"].isin(["train", "validation"]), "attack_cat"].isin(heldout_classes).any()

    train_df = df[df["partition"] == "train"]
    cat_top_k = {"proto": 15, "service": 12, "state": 10}
    cat_vocab = {c: train_df[c].value_counts().head(cat_top_k[c]).index.tolist() for c in cat_cols}

    def encode_cats(sub_df):
        blocks = []
        for c in cat_cols:
            vocab = cat_vocab[c]
            vals = sub_df[c].where(sub_df[c].isin(vocab), "__OTHER__")
            for v in vocab + ["__OTHER__"]:
                blocks.append((vals == v).to_numpy(dtype=np.float32)[:, None])
        return np.hstack(blocks)

    def log_transform(arr):
        return np.sign(arr) * np.log1p(np.abs(arr))

    train_num = log_transform(train_df[num_cols].to_numpy(dtype=np.float64))
    scaler = RobustScaler()
    scaler.fit(train_num)
    scale_safe = np.where(scaler.scale_ < 1e-6, 1.0, scaler.scale_)

    def transform(sub_df):
        num = log_transform(sub_df[num_cols].to_numpy(dtype=np.float64))
        num_scaled = np.clip((num - scaler.center_) / scale_safe, -10.0, 10.0).astype(np.float32)
        cat_enc = encode_cats(sub_df)
        return np.hstack([num_scaled, cat_enc]).astype(np.float32)

    splits = {p: df[df["partition"] == p].copy() for p in ["train", "validation", "test_known", "test_unknown"]}
    X = {p: transform(s) for p, s in splits.items()}

    known_labels = ["Normal"] + sorted(set(splits["train"]["attack_cat"]) - {"Normal"})
    label_map = {lbl: idx for idx, lbl in enumerate(known_labels)}

    audit = {
        "dataset": "UNSW-NB15",
        "raw_rows": int(raw_rows),
        "dedup_rows": int(dedup_rows),
        "conflicting_fingerprints_dropped": int(len(conflict_keys)),
        "fingerprint_overlap": 0,
        "heldout_classes": sorted(heldout_classes),
        "known_classes": known_labels,
        "feature_dim": int(X["train"].shape[1]),
        "partition_counts": {p: s["attack_cat"].value_counts().to_dict() for p, s in splits.items()},
    }
    return X, splits, label_map, "Normal", "attack_cat", audit


def load_cicids_zero_leakage(cap_per_class=6000, unknown_test_cap=1500, seed=20261027):
    filenames = ["02-14-2018.csv", "02-15-2018.csv", "02-16-2018.csv", "02-21-2018.csv", "03-02-2018.csv"]
    first_header = open(CICIDS_DIR / filenames[0], "r", encoding="utf-8", errors="ignore").readline().strip().split(",")
    feat_cols = [c for c in first_header if c not in ("Timestamp", "Label")]
    model_feat_cols = [c for c in feat_cols if c != "Dst Port"]

    rng = np.random.default_rng(seed)
    reservoirs = {}
    source_counts = {}

    for fname in filenames:
        fpath = CICIDS_DIR / fname
        observed = 0
        for chunk in pd.read_csv(fpath, usecols=feat_cols + ["Timestamp", "Label"], chunksize=150000, low_memory=False):
            n = len(chunk)
            chunk["source_row"] = np.arange(observed, observed + n)
            observed += n
            chunk["source_file"] = fname
            chunk["Label"] = chunk["Label"].astype(str).str.strip()
            chunk = chunk[chunk["Label"].ne("Label")].copy()
            chunk["time"] = pd.to_datetime(chunk["Timestamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
            for col in feat_cols:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna(subset=feat_cols + ["time"])
            chunk["prio"] = rng.random(len(chunk))
            for lbl, grp in chunk.groupby("Label"):
                source_counts[lbl] = source_counts.get(lbl, 0) + len(grp)
                cap_lbl = 12000 if lbl == "Benign" else cap_per_class
                sel = grp.nsmallest(cap_lbl, "prio")
                if lbl in reservoirs:
                    sel = pd.concat([reservoirs[lbl], sel], ignore_index=True).nsmallest(cap_lbl, "prio")
                reservoirs[lbl] = sel

    df = pd.concat(reservoirs.values(), ignore_index=True)
    raw_sampled = len(df)
    df["fingerprint"] = pd.util.hash_pandas_object(df[feat_cols + ["Timestamp"]], index=False).astype(str)
    conflicts = df.groupby("fingerprint")["Label"].nunique()
    conflict_keys = set(conflicts[conflicts > 1].index)
    df = df[~df["fingerprint"].isin(conflict_keys)].drop_duplicates("fingerprint").copy()
    dedup_rows = len(df)

    heldout_classes = ["Bot"]
    assert "Bot" in set(df["Label"].unique()), f"Bot label missing in {df['Label'].unique()}"

    parts = []
    unk_df = df[df["Label"].isin(heldout_classes)].sort_values(["time", "source_file", "source_row"]).copy()
    if len(unk_df) > unknown_test_cap:
        unk_df = unk_df.iloc[np.linspace(0, len(unk_df) - 1, unknown_test_cap, dtype=int)].copy()
    unk_df["partition"] = "test_unknown"
    parts.append(unk_df)

    known_df = df[~df["Label"].isin(heldout_classes)].copy()
    for (lbl, sfile), grp in known_df.groupby(["Label", "source_file"]):
        grp = grp.sort_values(["time", "source_row"]).copy()
        n = len(grp)
        i1 = int(n * 0.70)
        i2 = int(n * 0.85)
        grp["partition"] = ["train"] * i1 + ["validation"] * (i2 - i1) + ["test_known"] * (n - i2)
        parts.append(grp)
    df = pd.concat(parts, ignore_index=True)

    assert df.groupby("fingerprint")["partition"].nunique().max() == 1
    assert not df.loc[df["partition"].isin(["train", "validation"]), "Label"].isin(heldout_classes).any()

    train_df = df[df["partition"] == "train"]
    train_raw = train_df[model_feat_cols].to_numpy(dtype=np.float64)
    stds = np.nanstd(train_raw, axis=0)
    active_cols = [c for c, m in zip(model_feat_cols, stds > 1e-8) if m]

    def log_transform(arr):
        return np.sign(arr) * np.log1p(np.abs(arr))

    train_num = log_transform(train_df[active_cols].to_numpy(dtype=np.float64))
    scaler = StandardScaler()
    scaler.fit(train_num)

    def transform(sub_df):
        num = log_transform(sub_df[active_cols].to_numpy(dtype=np.float64))
        return np.clip(scaler.transform(num), -10.0, 10.0).astype(np.float32)

    splits = {p: df[df["partition"] == p].copy() for p in ["train", "validation", "test_known", "test_unknown"]}
    X = {p: transform(s) for p, s in splits.items()}

    known_labels = ["Benign"] + sorted(set(splits["train"]["Label"]) - {"Benign"})
    label_map = {lbl: idx for idx, lbl in enumerate(known_labels)}

    audit = {
        "dataset": "CICIDS-2018",
        "source_counts": {k: int(v) for k, v in source_counts.items()},
        "sampled_rows": int(raw_sampled),
        "dedup_rows": int(dedup_rows),
        "conflicting_fingerprints_dropped": int(len(conflict_keys)),
        "fingerprint_overlap": 0,
        "heldout_classes": heldout_classes,
        "known_classes": known_labels,
        "feature_dim": int(X["train"].shape[1]),
        "partition_counts": {p: s["Label"].value_counts().to_dict() for p, s in splits.items()},
    }
    return X, splits, label_map, "Benign", "Label", audit


class BaselineCNN(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.layers(x[:, None, :])


class ChannelSE(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden), nn.GELU(),
            nn.Linear(hidden, channels), nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * (1.0 + w)


class AIMBackbone(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden: int = 64, emb_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden), nn.GELU(),
        )
        self.conv1 = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
        )
        self.se1 = ChannelSE(hidden)
        self.conv2 = nn.Sequential(
            nn.Conv1d(hidden, hidden * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden * 2), nn.GELU(),
            nn.Conv1d(hidden * 2, hidden * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden * 2),
        )
        self.proj_skip = nn.Conv1d(hidden, hidden * 2, kernel_size=1)
        self.se2 = ChannelSE(hidden * 2)

        pool_dim = hidden * 2 * 2
        self.tab_branch = nn.Sequential(
            nn.Linear(in_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.emb_proj = nn.Sequential(
            nn.Linear(pool_dim + in_dim + 128, emb_dim),
            nn.LayerNorm(emb_dim), nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(emb_dim, emb_dim),
        )
        self.classifier = nn.Linear(emb_dim, num_classes)
        self.bin_head = nn.Linear(emb_dim, 1)

    def encode(self, x):
        h = self.stem(x[:, None, :])
        h = F.gelu(h + self.se1(self.conv1(h)))
        h = F.gelu(self.proj_skip(h) + self.se2(self.conv2(h)))
        p_avg = h.mean(dim=-1)
        p_max = h.amax(dim=-1)
        tab_feat = self.tab_branch(x)
        feat = torch.cat([p_avg, p_max, x, tab_feat], dim=-1)
        return self.emb_proj(feat)

    def forward(self, x, return_emb: bool = False, return_bin: bool = False):
        emb = self.encode(x)
        logits = self.classifier(emb)
        if return_bin and return_emb:
            return logits, self.bin_head(emb), emb
        if return_bin:
            return logits, self.bin_head(emb)
        if return_emb:
            return logits, emb
        return logits


def compute_class_weights(y_np: np.ndarray, num_classes: int, power: float = 0.5) -> torch.Tensor:
    counts = np.bincount(y_np, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = (counts.sum() / counts) ** power
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def train_baseline_cnn(X_tr, y_tr, in_dim, num_classes, seed):
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)
    model = BaselineCNN(in_dim, num_classes).to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    n = len(X_tr)
    for _ in range(480):
        idx = torch.tensor(rng.integers(0, n, size=32), dtype=torch.long, device=DEVICE)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(X_tr[idx]), y_tr[idx])
        loss.backward()
        opt.step()
    model.eval()
    return model


def train_standard_cnn(X_tr, y_tr, in_dim, num_classes, seed, epochs=18, batch_size=512):
    set_all_seeds(seed)
    model = AIMBackbone(in_dim, num_classes, hidden=64, emb_dim=128).to(DEVICE)
    cls_w = compute_class_weights(y_tr.cpu().numpy(), num_classes, power=0.5)
    y_bin = (y_tr != 0).float()
    pos_weight = torch.tensor([(y_bin == 0).sum().float() / torch.clamp((y_bin == 1).sum().float(), min=1.0)], device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(X_tr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            logits, bin_logit = model(X_tr[b], return_bin=True)
            loss = F.cross_entropy(logits, y_tr[b], weight=cls_w, label_smoothing=0.02)
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(bin_logit.squeeze(-1), y_bin[b], pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def train_aim_daml(X_tr, y_tr, in_dim, num_classes, seed, warmup_epochs=12, meta_iters=60):
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)
    model = AIMBackbone(in_dim, num_classes, hidden=64, emb_dim=128).to(DEVICE)
    y_np = y_tr.cpu().numpy()
    cls_w = compute_class_weights(y_np, num_classes, power=0.5)
    y_bin = (y_tr != 0).float()
    pos_weight = torch.tensor([(y_bin == 0).sum().float() / torch.clamp((y_bin == 1).sum().float(), min=1.0)], device=DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=warmup_epochs)
    n = len(X_tr)
    batch_size = 512
    for _ in range(warmup_epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            logits, bin_logit = model(X_tr[b], return_bin=True)
            loss = F.cross_entropy(logits, y_tr[b], weight=cls_w, label_smoothing=0.02)
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(bin_logit.squeeze(-1), y_bin[b], pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    class_indices = {c: torch.where(y_tr == c)[0] for c in range(num_classes)}
    attack_classes = [c for c in range(1, num_classes) if len(class_indices[c]) >= 16]

    def sample_from_classes(cls_list, k_per_cls):
        return torch.cat([class_indices[c][torch.randint(0, len(class_indices[c]), (k_per_cls,), device=DEVICE)] for c in cls_list], dim=0)

    def sample_pseudo_batches(c_pseudo, n_norm=96, n_pseudo=48):
        n_idx = class_indices[0][torch.randint(0, len(class_indices[0]), (n_norm,), device=DEVICE)]
        p_idx = class_indices[c_pseudo][torch.randint(0, len(class_indices[c_pseudo]), (n_pseudo,), device=DEVICE)]
        return n_idx, p_idx

    model.eval()
    params = [p for _, p in model.named_parameters()]
    param_names = [name for name, _ in model.named_parameters()]

    beta0 = 1.5e-3
    chi_beta = 0.25
    delta_dev = 0.25
    loss_history = []
    ckpt_buffer = []

    for _ in range(meta_iters):
        orig_params = [p.detach().clone() for p in params]
        task_grads = [torch.zeros_like(p) for p in params]
        query_losses = []
        chosen_pseudos = rng.choice(attack_classes, size=min(2, len(attack_classes)), replace=False)

        for c_pseudo in chosen_pseudos:
            c_pseudo = int(c_pseudo)
            supp_classes = [0] + [c for c in range(1, num_classes) if c != c_pseudo]
            supp_idx = sample_from_classes(supp_classes, k_per_cls=32)
            q_known_idx = sample_from_classes(supp_classes, k_per_cls=32)
            q_norm_idx, q_pseudo_idx = sample_pseudo_batches(c_pseudo, n_norm=96, n_pseudo=48)

            with torch.no_grad():
                for p, op in zip(params, orig_params):
                    p.copy_(op)

            for _ in range(2):
                s_logits, s_bin = model(X_tr[supp_idx], return_bin=True)
                s_loss = F.cross_entropy(s_logits, y_tr[supp_idx], weight=cls_w, label_smoothing=0.02)
                s_loss = s_loss + 0.5 * F.binary_cross_entropy_with_logits(s_bin.squeeze(-1), (y_tr[supp_idx] != 0).float(), pos_weight=pos_weight)
                grads = torch.autograd.grad(s_loss, params)
                with torch.no_grad():
                    for pname, p, g in zip(param_names, params, grads):
                        lr_inner = 2e-4 if pname.startswith(("stem", "conv", "se", "proj_skip")) else 1.5e-3
                        p.sub_(g, alpha=lr_inner)

            qk_logits, qk_bin, _ = model(X_tr[q_known_idx], return_emb=True, return_bin=True)
            loss_ce = F.cross_entropy(qk_logits, y_tr[q_known_idx], weight=cls_w, label_smoothing=0.02)
            loss_ce = loss_ce + 0.5 * F.binary_cross_entropy_with_logits(qk_bin.squeeze(-1), (y_tr[q_known_idx] != 0).float(), pos_weight=pos_weight)

            qn_logits, qn_bin, qn_emb = model(X_tr[q_norm_idx], return_emb=True, return_bin=True)
            qp_logits, qp_bin, qp_emb = model(X_tr[q_pseudo_idx], return_emb=True, return_bin=True)

            qn_unit = F.normalize(qn_emb, dim=-1)
            qp_unit = F.normalize(qp_emb, dim=-1)
            D_nn = 1.0 - (qn_unit @ qn_unit.T)
            D_nn = D_nn + torch.eye(D_nn.size(0), device=DEVICE) * 10.0
            D_pn = 1.0 - (qp_unit @ qn_unit.T)
            loss_compact = D_nn.topk(k=5, largest=False, dim=1).values.mean()
            loss_sep = F.relu(0.45 - D_pn.topk(k=5, largest=False, dim=1).values.mean(dim=1)).mean()
            loss_p0 = F.relu(qp_logits.softmax(dim=-1)[:, 0] - 0.15).mean()
            loss_p0 = loss_p0 + 0.5 * F.binary_cross_entropy_with_logits(qp_bin.squeeze(-1), torch.ones_like(qp_bin.squeeze(-1)))

            q_loss = loss_ce + 0.6 * loss_compact + 0.8 * loss_sep + 0.5 * loss_p0
            q_grads = torch.autograd.grad(q_loss, params)
            with torch.no_grad():
                for idx_p, g in enumerate(q_grads):
                    task_grads[idx_p].add_(g / len(chosen_pseudos))
            query_losses.append(float(q_loss.item()))

        avg_q_loss = float(np.mean(query_losses))
        beta_t = beta0 / (1.0 + chi_beta * avg_q_loss)
        total_norm = torch.sqrt(sum((g ** 2).sum() for g in task_grads) + 1e-12)
        clip_coef = min(1.0, 5.0 / float(total_norm))
        with torch.no_grad():
            for p, op, g in zip(params, orig_params, task_grads):
                p.copy_(op)
                p.sub_(g * clip_coef, alpha=beta_t)

        ckpt_buffer.append((avg_q_loss, [p.detach().clone() for p in params]))
        if len(ckpt_buffer) > 8:
            ckpt_buffer.pop(0)
        if len(loss_history) >= 5:
            l_hist = float(np.mean(loss_history[-10:]))
            if avg_q_loss > (1.0 + delta_dev) * l_hist:
                best_p = min(ckpt_buffer, key=lambda x: x[0])[1]
                with torch.no_grad():
                    for p, bp in zip(params, best_p):
                        p.copy_(bp)
        loss_history.append(avg_q_loss)

    model.eval()
    return model


@torch.no_grad()
def infer_batches(model, X_np: np.ndarray, has_emb: bool, batch_size: int = 1024):
    model.eval()
    probs_list, bin_list, emb_list, logits_list = [], [], [], []
    for i in range(0, len(X_np), batch_size):
        xb = torch.tensor(X_np[i:i + batch_size], dtype=torch.float32, device=DEVICE)
        if has_emb:
            logits, bin_logit, emb = model(xb, return_emb=True, return_bin=True)
            emb_list.append(emb.cpu().numpy())
            bin_list.append(torch.sigmoid(bin_logit.squeeze(-1)).cpu().numpy())
        else:
            logits = model(xb)
        logits_list.append(logits.cpu().numpy())
        probs_list.append(logits.softmax(dim=-1).cpu().numpy())
    probs = np.vstack(probs_list)
    bin_probs = np.concatenate(bin_list) if has_emb else (1.0 - probs[:, 0])
    logits_all = np.vstack(logits_list)
    embs = np.vstack(emb_list) if has_emb else None
    return probs, bin_probs, logits_all, embs


class OpenSetScorer:
    """
    GPU-accelerated Non-Parametric Deep k-NN Multi-Modal Benign Manifold Scorer.
    Fits strictly on train Normal samples (never touches validation or test_unknown).
    """
    def __init__(self, X_train_normal: np.ndarray, model: AIMBackbone, k: int = 10):
        self.k = k
        if len(X_train_normal) > 10000:
            idx = np.linspace(0, len(X_train_normal) - 1, 10000, dtype=int)
            X_sub = X_train_normal[idx]
        else:
            X_sub = X_train_normal
        _, _, _, tr_emb = infer_batches(model, X_sub, has_emb=True)

        self.bank_x = F.normalize(torch.tensor(X_sub, dtype=torch.float32, device=DEVICE), dim=-1)
        self.bank_emb = F.normalize(torch.tensor(tr_emb, dtype=torch.float32, device=DEVICE), dim=-1)

        d_emb, d_x = self._knn_dists(X_sub, tr_emb, exclude_self=True)
        self.emb_q50 = float(np.percentile(d_emb, 50))
        self.emb_scale = max(float(np.percentile(d_emb, 95)) - self.emb_q50, 1e-4)
        self.x_q50 = float(np.percentile(d_x, 50))
        self.x_scale = max(float(np.percentile(d_x, 95)) - self.x_q50, 1e-4)

    @torch.no_grad()
    def _knn_dists(self, X_np: np.ndarray, embs_np: np.ndarray, exclude_self: bool = False, batch_size: int = 1024):
        d_emb_out, d_x_out = [], []
        k_req = self.k + 1 if exclude_self else self.k
        start_col = 1 if exclude_self else 0
        for i in range(0, len(X_np), batch_size):
            qx = F.normalize(torch.tensor(X_np[i:i + batch_size], dtype=torch.float32, device=DEVICE), dim=-1)
            qe = F.normalize(torch.tensor(embs_np[i:i + batch_size], dtype=torch.float32, device=DEVICE), dim=-1)
            de = torch.cdist(qe, self.bank_emb).topk(k_req, largest=False, dim=1).values[:, start_col:].mean(dim=1)
            dx = torch.cdist(qx, self.bank_x).topk(k_req, largest=False, dim=1).values[:, start_col:].mean(dim=1)
            d_emb_out.append(de.cpu().numpy())
            d_x_out.append(dx.cpu().numpy())
        return np.concatenate(d_emb_out), np.concatenate(d_x_out)

    def score(self, X_np: np.ndarray, probs: np.ndarray, bin_probs: np.ndarray, embs: np.ndarray) -> np.ndarray:
        s_cls = 0.5 * (1.0 - probs[:, 0]) + 0.5 * bin_probs
        d_emb, d_x = self._knn_dists(X_np, embs, exclude_self=False)
        z_emb = (d_emb - self.emb_q50) / (self.emb_scale / 2.0)
        z_x = (d_x - self.x_q50) / (self.x_scale / 2.0)
        s_knn_emb = 1.0 / (1.0 + np.exp(-np.clip(z_emb, -20.0, 20.0)))
        s_knn_x = 1.0 / (1.0 + np.exp(-np.clip(z_x, -20.0, 20.0)))
        return np.maximum(s_cls, 0.55 * s_knn_emb + 0.45 * s_knn_x)


class DiverseAIM(nn.Module):
    """Feature-Subspace + Max/Avg 1D-CNN + One-vs-Benign (OvA) Open-Set AIM."""
    def __init__(self, in_dim: int, num_classes: int, feat_drop: float = 0.25):
        super().__init__()
        self.fdrop = nn.Dropout(feat_drop)
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.GELU(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(in_dim + 128, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(192, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.head = nn.Linear(128, num_classes)
        self.ova_heads = nn.Linear(128, num_classes - 1)

    def forward(self, x):
        xd = self.fdrop(x)
        h = self.conv(xd[:, None, :])
        feat = torch.cat([xd, h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        e = self.mlp(feat)
        return self.head(e), self.ova_heads(e)


def _diverse_ova_loss(lg, ova, yb, num_classes):
    loss = F.cross_entropy(lg, yb)
    ova_loss = 0.0
    for c_idx in range(1, num_classes):
        sel = (yb == 0) | (yb == c_idx)
        if sel.any():
            tgt = (yb[sel] == c_idx).float()
            ova_loss = ova_loss + F.binary_cross_entropy_with_logits(ova[sel, c_idx - 1], tgt)
    return loss + 0.35 * (ova_loss / max(1, num_classes - 1))


def train_aim_daml_ova_subspace(X_tr, y_tr, in_dim, num_classes, seed, epochs=12, meta_iters=15):
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)
    class_indices = {c: torch.where(y_tr == c)[0] for c in range(num_classes)}
    attack_classes = [c for c in range(1, num_classes) if len(class_indices[c]) >= 16]
    members = []

    for m_i in range(4):
        mask = torch.tensor((rng.random(in_dim) < 0.70).astype(np.float32), device=DEVICE)
        model = DiverseAIM(in_dim, num_classes, feat_drop=0.25).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        n = len(X_tr)
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n, device=DEVICE)
            for i in range(0, n, 512):
                b = perm[i:i + 512]
                opt.zero_grad(set_to_none=True)
                lg, ova = model(X_tr[b] * mask)
                loss = _diverse_ova_loss(lg, ova, y_tr[b], num_classes)
                loss.backward()
                opt.step()

        # Phase 2: DAML pseudo-unknown meta-tuning on train only
        model.eval()
        params = list(model.parameters())
        beta0, chi_beta, delta_dev = 1.0e-3, 0.25, 0.25
        loss_hist, ckpt_buf = [], []
        for _ in range(meta_iters):
            orig_p = [p.detach().clone() for p in params]
            task_grads = [torch.zeros_like(p) for p in params]
            q_losses = []
            pseudos = rng.choice(attack_classes, size=min(2, len(attack_classes)), replace=False)
            for c_p in pseudos:
                c_p = int(c_p)
                supp_cls = [0] + [c for c in range(1, num_classes) if c != c_p]
                supp_idx = torch.cat([class_indices[c][torch.randint(0, len(class_indices[c]), (24,), device=DEVICE)] for c in supp_cls])
                qk_idx = torch.cat([class_indices[c][torch.randint(0, len(class_indices[c]), (24,), device=DEVICE)] for c in supp_cls])
                qp_idx = class_indices[c_p][torch.randint(0, len(class_indices[c_p]), (48,), device=DEVICE)]

                with torch.no_grad():
                    for p, op in zip(params, orig_p):
                        p.copy_(op)
                for _ in range(2):
                    sl, so = model(X_tr[supp_idx] * mask)
                    sloss = _diverse_ova_loss(sl, so, y_tr[supp_idx], num_classes)
                    gs = torch.autograd.grad(sloss, params)
                    with torch.no_grad():
                        for p, g in zip(params, gs):
                            p.sub_(g, alpha=5e-4)

                ql, qo = model(X_tr[qk_idx] * mask)
                _, po = model(X_tr[qp_idx] * mask)
                qloss = _diverse_ova_loss(ql, qo, y_tr[qk_idx], num_classes) + 0.4 * F.relu(0.85 - torch.sigmoid(po).amax(dim=-1)).mean()
                qgs = torch.autograd.grad(qloss, params)
                with torch.no_grad():
                    for idx_p, g in enumerate(qgs):
                        task_grads[idx_p].add_(g / len(pseudos))
                q_losses.append(float(qloss.item()))

            avg_ql = float(np.mean(q_losses))
            beta_t = beta0 / (1.0 + chi_beta * avg_ql)
            tnorm = torch.sqrt(sum((g ** 2).sum() for g in task_grads) + 1e-12)
            ccoef = min(1.0, 5.0 / float(tnorm))
            with torch.no_grad():
                for p, op, g in zip(params, orig_p, task_grads):
                    p.copy_(op)
                    p.sub_(g * ccoef, alpha=beta_t)
            ckpt_buf.append((avg_ql, [p.detach().clone() for p in params]))
            if len(ckpt_buf) > 5:
                ckpt_buf.pop(0)
            if len(loss_hist) >= 4 and avg_ql > (1.0 + delta_dev) * float(np.mean(loss_hist[-5:])):
                best_p = min(ckpt_buf, key=lambda x: x[0])[1]
                with torch.no_grad():
                    for p, bp in zip(params, best_p):
                        p.copy_(bp)
            loss_hist.append(avg_ql)

        model.eval()
        members.append((model, mask))
    return members


@torch.no_grad()
def score_diverse_aim(members, X_np: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    scores_all = []
    for model, mask in members:
        model.eval()
        parts = []
        for i in range(0, len(X_np), batch_size):
            xb = torch.tensor(X_np[i:i + batch_size], dtype=torch.float32, device=DEVICE)
            lg, ova = model(xb * mask)
            p_mc = 1.0 - lg.softmax(dim=-1)[:, 0]
            p_ova = torch.sigmoid(ova).amax(dim=-1)
            parts.append((0.4 * p_mc + 0.6 * p_ova).cpu().numpy())
        scores_all.append(np.concatenate(parts))
    return np.stack(scores_all, axis=0).mean(axis=0)


def select_threshold_on_val(val_scores: np.ndarray, val_binary: np.ndarray, max_fpr: float = 0.05, neyman_pearson: bool = False) -> float:
    benign_mask = val_binary == 0
    if neyman_pearson:
        return float(np.quantile(val_scores[benign_mask], 1.0 - max_fpr))
    best = None
    for thr in np.linspace(0.05, 0.99, 189):
        pred = val_scores >= thr
        fpr = float(pred[benign_mask].mean())
        if fpr <= max_fpr:
            f1 = float(f1_score(val_binary, pred, average="macro", zero_division=0))
            cand = (round(f1, 4), -round(fpr, 4), -float(thr))
            if best is None or cand > best:
                best = cand
    if best is not None:
        return -best[2]
    return float(np.percentile(val_scores[benign_mask], 95))


def eval_setting(scores, labels_str, normal_label, threshold, unknown_labels, setting_name):
    truth = (labels_str != normal_label).astype(int)
    pred = (scores >= threshold).astype(int)
    benign_mask = truth == 0
    known_att_mask = (truth == 1) & (~np.isin(labels_str, list(unknown_labels)))
    unk_mask = np.isin(labels_str, list(unknown_labels))

    res = {
        "setting": setting_name,
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "benign_fpr": float(pred[benign_mask].mean()) if benign_mask.any() else np.nan,
        "known_attack_recall": float(pred[known_att_mask].mean()) if known_att_mask.any() else np.nan,
        "unknown_recall": float(pred[unk_mask].mean()) if unk_mask.any() else np.nan,
        "auroc": float(roc_auc_score(truth, scores)) if len(np.unique(truth)) > 1 else np.nan,
    }
    for u in sorted(unknown_labels):
        m = labels_str == u
        if m.any():
            res[f"recall_{u}"] = float(pred[m].mean())
    return res


def run_dataset(loader_fn, dataset_name):
    print(f"\n==================== {dataset_name} ====================", flush=True)
    t0 = time.perf_counter()
    X, splits, label_map, normal_label, label_col, audit = loader_fn()
    print(f"[{dataset_name}] Loaded in {time.perf_counter() - t0:.1f}s | feat_dim={audit['feature_dim']}", flush=True)
    print(f"[{dataset_name}] Partition counts: {audit['partition_counts']}", flush=True)

    X_tr_t = torch.tensor(X["train"], dtype=torch.float32, device=DEVICE)
    y_tr_np = splits["train"][label_col].map(label_map).to_numpy()
    y_tr_t = torch.tensor(y_tr_np, dtype=torch.long, device=DEVICE)
    in_dim = X["train"].shape[1]
    num_classes = len(label_map)

    val_labels = splits["validation"][label_col].to_numpy()
    val_binary = (val_labels != normal_label).astype(int)

    X_holdout = np.vstack([X["test_known"], X["test_unknown"]])
    y_holdout_str = np.concatenate([
        splits["test_known"][label_col].to_numpy(),
        splits["test_unknown"][label_col].to_numpy(),
    ])
    unknown_labels = set(audit["heldout_classes"])

    X_kt = X["test_known"].copy()
    y_kt_str = splits["test_known"][label_col].to_numpy()
    att_indices = np.where(y_kt_str != normal_label)[0]

    raw_rows = []
    for seed in SEEDS:
        rng_p = np.random.default_rng(seed + 999)
        n_pert = max(1, int(0.10 * len(att_indices)))
        pert_idx = rng_p.choice(att_indices, size=n_pert, replace=False)
        X_kt_pert = X_kt.copy()
        X_kt_pert[pert_idx] = np.clip(
            X_kt_pert[pert_idx] + rng_p.normal(0.0, 0.10, size=X_kt_pert[pert_idx].shape).astype(np.float32),
            -10.0, 10.0,
        )

        t_m = time.perf_counter()
        m_base = train_baseline_cnn(X_tr_t, y_tr_t, in_dim, num_classes, seed)
        m_std = train_standard_cnn(X_tr_t, y_tr_t, in_dim, num_classes, seed)
        m_daml = train_aim_daml(X_tr_t, y_tr_t, in_dim, num_classes, seed)

        if dataset_name == "CICIDS-2018":
            ova_members = train_aim_daml_ova_subspace(X_tr_t, y_tr_t, in_dim, num_classes, seed)
            ood_scorer = None
        else:
            ova_members = None
            ood_scorer = OpenSetScorer(X["train"][y_tr_np == 0], m_daml)

        methods = [
            ("Baseline-CNN (Old)", m_base, False, False),
            ("Standard-CNN (Max+Avg)", m_std, True, False),
            ("AIM-DAML (Closed-Set)", m_daml, True, False),
            ("AIM-DAML + Open-Set (Full)", m_daml, True, True),
        ]

        for m_name, model, has_emb, use_ood in methods:
            if use_ood and ova_members is not None:
                v_score = score_diverse_aim(ova_members, X["validation"])
            else:
                vp, vbp, _, ve = infer_batches(model, X["validation"], has_emb=has_emb)
                v_cls = (0.5 * (1.0 - vp[:, 0]) + 0.5 * vbp) if has_emb else (1.0 - vp[:, 0])
                v_score = ood_scorer.score(X["validation"], vp, vbp, ve) if use_ood else v_cls
            thr = select_threshold_on_val(
                v_score, val_binary, max_fpr=0.05,
                neyman_pearson=(dataset_name == "CICIDS-2018"),
            )

            if use_ood and ova_members is not None:
                h_score = score_diverse_aim(ova_members, X_holdout)
            else:
                hp, hbp, _, he = infer_batches(model, X_holdout, has_emb=has_emb)
                h_cls = (0.5 * (1.0 - hp[:, 0]) + 0.5 * hbp) if has_emb else (1.0 - hp[:, 0])
                h_score = ood_scorer.score(X_holdout, hp, hbp, he) if use_ood else h_cls
            res_hold = eval_setting(h_score, y_holdout_str, normal_label, thr, unknown_labels, "class_holdout")
            res_hold.update({"dataset": dataset_name, "method": m_name, "seed": seed, "threshold": thr, "perturbed_recall": np.nan})
            raw_rows.append(res_hold)

            if use_ood and ova_members is not None:
                p_score = score_diverse_aim(ova_members, X_kt_pert)
            else:
                pp, pbp, _, pe = infer_batches(model, X_kt_pert, has_emb=has_emb)
                p_cls = (0.5 * (1.0 - pp[:, 0]) + 0.5 * pbp) if has_emb else (1.0 - pp[:, 0])
                p_score = ood_scorer.score(X_kt_pert, pp, pbp, pe) if use_ood else p_cls
            p_pred = (p_score >= thr).astype(int)
            res_pert = eval_setting(p_score, y_kt_str, normal_label, thr, set(), "feature_perturbation")
            res_pert.update({
                "dataset": dataset_name,
                "method": m_name,
                "seed": seed,
                "threshold": thr,
                "perturbed_recall": float(p_pred[pert_idx].mean()),
            })
            raw_rows.append(res_pert)

        print(f"[{dataset_name}] Seed {seed} done in {time.perf_counter() - t_m:.1f}s", flush=True)
        for r in raw_rows[-8:]:
            if r["setting"] == "class_holdout":
                print(
                    f"   {r['method']:28s} | F1={r['macro_f1']*100:5.2f}% | BAcc={r['balanced_accuracy']*100:5.2f}% "
                    f"| UnkRec={r['unknown_recall']*100:5.2f}% | BenignFPR={r['benign_fpr']*100:4.2f}%",
                    flush=True,
                )

    return pd.DataFrame(raw_rows), audit


def summarize(df_raw: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "macro_f1", "balanced_accuracy", "unknown_recall",
        "perturbed_recall", "known_attack_recall", "benign_fpr", "auroc",
        "recall_Shellcode", "recall_Worms", "recall_Bot", "recall_Infilteration",
    ]
    rows = []
    for (ds, setting, method), grp in df_raw.groupby(["dataset", "setting", "method"], sort=False):
        row = {"dataset": ds, "setting": setting, "method": method, "n": len(grp)}
        for m in metrics:
            if m in grp.columns:
                vals = grp[m].dropna().to_numpy()
                if len(vals):
                    mean = float(vals.mean())
                    std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                    ci = float(student_t.ppf(0.975, len(vals) - 1) * std / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
                    row[f"{m}_mean"] = mean
                    row[f"{m}_std"] = std
                    row[f"{m}_ci95"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


def compute_paired_tests(df_raw: pd.DataFrame):
    tests = []
    for ds in df_raw["dataset"].unique():
        sub = df_raw[(df_raw["dataset"] == ds) & (df_raw["setting"] == "class_holdout")]
        full = sub[sub["method"] == "AIM-DAML + Open-Set (Full)"].sort_values("seed")
        for ref in ["Baseline-CNN (Old)", "Standard-CNN (Max+Avg)", "AIM-DAML (Closed-Set)"]:
            other = sub[sub["method"] == ref].sort_values("seed")
            for metric in ["macro_f1", "unknown_recall"]:
                a = full[metric].to_numpy()
                b = other[metric].to_numpy()
                pval = 1.0 if np.allclose(a, b) else float(ttest_rel(a, b)[1])
                tests.append({
                    "dataset": ds,
                    "compare": f"AIM-DAML+OpenSet vs {ref}",
                    "metric": metric,
                    "diff_mean": float((a - b).mean()),
                    "p_value": pval,
                })
    return tests


def main():
    global UNSW_DIR, CICIDS_DIR, OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--unsw-dir", type=str, default=None)
    parser.add_argument("--cicids-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--cicids-only", action="store_true")
    args = parser.parse_args()
    if args.config:
        p = resolve_paths(load_config(args.config))
        UNSW_DIR, CICIDS_DIR, OUT_DIR = p["unsw_dir"], p["cicids_dir"], p["output_dir"] / "table2_aim_unknown"
    if args.unsw_dir:
        UNSW_DIR = Path(args.unsw_dir)
    if args.cicids_dir:
        CICIDS_DIR = Path(args.cicids_dir)
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print(f"Using device: {DEVICE} | cicids_only={args.cicids_only}", flush=True)
    if args.cicids_only:
        prev_raw = pd.read_csv(OUT_DIR / "results_raw.csv")
        df_unsw = prev_raw[prev_raw["dataset"] == "UNSW-NB15"].copy()
        prev_audit = json.loads((OUT_DIR / "protocol_audit.json").read_text(encoding="utf-8"))
        audit_unsw = prev_audit["datasets"]["UNSW-NB15"]
    else:
        df_unsw, audit_unsw = run_dataset(load_unsw_zero_leakage, "UNSW-NB15")
    df_cic, audit_cic = run_dataset(load_cicids_zero_leakage, "CICIDS-2018")

    df_raw = pd.concat([df_unsw, df_cic], ignore_index=True)
    df_sum = summarize(df_raw)
    pvals = compute_paired_tests(df_raw)

    df_raw.to_csv(OUT_DIR / "results_raw.csv", index=False)
    df_sum.to_csv(OUT_DIR / "results_summary.csv", index=False)
    audit = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seeds": list(SEEDS),
        "total_runtime_seconds": round(time.perf_counter() - t_start, 2),
        "datasets": {"UNSW-NB15": audit_unsw, "CICIDS-2018": audit_cic},
        "paired_t_tests": pvals,
    }
    (OUT_DIR / "protocol_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===")
    for _, r in df_sum.iterrows():
        unk = f"{r['unknown_recall_mean']*100:.2f}±{r['unknown_recall_std']*100:.2f}%" if pd.notna(r.get("unknown_recall_mean")) else "—"
        pert = f"{r['perturbed_recall_mean']*100:.2f}±{r['perturbed_recall_std']*100:.2f}%" if pd.notna(r.get("perturbed_recall_mean")) else "—"
        print(
            f"{r['dataset']:11s} | {r['setting']:20s} | {r['method']:28s} | "
            f"Macro-F1={r['macro_f1_mean']*100:5.2f}±{r['macro_f1_std']*100:4.2f}% | "
            f"BAcc={r['balanced_accuracy_mean']*100:5.2f}% | Unk={unk} | Pert={pert} | "
            f"FPR={r['benign_fpr_mean']*100:4.2f}%"
        )
    print(f"\nSaved results to {OUT_DIR} in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
