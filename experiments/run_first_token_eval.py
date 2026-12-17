"""Unified GPU End-to-End Runtime Benchmark for Table IV and Table V (R = 5, First-Token Logit Inference)."""

import argparse
import csv
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from llama_cpp import Llama  # noqa: E402
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from amds.config import load_config, resolve_paths  # noqa: E402
from amds.packet_aim_runtime import OnlineDAML, PacketAIM, aim_loss, packet_tensor  # noqa: E402
from amds.qwen_predictor import prepare_class_token_ids, qwen_first_token_predict  # noqa: E402
from amds.baseline_schedulers import (  # noqa: E402
    SCHEDULER_TYPES,
    evaluate_runtime_metrics,
    make_profiles,
    pairwise_diversity,
    stable_seed,
)
from amds.window_latency_runtime import WeightQ, executor_values  # noqa: E402

_CFG = load_config()
_PATHS = resolve_paths(_CFG)
CICIDS_DIR = _PATHS["cicids_dir"]
UNSW_DIR = _PATHS["unsw_dir"]
QWEN_GGUF = _PATHS["qwen_gguf"]
DEFAULT_OUT_DIR = _PATHS["output_dir"] / "runtime_first_token"

CICIDS_CLASSES = ["benign", "dos", "brute_force", "bot", "infiltration", "other"]
UNSW_CLASSES = [
    "normal",
    "generic",
    "exploits",
    "fuzzers",
    "dos",
    "reconnaissance",
    "analysis",
    "backdoor",
    "shellcode",
    "worms",
]


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = (len(ordered) - 1) * q
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def map_cicids_label(raw: str) -> int:
    s = str(raw).strip().lower()
    if s == "benign":
        return 0
    if "dos" in s:
        return 1
    if "brute" in s:
        return 2
    if s == "bot":
        return 3
    if "infilt" in s:
        return 4
    return 5


def map_unsw_label(raw: str) -> int:
    s = str(raw).strip().lower()
    if s in UNSW_CLASSES:
        return UNSW_CLASSES.index(s)
    return 0


def load_real_cicids(max_per_file: int = 1200, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    files = [
        "02-14-2018.csv",
        "02-15-2018.csv",
        "02-16-2018.csv",
        "02-21-2018.csv",
        "02-28-2018.csv",
        "03-02-2018.csv",
    ]
    frames = []
    for fn in files:
        p = CICIDS_DIR / fn
        if not p.exists():
            continue
        df = pd.read_csv(p, nrows=max_per_file * 4, low_memory=False)
        if "Label" in df.columns:
            df = df[df["Label"].astype(str).str.strip() != "Label"]
        if len(df) > max_per_file:
            df = df.sample(n=max_per_file, random_state=seed)
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    y = np.asarray([map_cicids_label(v) for v in full["Label"]], dtype=np.int64)
    drop_cols = [c for c in full.columns if c.strip().lower() in {"label", "timestamp", "dst port"}]
    feat_df = full.drop(columns=drop_cols, errors="ignore").apply(pd.to_numeric, errors="coerce")
    feat_df.replace([np.inf, -np.inf], np.nan, inplace=True)

    n = len(feat_df)
    perm = np.random.default_rng(seed).permutation(n)
    split = int(0.7 * n)
    tr_idx, te_idx = perm[:split], perm[split:]
    med = feat_df.iloc[tr_idx].median().fillna(0.0)
    x_tr = feat_df.iloc[tr_idx].fillna(med).fillna(0.0).to_numpy(dtype=np.float64)
    x_te = feat_df.iloc[te_idx].fillna(med).fillna(0.0).to_numpy(dtype=np.float64)
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd[sd < 1e-6] = 1.0
    x_tr = np.clip((x_tr - mu) / sd, -8.0, 8.0).astype(np.float32)
    x_te = np.clip((x_te - mu) / sd, -8.0, 8.0).astype(np.float32)
    return x_tr, y[tr_idx], x_te, y[te_idx]


def load_real_unsw(max_train: int = 5000, max_test: int = 3000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tr_df = pd.read_csv(UNSW_DIR / "UNSW_NB15_training-set.csv", low_memory=False)
    te_df = pd.read_csv(UNSW_DIR / "UNSW_NB15_testing-set.csv", low_memory=False)
    if len(tr_df) > max_train:
        tr_df = tr_df.sample(n=max_train, random_state=seed)
    if len(te_df) > max_test:
        te_df = te_df.sample(n=max_test, random_state=seed + 1)

    y_tr = np.asarray([map_unsw_label(v) for v in tr_df["attack_cat"]], dtype=np.int64)
    y_te = np.asarray([map_unsw_label(v) for v in te_df["attack_cat"]], dtype=np.int64)

    drop_cols = {"id", "label", "attack_cat", "proto", "service", "state"}
    num_cols = [c for c in tr_df.columns if c.strip().lower() not in drop_cols]
    tr_num = tr_df[num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    te_num = te_df[num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    med = tr_num.median().fillna(0.0)
    x_tr = tr_num.fillna(med).fillna(0.0).to_numpy(dtype=np.float64)
    x_te = te_num.fillna(med).fillna(0.0).to_numpy(dtype=np.float64)
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd[sd < 1e-6] = 1.0
    x_tr = np.clip((x_tr - mu) / sd, -8.0, 8.0).astype(np.float32)
    x_te = np.clip((x_te - mu) / sd, -8.0, 8.0).astype(np.float32)
    return x_tr, y_tr, x_te, y_te


def features_to_windows(
    x: np.ndarray,
    y: np.ndarray,
    num_windows: int,
    seed: int,
    prefix: str,
) -> List[Dict[str, object]]:
    """Construct ordered 10-packet windows from real dataset flow vectors."""
    rng = np.random.default_rng(seed)
    n, dim = x.shape
    windows: List[Dict[str, object]] = []
    q_bytes = np.clip(((x + 8.0) / 16.0) * 255.0, 0.0, 255.0).astype(np.uint8)
    reps = (1486 // dim) + 1
    for w_idx in range(num_windows):
        cls = int(y[(w_idx * 10) % n])
        same = np.flatnonzero(y == cls)
        if len(same) >= 10:
            idxs = rng.choice(same, size=10, replace=False)
        else:
            idxs = np.asarray([(w_idx * 10 + k) % n for k in range(10)], dtype=np.int64)
        pkts = []
        dirs = []
        ts = [0.0]
        for k, row_i in enumerate(idxs):
            tiled = np.tile(q_bytes[row_i], reps)[:1486]
            pkts.append(tiled.tobytes())
            dirs.append(int(x[row_i, k % dim] >= 0.0))
            if k > 0:
                dt = float(max(1e-4, abs(x[row_i, 0]) * 0.015 + 0.002))
                ts.append(ts[-1] + dt)
        windows.append(
            {
                "identity": f"{prefix}-w{w_idx}",
                "logical_index": w_idx,
                "label": cls,
                "packets": pkts,
                "timestamps": np.asarray(ts, dtype=np.float64),
                "directions": np.asarray(dirs, dtype=np.int64),
            }
        )
    return windows


def train_aim_daml(
    windows_train: List[Dict[str, object]],
    windows_val: List[Dict[str, object]],
    num_classes: int,
    device: str,
    ckpt_path: Path,
    seed: int = 42,
) -> Tuple[PacketAIM, float, Dict[str, float]]:
    """Train PacketAIM offline with DAML meta-updates and calibrate validation loss."""
    torch.manual_seed(seed)
    model = PacketAIM(classes=num_classes, threshold=0.95).to(device)
    weights = torch.ones(num_classes, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    tensors = torch.cat([packet_tensor(w, device) for w in windows_train], dim=0)
    labels = torch.tensor([w["label"] for w in windows_train], dtype=torch.long, device=device)

    model.train()
    bs = 32
    for _epoch in range(4):
        perm = torch.randperm(len(tensors), device=device)
        for i in range(0, len(tensors), bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            loss = aim_loss(model, tensors[idx], labels[idx], weights)
            loss.backward()
            opt.step()

    daml = OnlineDAML(model, weights, inner_steps=3)
    rng = np.random.default_rng(seed)
    n_tr = len(tensors)
    for _ep in range(3):
        tasks = []
        for _task_i in range(2):
            chosen = rng.choice(n_tr, size=20, replace=False)
            s_idx = torch.as_tensor(chosen[:10], device=device)
            q_idx = torch.as_tensor(chosen[10:], device=device)
            tasks.append(
                {
                    "role": "development",
                    "support": (tensors[s_idx], labels[s_idx]),
                    "query": (tensors[q_idx], labels[q_idx]),
                    "support_ids": [f"s{int(i)}" for i in chosen[:10]],
                    "query_ids": [f"q{int(i)}" for i in chosen[10:]],
                }
            )
        daml.adapt(tasks)

    val_tensors = torch.cat([packet_tensor(w, device) for w in windows_val], dim=0)
    val_labels = torch.tensor([w["label"] for w in windows_val], dtype=torch.long, device=device)
    model.eval()
    with torch.inference_mode():
        val_loss = float(aim_loss(model, val_tensors, val_labels, weights).item())

    torch.save(model.state_dict(), ckpt_path)

    adapt_model = PacketAIM(classes=num_classes, threshold=0.95).to(device)
    adapt_model.load_state_dict(model.state_dict())
    adapt_daml = OnlineDAML(adapt_model, weights, inner_steps=5)
    daml_times = []
    for k in range(5):
        tasks = []
        for _task_i in range(2):
            chosen = rng.choice(n_tr, size=24, replace=False)
            s_idx = torch.as_tensor(chosen[:12], device=device)
            q_idx = torch.as_tensor(chosen[12:], device=device)
            tasks.append(
                {
                    "role": "development",
                    "support": (tensors[s_idx], labels[s_idx]),
                    "query": (tensors[q_idx], labels[q_idx]),
                    "support_ids": [f"s{k}_{int(i)}" for i in chosen[:12]],
                    "query_ids": [f"q{k}_{int(i)}" for i in chosen[12:]],
                }
            )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        adapt_daml.adapt(tasks)
        torch.cuda.synchronize()
        daml_times.append((time.perf_counter() - t0) * 1000.0)

    daml_stats = {
        "mean_ms": statistics.mean(daml_times),
        "median_ms": statistics.median(daml_times),
        "p95_ms": percentile(daml_times, 0.95),
    }
    return model, val_loss, daml_stats


def run_amds_benchmark(
    dataset_name: str,
    classes: List[str],
    model: PacketAIM,
    val_loss: float,
    windows: List[Dict[str, object]],
    llm: Llama,
    device: str,
    r: int,
    repeats: int,
    warmup: int,
    cycles_per_run: int,
    out_dir: Path,
    seed: int = 42,
    use_llm: bool = True,
) -> Dict[str, object]:
    """Run 5-run benchmark for AMDS (with real GPU Qwen3 first-token logits or cached fast-path)."""
    c_num = len(classes)
    model.eval()
    n_vocab = llm.n_vocab()
    class_ids, psi_suffix = prepare_class_token_ids(llm, c_num)
    run_means: List[float] = []
    comp_keys = [
        "packet_preprocessing_representation",
        "daml_cnn_perception",
        "aim_module_total",
        "qwen3_semantic_prediction",
        "llm_guided_scheduling",
        "sl_module_total",
        "control_publication_overhead",
        "complete_amds_cycle",
    ]
    all_samples: Dict[str, List[float]] = {k: [] for k in comp_keys}
    valid_pred_cnt = 0
    total_measured = 0
    fallback_cnt = 0
    prompt_tokens_total = 0
    invalid_samples: List[str] = []

    for rep in range(repeats):
        rep_seed = stable_seed(seed, dataset_name, "AMDS" if use_llm else "AMDS_fast", r, rep)
        rng = np.random.default_rng(rep_seed)
        q_learner = WeightQ(rep_seed)
        vulnerabilities = rng.uniform(0.05, 0.95, size=(10, c_num))
        vulnerabilities[:, 0] = 0.0
        reliability = rng.uniform(0.80, 1.0, size=10)
        confidence_hist = np.full(10, 0.5, dtype=np.float64)
        activated_at = np.zeros(10, dtype=np.float64)
        active: List[int] = []
        history = [np.full(c_num, 1.0 / c_num).tolist() for _ in range(9)]
        cached_psi = np.full(c_num, 1.0 / c_num, dtype=np.float64)
        cached_forecast = np.full(c_num, 1.0 / c_num, dtype=np.float64)
        cmd_path = out_dir / f"commands_{dataset_name}_{'e2e' if use_llm else 'fast'}_r{rep}.jsonl"
        if cmd_path.exists():
            cmd_path.unlink()

        aim_conf = math.exp(-val_loss)
        rep_cycle_totals: List[float] = []
        total_iters = warmup + cycles_per_run

        for cyc in range(total_iters):
            win = windows[(rep * total_iters + cyc) % len(windows)]

            torch.cuda.synchronize()
            t_cycle0 = time.perf_counter()
            t_aim0 = t_cycle0

            with torch.inference_mode():
                raw_tensor = packet_tensor(win, device)
                enhanced = model.features(raw_tensor)
            torch.cuda.synchronize()
            t_pre1 = time.perf_counter()

            with torch.inference_mode():
                first = model.block1(enhanced)
                early = model.early_head(first.mean(dim=(2, 3)))
                probs = early.softmax(dim=1)
                needs_final = probs.amax(dim=1) < model.threshold
                if needs_final.any():
                    second = model.block2(first[needs_final])
                    probs = probs.clone()
                    probs[needs_final] = model.final_head(second.mean(dim=(2, 3))).softmax(dim=1)
                h_cur = probs[0].detach().cpu().numpy().astype(np.float64)
            torch.cuda.synchronize()
            t_cnn1 = time.perf_counter()

            t_sl0 = t_cnn1
            if use_llm:
                hist_ctx = (history + [h_cur.tolist()])[-10:]
                psi, forecast, is_fb, tok_cnt = qwen_first_token_predict(
                    llm, n_vocab, class_ids, psi_suffix, classes, hist_ctx, vulnerabilities, h_cur
                )
                if is_fb and cyc >= warmup and len(invalid_samples) < 3:
                    invalid_samples.append("invalid_logit_distribution")
                torch.cuda.synchronize()
            else:
                psi = cached_psi
                forecast = cached_forecast
                is_fb = False
                tok_cnt = 0
            t_llm1 = time.perf_counter()

            z_cal = h_cur * (1.0 + 0.5 * (1.0 - aim_conf) * psi)
            z_cal /= max(1e-12, float(z_cal.sum()))
            p_fc = np.maximum(forecast, 1e-8)
            p_fc /= p_fc.sum()
            p_z = np.maximum(z_cal, 1e-8)
            p_z /= p_z.sum()
            delta_t_pred = -float(np.sum(p_fc * np.log(p_fc / p_z)))

            state = (int(np.argmax(h_cur)), r, min(9, int(aim_conf * 10)))
            action, weights = q_learner.choose(state)
            logical_t = float(cyc)
            vals = executor_values(
                h_cur,
                vulnerabilities,
                confidence_hist,
                reliability,
                logical_t - activated_at,
                active,
            )
            scores = vals @ weights
            prev = list(active)
            selected = sorted(range(10), key=lambda idx: (-scores[idx], idx))[:r]
            before = vals[prev].mean(axis=0) if prev else np.zeros(3, dtype=np.float64)
            after = vals[selected].mean(axis=0)
            reward = float(weights @ (after - before) + 0.1 * (1.0 - aim_conf) * delta_t_pred)
            q_learner.pending = (state, action, reward)
            confidence_hist = vals[:, 2].copy()
            for idx in set(selected) - set(prev):
                activated_at[idx] = logical_t
            active = selected
            history = (history + [h_cur.tolist()])[-10:]
            t_sched1 = time.perf_counter()

            cmd_line = json.dumps(
                {"cycle": cyc, "window": win["identity"], "activate": selected},
                separators=(",", ":"),
            ) + "\n"
            with cmd_path.open("a", encoding="utf-8") as fh:
                fh.write(cmd_line)
                fh.flush()
            t_cycle1 = time.perf_counter()

            if cyc >= warmup:
                c1 = (t_pre1 - t_aim0) * 1000.0
                c2 = (t_cnn1 - t_pre1) * 1000.0
                c3 = (t_cnn1 - t_aim0) * 1000.0
                c4 = (t_llm1 - t_sl0) * 1000.0
                c5 = (t_sched1 - t_llm1) * 1000.0
                c6 = (t_sched1 - t_sl0) * 1000.0
                c7 = (t_cycle1 - t_sched1) * 1000.0
                ct = (t_cycle1 - t_cycle0) * 1000.0

                all_samples["packet_preprocessing_representation"].append(c1)
                all_samples["daml_cnn_perception"].append(c2)
                all_samples["aim_module_total"].append(c3)
                all_samples["qwen3_semantic_prediction"].append(c4)
                all_samples["llm_guided_scheduling"].append(c5)
                all_samples["sl_module_total"].append(c6)
                all_samples["control_publication_overhead"].append(c7)
                all_samples["complete_amds_cycle"].append(ct)
                rep_cycle_totals.append(ct)

                total_measured += 1
                valid_pred_cnt += int(not is_fb)
                fallback_cnt += int(is_fb)
                prompt_tokens_total += tok_cnt

        run_means.append(statistics.mean(rep_cycle_totals))
        print(
            f"  [{dataset_name}][{'E2E' if use_llm else 'Fast'}] run {rep+1}/{repeats}: "
            f"mean={run_means[-1]:.3f}ms, valid_pred={valid_pred_cnt}/{total_measured}"
        )

    comp_summary = []
    for key in comp_keys:
        vals = all_samples[key]
        comp_summary.append(
            {
                "component": key,
                "mean_ms": statistics.mean(vals),
                "median_ms": statistics.median(vals),
                "p95_ms": percentile(vals, 0.95),
                "std_ms": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            }
        )

    return {
        "dataset": dataset_name,
        "mode": "AMDS (End-to-End)" if use_llm else "AMDS (Cached LLM Prior)",
        "run_means_ms": run_means,
        "cross_run_mean_ms": statistics.mean(run_means),
        "cross_run_std_ms": statistics.stdev(run_means) if len(run_means) > 1 else 0.0,
        "components": comp_summary,
        "valid_pred_count": valid_pred_cnt,
        "fallback_count": fallback_cnt,
        "total_measured_cycles": total_measured,
        "avg_prompt_tokens": prompt_tokens_total / max(1, total_measured),
        "invalid_samples": invalid_samples,
    }


def run_baselines_real(
    dataset_name: str,
    x_test: np.ndarray,
    n_threats: int,
    r: int = 5,
    repeats: int = 5,
    warmup: int = 50,
    iterations: int = 500,
    n_executors: int = 10,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Run all 8 baseline schedulers from runtime_comparison_experiment.py on real data."""
    algos = ["OADSF", "ERL", "MDSF", "HCVCS", "TTTA", "HHAC", "MDHR", "HTSN"]
    results = []
    n_samples = len(x_test)
    input_dim = x_test.shape[1]

    for algo in algos:
        run_means = []
        for rep in range(repeats):
            run_seed = stable_seed(seed, dataset_name, algo, r, rep)
            profiles = make_profiles(n_executors, n_threats, run_seed)
            scheduler = SCHEDULER_TYPES[algo](input_dim, profiles, run_seed + 1)
            order = np.random.default_rng(run_seed + 2).integers(0, n_samples, size=warmup + iterations)
            executor_sets: List[Tuple[int, ...]] = []
            similarity = 1.0 - pairwise_diversity(profiles.features)

            for idx in order[:warmup]:
                sel = scheduler.step(x_test[idx], r)
                executor_sets.append(tuple(int(v) for v in sel))
                evaluate_runtime_metrics(executor_sets, profiles.fault_rates, similarity)

            gc_was = gc.isenabled()
            gc.disable()
            t0 = time.perf_counter_ns()
            for idx in order[warmup:]:
                sel = scheduler.step(x_test[idx], r)
                executor_sets.append(tuple(int(v) for v in sel))
                evaluate_runtime_metrics(executor_sets, profiles.fault_rates, similarity)
            dt_ns = time.perf_counter_ns() - t0
            if gc_was:
                gc.enable()

            run_means.append(dt_ns / iterations / 1e6)

        results.append(
            {
                "dataset": dataset_name,
                "algorithm": algo,
                "R": r,
                "mean_ms": statistics.mean(run_means),
                "std_ms": statistics.stdev(run_means) if len(run_means) > 1 else 0.0,
                "run_means_ms": run_means,
            }
        )
    return results


def main():
    global CICIDS_DIR, UNSW_DIR, QWEN_GGUF
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--cicids-dir", type=str, default=None)
    parser.add_argument("--unsw-dir", type=str, default=None)
    parser.add_argument("--qwen-gguf", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--cycles-per-run", type=int, default=200)
    parser.add_argument("--r", type=int, default=5)
    args = parser.parse_args()

    if args.config:
        p = resolve_paths(load_config(args.config))
        CICIDS_DIR, UNSW_DIR, QWEN_GGUF = p["cicids_dir"], p["unsw_dir"], p["qwen_gguf"]
    if args.cicids_dir:
        CICIDS_DIR = Path(args.cicids_dir)
    if args.unsw_dir:
        UNSW_DIR = Path(args.unsw_dir)
    if args.qwen_gguf:
        QWEN_GGUF = Path(args.qwen_gguf)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "CUDA GPU required for this benchmark."

    print("1. Loading real CICIDS-2018 & UNSW-NB15 datasets...")
    c_xtr, c_ytr, c_xte, c_yte = load_real_cicids(max_per_file=1200, seed=42)
    u_xtr, u_ytr, u_xte, u_yte = load_real_unsw(max_train=5000, max_test=3000, seed=42)
    print(f"   CICIDS: train={c_xtr.shape}, test={c_xte.shape}")
    print(f"   UNSW  : train={u_xtr.shape}, test={u_xte.shape}")

    c_win_tr = features_to_windows(c_xtr, c_ytr, num_windows=320, seed=42, prefix="cicids_tr")
    c_win_val = features_to_windows(c_xte, c_yte, num_windows=400, seed=43, prefix="cicids_te")
    u_win_tr = features_to_windows(u_xtr, u_ytr, num_windows=320, seed=44, prefix="unsw_tr")
    u_win_val = features_to_windows(u_xte, u_yte, num_windows=400, seed=45, prefix="unsw_te")

    print("2. Offline training PacketAIM + DAML on GPU (outside timed inference loop)...")
    c_model, c_vloss, c_daml_stats = train_aim_daml(
        c_win_tr, c_win_val[:80], len(CICIDS_CLASSES), device, out_dir / "aim_cicids.pt", seed=42
    )
    u_model, u_vloss, u_daml_stats = train_aim_daml(
        u_win_tr, u_win_val[:80], len(UNSW_CLASSES), device, out_dir / "aim_unsw.pt", seed=43
    )
    print(f"   CICIDS val_loss={c_vloss:.4f}, periodic OnlineDAML={c_daml_stats['mean_ms']:.2f}ms")
    print(f"   UNSW   val_loss={u_vloss:.4f}, periodic OnlineDAML={u_daml_stats['mean_ms']:.2f}ms")

    print("3. Loading Qwen3-8B-Q4_K_M on GPU (n_gpu_layers=-1)...")
    t_load0 = time.perf_counter()
    llm = Llama(
        model_path=str(QWEN_GGUF),
        n_ctx=2048,
        n_batch=512,
        n_gpu_layers=-1,
        flash_attn=True,
        logits_all=False,
        use_mmap=True,
        verbose=False,
    )
    llm_load_s = time.perf_counter() - t_load0
    print(f"   Qwen3-8B loaded on GPU in {llm_load_s:.2f}s")

    print("4. Running Table V + Table IV AMDS End-to-End GPU benchmark (First-Token Logit)...")
    e2e_cicids = run_amds_benchmark(
        "CICIDS-2018", CICIDS_CLASSES, c_model, c_vloss, c_win_val,
        llm, device, args.r, args.repeats, args.warmup, args.cycles_per_run, out_dir, seed=42, use_llm=True
    )
    e2e_unsw = run_amds_benchmark(
        "UNSW-NB15", UNSW_CLASSES, u_model, u_vloss, u_win_val,
        llm, device, args.r, args.repeats, args.warmup, args.cycles_per_run, out_dir, seed=42, use_llm=True
    )

    print("5. Running AMDS Fast-Path (cached LLM prior) reference benchmark...")
    fast_cicids = run_amds_benchmark(
        "CICIDS-2018", CICIDS_CLASSES, c_model, c_vloss, c_win_val,
        llm, device, args.r, args.repeats, 20, 200, out_dir, seed=42, use_llm=False
    )
    fast_unsw = run_amds_benchmark(
        "UNSW-NB15", UNSW_CLASSES, u_model, u_vloss, u_win_val,
        llm, device, args.r, args.repeats, 20, 200, out_dir, seed=42, use_llm=False
    )

    print("6. Running 8 Baseline Schedulers on real CICIDS-2018 & UNSW-NB15 features (R=5)...")
    base_cicids = run_baselines_real("CICIDS-2018", c_xte, len(CICIDS_CLASSES), r=args.r, repeats=args.repeats)
    base_unsw = run_baselines_real("UNSW-NB15", u_xte, len(UNSW_CLASSES), r=args.r, repeats=args.repeats)

    for fname, res in [
        ("table5_component_latency_cicids.csv", e2e_cicids),
        ("table5_component_latency_unsw.csv", e2e_unsw),
    ]:
        with (out_dir / fname).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["component", "mean_ms", "median_ms", "p95_ms", "std_ms"])
            w.writeheader()
            w.writerows(res["components"])

    table4_rows = [
        {
            "method": "AMDS (End-to-End)",
            "cicids_mean_ms": e2e_cicids["cross_run_mean_ms"],
            "cicids_std_ms": e2e_cicids["cross_run_std_ms"],
            "unsw_mean_ms": e2e_unsw["cross_run_mean_ms"],
            "unsw_std_ms": e2e_unsw["cross_run_std_ms"],
        },
        {
            "method": "AMDS (Cached LLM Prior)",
            "cicids_mean_ms": fast_cicids["cross_run_mean_ms"],
            "cicids_std_ms": fast_cicids["cross_run_std_ms"],
            "unsw_mean_ms": fast_unsw["cross_run_mean_ms"],
            "unsw_std_ms": fast_unsw["cross_run_std_ms"],
        },
    ]
    for bc, bu in zip(base_cicids, base_unsw):
        table4_rows.append(
            {
                "method": bc["algorithm"],
                "cicids_mean_ms": bc["mean_ms"],
                "cicids_std_ms": bc["std_ms"],
                "unsw_mean_ms": bu["mean_ms"],
                "unsw_std_ms": bu["std_ms"],
            }
        )
    with (out_dir / "table4_runtime_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "cicids_mean_ms", "cicids_std_ms", "unsw_mean_ms", "unsw_std_ms"])
        w.writeheader()
        w.writerows(table4_rows)

    audit = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "qwen_gguf": str(QWEN_GGUF),
            "qwen_load_s": llm_load_s,
        },
        "protocol": {
            "R": args.r,
            "repeats": args.repeats,
            "warmup_e2e": args.warmup,
            "cycles_per_run_e2e": args.cycles_per_run,
            "total_measured_cycles_e2e": args.repeats * args.cycles_per_run,
            "llm_inference_mode": "single_step_first_token_logit_with_kv_reuse",
            "daml_policy": "Offline trained + DAML meta-updated checkpoint; deployed inference measured per cycle; periodic drift-triggered OnlineDAML measured separately.",
        },
        "periodic_online_daml": {
            "CICIDS-2018": c_daml_stats,
            "UNSW-NB15": u_daml_stats,
        },
        "e2e_cicids": e2e_cicids,
        "e2e_unsw": e2e_unsw,
        "fast_cicids": fast_cicids,
        "fast_unsw": fast_unsw,
        "baselines_cicids": base_cicids,
        "baselines_unsw": base_unsw,
    }
    (out_dir / "runtime_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("DONE! Results saved to:", out_dir)


if __name__ == "__main__":
    main()
