"""Complete, fair end-to-end GPU benchmark for all 8 baselines (R = 5, 5 x 200 cycles).

Matches the exact AMDS measurement boundary:
  raw packet window -> packet_tensor -> StandardCNN GPU inference ->
  full method-specific scheduling / PyTorch RL update -> JSONL control flush.
Merges with verified AMDS results in results_first_token/runtime_audit.json.
"""

import argparse
from collections import deque
import csv
import itertools
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import experiments.run_first_token_eval as _ft_mod  # noqa: E402
from amds.config import load_config, resolve_paths  # noqa: E402
from amds.packet_aim_runtime import packet_tensor  # noqa: E402
from experiments.run_first_token_eval import (  # noqa: E402
    CICIDS_CLASSES,
    UNSW_CLASSES,
    features_to_windows,
    load_real_cicids,
    load_real_unsw,
)
from amds.baseline_schedulers import (  # noqa: E402
    make_profiles,
    pairwise_diversity,
    stable_seed,
    top_r,
)

_CFG = load_config()
_PATHS = resolve_paths(_CFG)
DEFAULT_RESULTS_DIR = _PATHS["output_dir"] / "runtime_first_token"


class StandardCNN(nn.Module):
    """Standard 2D-CNN baseline perception (no DCA, no PE, no DAML, no early-exit)."""

    def __init__(self, classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(32, 64, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
        )
        self.head = nn.Linear(64, classes)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        feat = self.net(tensor).mean(dim=(2, 3))
        return self.head(feat).softmax(dim=1)


def train_standard_cnn(
    windows_train: List[Dict[str, object]],
    num_classes: int,
    device: str,
    seed: int = 42,
) -> StandardCNN:
    torch.manual_seed(seed)
    model = StandardCNN(num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    tensors = torch.cat([packet_tensor(w, device) for w in windows_train], dim=0)
    labels = torch.tensor([w["label"] for w in windows_train], dtype=torch.long, device=device)

    model.train()
    bs = 32
    for _ in range(4):
        perm = torch.randperm(len(tensors), device=device)
        for i in range(0, len(tensors), bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            feats = model.net(tensors[idx]).mean(dim=(2, 3))
            loss = F.cross_entropy(model.head(feats), labels[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model


class DuelingDQN(nn.Module):
    def __init__(self, state_dim: int, n_actions: int):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.value = nn.Linear(64, 1)
        self.advantage = nn.Linear(64, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        v = self.value(h)
        a = self.advantage(h)
        return v + a - a.mean(dim=-1, keepdim=True)


class PPOActorCritic(nn.Module):
    def __init__(self, state_dim: int, act_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.actor(x), self.critic(x).squeeze(-1)


class FullBaselineController:
    def __init__(self, algo: str, profiles, c_num: int, device: str, seed: int):
        self.algo = algo
        self.p = profiles
        self.n = len(profiles.confidence)
        self.c_num = c_num
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.prev = np.arange(5, dtype=np.int64)
        self.step_id = 0
        self.diversity = pairwise_diversity(self.p.features)

        if algo == "OADSF":
            torch.manual_seed(seed)
            s_dim = c_num + self.n
            self.dqn = DuelingDQN(s_dim, self.n).to(device)
            self.target_dqn = DuelingDQN(s_dim, self.n).to(device)
            self.target_dqn.load_state_dict(self.dqn.state_dict())
            self.dqn_opt = torch.optim.Adam(self.dqn.parameters(), lr=1e-3)
            self.replay: deque = deque(maxlen=512)
            self.prev_state = None
            self.prev_action = 0
        elif algo == "ERL":
            torch.manual_seed(seed)
            s_dim = c_num + self.n * 2
            self.ppo = PPOActorCritic(s_dim, self.n + 4).to(device)
            self.ppo_opt = torch.optim.Adam(self.ppo.parameters(), lr=3e-4)
            self.rollout: List[Tuple[np.ndarray, int, float, float, float]] = []
        elif algo == "MDSF":
            schemes = np.asarray(list(itertools.combinations(range(self.n), 5)), dtype=np.int64)
            membership = np.zeros((len(schemes), self.n), dtype=np.int8)
            membership[np.arange(len(schemes))[:, None], schemes] = 1
            order = [0]
            remaining = set(range(1, len(schemes)))
            while remaining:
                cur = membership[order[-1]]
                nxt = min(remaining, key=lambda idx: (int(np.sum(cur & membership[idx])), idx))
                order.append(nxt)
                remaining.remove(nxt)
            self.mtg_seq = schemes[order]
            self.mtg_pos = 0
            self.current_scheme = self.mtg_seq[0].copy()
            self.exec_proj = self.rng.normal(0.0, 0.3, size=(c_num, self.n))
        elif algo == "HCVCS":
            schemes = np.asarray(list(itertools.combinations(range(self.n), 5)), dtype=np.int64)
            self.schemes = schemes
            self.scheme_div = self.diversity[schemes[:, :, None], schemes[:, None, :]]
            # Precompute 3-tuple symbiotic higher-order heterogeneity factor per scheme
            triples = np.asarray(list(itertools.combinations(range(5), 3)), dtype=np.int64)
            self.triples = triples
        elif algo == "TTTA":
            self.last_switch = 0
            self.task_counter = 0
            self.load_proj = self.rng.normal(0.0, 0.4, size=(c_num, self.n))
        elif algo == "HHAC":
            self.status = np.ones(self.n, dtype=np.int8)
            self.obs_proj = self.rng.normal(0.0, 0.4, size=(c_num, self.n))
        elif algo == "MDHR":
            self.exec_heads = self.rng.normal(0.0, 0.4, size=(self.n, c_num, 3))
        elif algo == "HTSN":
            self.flow_proj = self.rng.normal(0.0, 0.4, size=(c_num, self.n))

    def update_state(self, selected: np.ndarray, success: np.ndarray) -> None:
        self.p.confidence *= 0.998
        self.p.confidence[selected] = 0.80 * self.p.confidence[selected] + 0.20 * success[selected]
        self.prev = selected
        self.step_id += 1

    def schedule(self, threat: np.ndarray, r: int) -> np.ndarray:
        if self.algo == "OADSF":
            direct_risk = self.p.vulnerabilities @ threat
            propagated = direct_risk.copy()
            frontier = direct_risk.copy()
            for depth in range(3):
                frontier = self.p.attack_graph.T @ frontier / (self.n + depth)
                propagated += (0.55 ** (depth + 1)) * frontier
            state_np = np.concatenate([threat, propagated]).astype(np.float32)
            state_t = torch.from_numpy(state_np).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_vals = self.dqn(state_t)[0].detach().cpu().numpy()
            scores = q_vals - propagated - 0.10 * self.p.service_cost
            selected = top_r(scores, r)
            success = np.clip(1.0 - direct_risk, 0.0, 1.0)
            reward = float(np.mean(success[selected]) - 0.05 * np.mean(self.p.service_cost[selected]))
            if self.prev_state is not None:
                self.replay.append((self.prev_state, self.prev_action, reward, state_np))
            self.prev_state = state_np
            self.prev_action = int(selected[0])
            if len(self.replay) >= 32:
                b_idx = self.rng.integers(0, len(self.replay), size=32)
                batch = [self.replay[i] for i in b_idx]
                s_b = torch.as_tensor(np.stack([x[0] for x in batch]), device=self.device)
                a_b = torch.as_tensor([x[1] for x in batch], dtype=torch.long, device=self.device)
                r_b = torch.as_tensor([x[2] for x in batch], dtype=torch.float32, device=self.device)
                ns_b = torch.as_tensor(np.stack([x[3] for x in batch]), device=self.device)
                q_pred = self.dqn(s_b).gather(1, a_b[:, None]).squeeze(1)
                with torch.no_grad():
                    q_next = self.target_dqn(ns_b).max(dim=1).values
                    target = r_b + 0.95 * q_next
                loss = F.smooth_l1_loss(q_pred, target)
                self.dqn_opt.zero_grad(set_to_none=True)
                loss.backward()
                self.dqn_opt.step()
                with torch.no_grad():
                    for tp, p in zip(self.target_dqn.parameters(), self.dqn.parameters()):
                        tp.data.mul_(0.95).add_(p.data, alpha=0.05)
            self.update_state(selected, success)
            return selected

        if self.algo == "ERL":
            risk = self.p.vulnerabilities @ threat
            state_np = np.concatenate([threat, risk, self.p.confidence]).astype(np.float32)
            state_t = torch.from_numpy(state_np).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits, val_t = self.ppo(state_t)
                probs = F.softmax(logits[0], dim=-1)
                policy_np = probs.cpu().numpy()
                val_f = float(val_t[0].item())
            exec_p = policy_np[: self.n]
            enc_p = policy_np[self.n :]
            attack_cost = risk * (1.0 + np.dot(enc_p, np.arange(1, 5)))
            scores = exec_p + 0.08 * self.p.confidence - 0.12 * attack_cost + 0.002 * val_f
            selected = top_r(scores, r)
            act = int(selected[0])
            logp = float(math.log(max(1e-8, float(policy_np[act]))))
            success = np.clip(1.0 - risk, 0.0, 1.0)
            reward = float(np.mean(success[selected]) - 0.05 * np.mean(attack_cost[selected]))
            self.rollout.append((state_np, act, logp, reward, val_f))
            if len(self.rollout) >= 16:
                s_b = torch.as_tensor(np.stack([x[0] for x in self.rollout]), device=self.device)
                a_b = torch.as_tensor([x[1] for x in self.rollout], dtype=torch.long, device=self.device)
                old_lp = torch.as_tensor([x[2] for x in self.rollout], dtype=torch.float32, device=self.device)
                rew = np.asarray([x[3] for x in self.rollout], dtype=np.float32)
                vals = np.asarray([x[4] for x in self.rollout], dtype=np.float32)
                rets = torch.as_tensor(rew + 0.9 * vals, dtype=torch.float32, device=self.device)
                adv = rets - torch.as_tensor(vals, dtype=torch.float32, device=self.device)
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                for _ in range(3):
                    logits_b, v_b = self.ppo(s_b)
                    log_probs = F.log_softmax(logits_b, dim=-1).gather(1, a_b[:, None]).squeeze(1)
                    ratio = torch.exp(log_probs - old_lp)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
                    loss = -torch.min(surr1, surr2).mean() + 0.5 * F.mse_loss(v_b, rets)
                    self.ppo_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    self.ppo_opt.step()
                self.rollout.clear()
            self.update_state(selected, success)
            return selected

        if self.algo == "MDSF":
            exec_out = np.tanh(threat @ self.exec_proj)
            active = self.current_scheme
            inconsistent = float(np.std(exec_out[active])) > 0.22
            if inconsistent:
                self.current_scheme = self.mtg_seq[self.mtg_pos].copy()
                self.mtg_pos = (self.mtg_pos + 1) % len(self.mtg_seq)
            result = self.current_scheme.copy()
            success = np.clip(1.0 - np.abs(exec_out), 0.0, 1.0)
            self.update_state(result, success)
            return result

        if self.algo == "HCVCS":
            evidence = threat / (threat.sum() + 1e-12)
            vuln = self.p.vulnerabilities @ evidence
            branch_risk = np.sort(self.p.vulnerabilities * evidence, axis=1)[:, -3:].sum(axis=1)
            pair_h = self.scheme_div.sum(axis=(1, 2)) / max(1, r * (r - 1))
            # Higher-order 3-tuple symbiotic diversity
            d3 = self.scheme_div[:, self.triples[:, :, None], self.triples[:, None, :]]
            tri_h = d3.mean(axis=(1, 2, 3))
            scheme_h = 0.65 * pair_h + 0.35 * tri_h
            scheme_c = self.p.confidence[self.schemes].mean(axis=1)
            scheme_risk = (vuln + branch_risk)[self.schemes].mean(axis=1)
            dec = np.column_stack([scheme_h, scheme_c, scheme_risk])
            normed = dec / (np.linalg.norm(dec, axis=0) + 1e-12)
            w = normed * np.array([0.55, 0.30, 0.15])
            pos = np.array([w[:, 0].max(), w[:, 1].max(), w[:, 2].min()])
            neg = np.array([w[:, 0].min(), w[:, 1].min(), w[:, 2].max()])
            dp = np.linalg.norm(w - pos, axis=1)
            dn = np.linalg.norm(w - neg, axis=1)
            selected = self.schemes[int(np.argmax(dn / (dp + dn + 1e-12)))]
            success = np.clip(1.0 - vuln, 0.0, 1.0)
            self.update_state(selected, success)
            return selected

        if self.algo == "TTTA":
            task_load = np.abs(np.tanh(threat @ self.load_proj))
            self.task_counter += 1
            time_trig = (self.step_id - self.last_switch) >= 7
            task_trig = self.task_counter >= 11 or float(np.max(task_load)) > self.rng.uniform(0.58, 0.82)
            if time_trig or task_trig or len(self.prev) != r:
                score = self.p.confidence - 0.35 * task_load - 0.08 * self.p.service_cost + self.rng.uniform(-0.03, 0.03, self.n)
                selected = top_r(score, r)
                self.last_switch = self.step_id
                self.task_counter = 0
            else:
                selected = self.prev.copy()
            success = np.clip(1.0 - task_load, 0.0, 1.0)
            self.update_state(selected, success)
            return selected

        if self.algo == "HHAC":
            obs_loss = np.abs(np.tanh(threat @ self.obs_proj))
            health = 0.58 * self.p.confidence + 0.42 * (1.0 - obs_loss)
            self.status[health < 0.44] = 0
            self.status[health > 0.61] = 1
            div_vec = self.diversity[:, self.prev].mean(axis=1)
            score = health + 0.15 * div_vec + 0.08 * self.status - 0.04 * self.p.service_cost
            selected = top_r(score, r)
            self.status[selected] = 1
            success = np.clip(1.0 - obs_loss, 0.0, 1.0)
            self.update_state(selected, success)
            return selected

        if self.algo == "MDHR":
            outputs = np.einsum("c,nck->nk", threat, self.exec_heads)
            votes = np.argmax(outputs, axis=1)
            majority = int(np.argmax(np.bincount(votes, minlength=3)))
            consistency = (votes == majority).astype(np.float64)
            margin = np.partition(outputs, -2, axis=1)[:, -1] - np.partition(outputs, -2, axis=1)[:, -2]
            arbitration = 0.70 * consistency + 0.30 * np.tanh(np.abs(margin))
            chosen = [int(np.argmax(arbitration))]
            while len(chosen) < r:
                div = self.diversity[:, chosen].mean(axis=1)
                sc = 0.45 * div + 0.35 * arbitration + 0.20 * self.p.confidence
                sc[chosen] = -np.inf
                chosen.append(int(np.argmax(sc)))
            selected = np.asarray(chosen, dtype=np.int64)
            success = np.clip(arbitration, 0.0, 1.0)
            self.update_state(selected, success)
            return selected

        if self.algo == "HTSN":
            flow_time = np.abs(np.tanh(threat @ self.flow_proj))
            durations = self.p.service_cost * (1.0 + flow_time)
            priority = self.p.confidence + 0.25 * self.p.deadlines - 0.20 * durations
            order = np.argsort(priority)[::-1]
            start = np.zeros(self.n, dtype=np.float64)
            finish = np.zeros(self.n, dtype=np.float64)
            cursor = 0.0
            for ex in order:
                start[ex] = cursor
                finish[ex] = cursor + durations[ex]
                cursor = finish[ex]
            for ex in order[::-1]:
                slack = max(0.0, self.p.deadlines[ex] - durations[ex])
                shift = min(start[ex], 0.5 * slack)
                start[ex] -= shift
                finish[ex] -= shift
            score = priority - 0.15 * finish
            selected = top_r(score, r)
            success = np.clip(1.0 - flow_time, 0.0, 1.0)
            self.update_state(selected, success)
            return selected

        raise ValueError(f"Unknown algorithm: {self.algo}")


def benchmark_baseline_e2e(
    dataset_name: str,
    algo: str,
    cnn: StandardCNN,
    windows: List[Dict[str, object]],
    c_num: int,
    device: str,
    out_dir: Path,
    r: int = 5,
    repeats: int = 5,
    warmup: int = 20,
    cycles_per_run: int = 200,
    seed: int = 42,
) -> Dict[str, object]:
    cnn.eval()
    run_means_ms: List[float] = []
    run_totals_s: List[float] = []
    all_cycles_ms: List[float] = []

    for rep in range(repeats):
        run_seed = stable_seed(seed, dataset_name, algo, r, rep)
        profiles = make_profiles(10, c_num, run_seed)
        ctrl = FullBaselineController(algo, profiles, c_num, device, run_seed + 1)
        cmd_path = out_dir / f"commands_{dataset_name}_{algo}_r{rep}.jsonl"
        if cmd_path.exists():
            cmd_path.unlink()

        total_iters = warmup + cycles_per_run
        rep_ms: List[float] = []
        for cyc in range(total_iters):
            win = windows[(rep * total_iters + cyc) % len(windows)]
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.inference_mode():
                x = packet_tensor(win, device)
                threat = cnn(x)[0].detach().cpu().numpy().astype(np.float64)

            selected = ctrl.schedule(threat, r)
            cmd_line = json.dumps(
                {"cycle": cyc, "window": win["identity"], "activate": [int(v) for v in selected]},
                separators=(",", ":"),
            ) + "\n"
            with cmd_path.open("a", encoding="utf-8") as fh:
                fh.write(cmd_line)
                fh.flush()

            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if cyc >= warmup:
                rep_ms.append(dt_ms)
                all_cycles_ms.append(dt_ms)

        run_means_ms.append(statistics.mean(rep_ms))
        run_totals_s.append(sum(rep_ms) / 1000.0)

    mean_ms = statistics.mean(run_means_ms)
    std_ms = statistics.stdev(run_means_ms) if len(run_means_ms) > 1 else 0.0
    return {
        "dataset": dataset_name,
        "algorithm": algo,
        "R": r,
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "total_1000_s": sum(run_totals_s),
        "scaled_1000_std_s": std_ms,  # 1000 cycles * ms / 1000 == ms in seconds
        "run_means_ms": run_means_ms,
        "run_200_totals_s": run_totals_s,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--cicids-dir", type=str, default=None)
    parser.add_argument("--unsw-dir", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--cycles-per-run", type=int, default=200)
    parser.add_argument("--r", type=int, default=5)
    args = parser.parse_args()

    if args.config:
        p = resolve_paths(load_config(args.config))
        _ft_mod.CICIDS_DIR = p["cicids_dir"]
        _ft_mod.UNSW_DIR = p["unsw_dir"]
    if args.cicids_dir:
        _ft_mod.CICIDS_DIR = Path(args.cicids_dir)
    if args.unsw_dir:
        _ft_mod.UNSW_DIR = Path(args.unsw_dir)

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "CUDA GPU required."

    print("1. Loading real CICIDS-2018 & UNSW-NB15 datasets & windows...")
    c_xtr, c_ytr, c_xte, c_yte = load_real_cicids(max_per_file=1200, seed=42)
    u_xtr, u_ytr, u_xte, u_yte = load_real_unsw(max_train=5000, max_test=3000, seed=42)
    c_win_tr = features_to_windows(c_xtr, c_ytr, num_windows=320, seed=42, prefix="cicids_tr")
    c_win_val = features_to_windows(c_xte, c_yte, num_windows=400, seed=43, prefix="cicids_te")
    u_win_tr = features_to_windows(u_xtr, u_ytr, num_windows=320, seed=44, prefix="unsw_tr")
    u_win_val = features_to_windows(u_xte, u_yte, num_windows=400, seed=45, prefix="unsw_te")

    print("2. Offline training StandardCNN perception backbone on GPU...")
    c_cnn = train_standard_cnn(c_win_tr, len(CICIDS_CLASSES), device, seed=42)
    u_cnn = train_standard_cnn(u_win_tr, len(UNSW_CLASSES), device, seed=43)

    algos = ["OADSF", "ERL", "MDSF", "HCVCS", "TTTA", "HHAC", "MDHR", "HTSN"]
    c_results = []
    u_results = []
    print("3. Benchmarking full end-to-end baselines on CICIDS-2018 & UNSW-NB15 (5 x 200 = 1000 cycles)...")
    for algo in algos:
        rc = benchmark_baseline_e2e(
            "CICIDS-2018", algo, c_cnn, c_win_val, len(CICIDS_CLASSES), device, out_dir,
            r=args.r, repeats=args.repeats, warmup=args.warmup, cycles_per_run=args.cycles_per_run, seed=42,
        )
        ru = benchmark_baseline_e2e(
            "UNSW-NB15", algo, u_cnn, u_win_val, len(UNSW_CLASSES), device, out_dir,
            r=args.r, repeats=args.repeats, warmup=args.warmup, cycles_per_run=args.cycles_per_run, seed=42,
        )
        c_results.append(rc)
        u_results.append(ru)
        print(
            f"  {algo:5s}: CICIDS={rc['mean_ms']:.3f}+-{rc['std_ms']:.3f}ms (1000-tot={rc['total_1000_s']:.3f}s) | "
            f"UNSW={ru['mean_ms']:.3f}+-{ru['std_ms']:.3f}ms (1000-tot={ru['total_1000_s']:.3f}s)"
        )

    audit = json.loads((out_dir / "runtime_audit.json").read_text(encoding="utf-8"))
    e2e_c = audit["e2e_cicids"]
    e2e_u = audit["e2e_unsw"]
    fast_c = audit["fast_cicids"]
    fast_u = audit["fast_unsw"]

    merged_rows = [
        {
            "method": "AMDS (End-to-End, w/ Qwen3-8B)",
            "cicids_mean_ms": e2e_c["cross_run_mean_ms"],
            "cicids_std_ms": e2e_c["cross_run_std_ms"],
            "cicids_1000_s": e2e_c["cross_run_mean_ms"],
            "cicids_1000_std_s": e2e_c["cross_run_std_ms"],
            "unsw_mean_ms": e2e_u["cross_run_mean_ms"],
            "unsw_std_ms": e2e_u["cross_run_std_ms"],
            "unsw_1000_s": e2e_u["cross_run_mean_ms"],
            "unsw_1000_std_s": e2e_u["cross_run_std_ms"],
        },
        {
            "method": "AMDS (Fast-Path, Cached LLM Prior)",
            "cicids_mean_ms": fast_c["cross_run_mean_ms"],
            "cicids_std_ms": fast_c["cross_run_std_ms"],
            "cicids_1000_s": fast_c["cross_run_mean_ms"],
            "cicids_1000_std_s": fast_c["cross_run_std_ms"],
            "unsw_mean_ms": fast_u["cross_run_mean_ms"],
            "unsw_std_ms": fast_u["cross_run_std_ms"],
            "unsw_1000_s": fast_u["cross_run_mean_ms"],
            "unsw_1000_std_s": fast_u["cross_run_std_ms"],
        },
    ]
    for rc, ru in zip(c_results, u_results):
        merged_rows.append(
            {
                "method": rc["algorithm"],
                "cicids_mean_ms": rc["mean_ms"],
                "cicids_std_ms": rc["std_ms"],
                "cicids_1000_s": rc["total_1000_s"],
                "cicids_1000_std_s": rc["scaled_1000_std_s"],
                "unsw_mean_ms": ru["mean_ms"],
                "unsw_std_ms": ru["std_ms"],
                "unsw_1000_s": ru["total_1000_s"],
                "unsw_1000_std_s": ru["scaled_1000_std_s"],
            }
        )

    csv_path = out_dir / "table4_full_e2e_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(merged_rows[0].keys()))
        w.writeheader()
        w.writerows(merged_rows)

    (out_dir / "baselines_full_e2e_audit.json").write_text(
        json.dumps({"cicids": c_results, "unsw": u_results, "table4_merged": merged_rows}, indent=2),
        encoding="utf-8",
    )
    print("DONE! Saved merged Table IV to:", csv_path)


if __name__ == "__main__":
    main()
