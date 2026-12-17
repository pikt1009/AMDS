#!/usr/bin/env python3
"""Runtime comparison for AMDS and the eight baselines in the paper.

AMDS is a paper-aligned refactor of the user's DCPS.ipynb scheduling loop. It
fixes dimensionality, score-direction, per-executor heterogeneity, and R>3
fixed-plan issues that otherwise prevent the notebook from matching Eqs. (8)-
(11). The
other baseline implementations are mechanism-aligned reference schedulers
constructed from the descriptions in the paper; they are not the original
authors' released implementations. The benchmark compares complete executable
scheduling paths under one controlled setup.

Outputs:
  runtime_results/runtime_summary.csv
  runtime_results/runtime_raw.csv
  runtime_results/CICIDS_runtime.{png,pdf}
  runtime_results/UNSW_runtime.{png,pdf}

Example:
  python runtime_comparison_experiment.py \
      --cicids "D:/data/CICIDS2018.npy" \
      --unsw "D:/data/UNSW_NB15.npz" \
      --cicids-model "D:/models/cicids_model_MSTP.h5" \
      --unsw-model "D:/models/unsw_model_MSTP.h5" \
      --iterations 1000 --repeats 5

When a dataset path is omitted, a deterministic dataset-shaped proxy is used
and the output is explicitly marked as synthetic_proxy. Publication results
should be generated with the real preprocessed datasets and reported hardware.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


ALGORITHMS = (
    "AMDS",
    "OADSF",
    "ERL",
    "MDSF",
    "HCVCS",
    "TTTA",
    "HHAC",
    "MDHR",
    "HTSN",
)
REDUNDANCY_LEVELS = (2, 3, 4, 5)


@dataclass
class DatasetBundle:
    name: str
    x: np.ndarray
    source: str


@dataclass
class ExecutorProfiles:
    vulnerabilities: np.ndarray
    features: np.ndarray
    confidence: np.ndarray
    fault_rates: np.ndarray
    attack_graph: np.ndarray
    transform_graph: np.ndarray
    service_cost: np.ndarray
    deadlines: np.ndarray


class KerasThreatPredictor:
    """Lazy TensorFlow adapter for the MSTP/AIM model used by DCPS.ipynb."""

    def __init__(self, model_path: Path, threshold: float = 0.5):
        try:
            from tensorflow.keras.models import load_model
        except ImportError as exc:
            raise RuntimeError(
                "TensorFlow is required when --amds-model is supplied"
            ) from exc
        self.model_path = str(model_path.resolve())
        self.model = load_model(self.model_path, compile=False)
        raw_shape = self.model.input_shape
        if isinstance(raw_shape, list):
            raw_shape = raw_shape[0]
        if any(dim is None for dim in raw_shape[1:]):
            raise ValueError(f"AMDS model needs a fixed input shape, got {raw_shape}")
        self.input_shape = tuple(int(dim) for dim in raw_shape[1:])
        raw_output = self.model.output_shape
        if isinstance(raw_output, list):
            raw_output = raw_output[0]
        self.known_classes = int(raw_output[-1])
        self.threshold = threshold

    @property
    def threat_classes(self) -> int:
        return self.known_classes + 1

    def predict(self, sample: np.ndarray) -> np.ndarray:
        expected = int(np.prod(self.input_shape))
        if sample.size != expected:
            raise ValueError(
                f"AMDS model expects {expected} values with shape {self.input_shape}, "
                f"but the dataset row has {sample.size}. Supply the same preprocessed "
                "packet tensor used by DCPS.ipynb."
            )
        batch = np.asarray(sample, dtype=np.float32).reshape((1,) + self.input_shape)
        prediction = self.model(batch, training=False)
        if hasattr(prediction, "numpy"):
            prediction = prediction.numpy()
        known = np.asarray(prediction, dtype=np.float64).reshape(-1)
        if np.any(known < 0.0) or not np.isclose(known.sum(), 1.0, atol=1e-3):
            known = softmax(known)
        unknown = float(np.max(known) < self.threshold)
        return np.concatenate([known, np.array([unknown])])


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / (np.sum(e) + 1e-12)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def top_r(scores: np.ndarray, r: int) -> np.ndarray:
    candidates = np.argpartition(scores, -r)[-r:]
    return candidates[np.argsort(scores[candidates])[::-1]]


def pairwise_diversity(features: np.ndarray) -> np.ndarray:
    f = normalize_rows(features)
    similarity = np.clip(f @ f.T, -1.0, 1.0)
    return 1.0 - similarity


def stable_seed(base_seed: int, *parts: object) -> int:
    value = int(base_seed) & 0xFFFFFFFF
    for part in parts:
        for byte in str(part).encode("utf-8"):
            value = ((value * 16777619) ^ byte) & 0xFFFFFFFF
    return value


def _csv_files(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*.csv") if p.is_file())


def _load_numpy_array(path: Path, max_samples: int) -> np.ndarray:
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        preferred = ("x", "X", "features", "data", "inputs")
        key = next((item for item in preferred if item in loaded.files), None)
        if key is None:
            candidates = [item for item in loaded.files if loaded[item].ndim >= 2]
            if not candidates:
                raise ValueError(f"No feature array found in {path}; keys={loaded.files}")
            key = candidates[0]
        array = loaded[key]
    else:
        array = loaded
    array = np.asarray(array[:max_samples])
    if array.ndim < 2:
        raise ValueError(f"Expected samples with at least one feature dimension: {path}")
    return array.reshape(len(array), -1)


def load_real_dataset(
    path: Path, name: str, max_samples: int, preserve_input_scale: bool
) -> DatasetBundle:
    if path.is_file() and path.suffix.lower() in {".npy", ".npz"}:
        x = _load_numpy_array(path, max_samples).astype(np.float32, copy=False)
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=8.0, neginf=-8.0)
        if not preserve_input_scale:
            mean = x.mean(axis=0)
            std = x.std(axis=0)
            std[std < 1e-9] = 1.0
            x = np.clip((x - mean) / std, -8.0, 8.0).astype(np.float32)
        return DatasetBundle(name=name, x=x, source=str(path.resolve()))

    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required for loading CSV datasets") from exc

    files = _csv_files(path)
    if not files:
        raise FileNotFoundError(f"No CSV files found under: {path}")

    frames = []
    remaining = max_samples
    for csv_path in files:
        if remaining <= 0:
            break
        frame = pd.read_csv(csv_path, nrows=remaining, low_memory=False)
        frames.append(frame)
        remaining -= len(frame)
    frame = pd.concat(frames, ignore_index=True)

    label_names = {
        "label", "labels", "class", "attack_cat", "attack", "target",
        "binary_label", "multiclass_label",
    }
    numeric = frame.select_dtypes(include=[np.number]).copy()
    drop_cols = [c for c in numeric.columns if str(c).strip().lower() in label_names]
    numeric.drop(columns=drop_cols, inplace=True, errors="ignore")
    if numeric.shape[1] == 0:
        raise ValueError(f"No numeric feature columns found in {path}")

    numeric.replace([np.inf, -np.inf], np.nan, inplace=True)
    numeric = numeric.fillna(numeric.median(numeric_only=True)).fillna(0.0)
    x = numeric.to_numpy(dtype=np.float64, copy=True)
    if len(x) < 2:
        raise ValueError(f"Dataset must contain at least two rows: {path}")
    if preserve_input_scale:
        x = x.astype(np.float32)
    else:
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std < 1e-9] = 1.0
        x = np.clip((x - mean) / std, -8.0, 8.0).astype(np.float32)
    return DatasetBundle(name=name, x=x, source=str(path.resolve()))


def make_proxy_dataset(name: str, max_samples: int, seed: int) -> DatasetBundle:
    """Create a deterministic proxy with dataset-specific feature geometry."""
    rng = np.random.default_rng(stable_seed(seed, name, "proxy"))
    if name == "CICIDS":
        n_features, n_clusters, attack_share = 78, 8, 0.3458
    else:
        n_features, n_clusters, attack_share = 49, 9, 0.3646
    n_samples = max(512, max_samples)
    centers = rng.normal(0.0, 1.4, size=(n_clusters, n_features))
    labels = rng.choice(
        n_clusters,
        size=n_samples,
        p=np.array([1.0 - attack_share] + [attack_share / (n_clusters - 1)] * (n_clusters - 1)),
    )
    scales = rng.uniform(0.35, 1.10, size=(n_clusters, 1))
    x = centers[labels] + rng.normal(size=(n_samples, n_features)) * scales[labels]
    x += 0.12 * np.sin(np.arange(n_samples)[:, None] / 17.0)
    x = ((x - x.mean(axis=0)) / (x.std(axis=0) + 1e-9)).astype(np.float32)
    return DatasetBundle(name=name, x=x, source="synthetic_proxy")


def load_dataset(
    path_value: Optional[str],
    name: str,
    max_samples: int,
    seed: int,
    strict: bool,
    preserve_input_scale: bool,
) -> DatasetBundle:
    if path_value:
        path = Path(path_value).expanduser()
        return load_real_dataset(path, name, max_samples, preserve_input_scale)
    if strict:
        raise ValueError(f"--{name.lower()} is required when --strict-data is set")
    print(f"[warning] {name}: no path supplied; using synthetic_proxy data.")
    return make_proxy_dataset(name, max_samples, seed)


def make_profiles(n_executors: int, n_threats: int, seed: int) -> ExecutorProfiles:
    rng = np.random.default_rng(seed)
    vulnerabilities = rng.beta(2.0, 5.0, size=(n_executors, n_threats))
    features = rng.normal(size=(n_executors, 16))
    confidence = rng.uniform(0.55, 0.95, size=n_executors)
    fault_rates = rng.uniform(1e-4, 8e-4, size=n_executors)
    attack_graph = rng.uniform(0.0, 1.0, size=(n_executors, n_executors))
    attack_graph *= rng.random((n_executors, n_executors)) < 0.32
    np.fill_diagonal(attack_graph, 0.0)
    transform_graph = pairwise_diversity(features)
    service_cost = rng.uniform(0.4, 1.4, size=n_executors)
    deadlines = rng.uniform(0.8, 2.0, size=n_executors)
    return ExecutorProfiles(
        vulnerabilities=vulnerabilities,
        features=features,
        confidence=confidence,
        fault_rates=fault_rates,
        attack_graph=attack_graph,
        transform_graph=transform_graph,
        service_cost=service_cost,
        deadlines=deadlines,
    )


class Scheduler:
    """Common state and deterministic feature projection for all schedulers."""

    name = "Scheduler"

    def __init__(self, input_dim: int, profiles: ExecutorProfiles, seed: int):
        self.input_dim = input_dim
        self.p = profiles
        self.n = len(profiles.confidence)
        self.n_threats = profiles.vulnerabilities.shape[1]
        self.rng = np.random.default_rng(seed)
        self.prev = np.arange(2, dtype=np.int64)
        self.step_id = 0
        self.proj = self.rng.normal(
            0.0, 1.0 / math.sqrt(max(1, input_dim)), size=(input_dim, self.n_threats)
        )

    def threat(self, sample: np.ndarray) -> np.ndarray:
        return softmax(sample @ self.proj)

    def update_common_state(self, selected: np.ndarray, success: np.ndarray) -> None:
        self.p.confidence *= 0.998
        self.p.confidence[selected] = (
            0.80 * self.p.confidence[selected] + 0.20 * success[selected]
        )
        self.prev = selected
        self.step_id += 1

    def step(self, sample: np.ndarray, r: int) -> np.ndarray:
        raise NotImplementedError


class AMDSScheduler(Scheduler):
    name = "AMDS"

    def __init__(
        self,
        input_dim: int,
        profiles: ExecutorProfiles,
        seed: int,
        predictor: Optional[KerasThreatPredictor] = None,
    ):
        super().__init__(input_dim, profiles, seed)
        self.predictor = predictor
        self.known_proj = self.rng.normal(
            0.0,
            1.0 / math.sqrt(max(1, input_dim)),
            size=(input_dim, self.n_threats - 1),
        )
        self.q = np.zeros((3, 3), dtype=np.float64)
        self.weights = np.array([0.50, 0.30, 0.20], dtype=np.float64)
        self.alpha = 0.40
        self.gamma = 0.20
        self.alpha_0, self.beta_0 = 0.40, 0.30
        self.gamma_0, self.delta_0 = 0.20, 0.10
        self.beta_max, self.gamma_max, self.delta_max = 0.40, 0.30, 0.20
        self.defense_prev = np.zeros(self.n, dtype=np.float64)
        self.heterogeneity_prev = np.zeros(self.n, dtype=np.float64)
        self.confidence_prev = np.zeros(self.n, dtype=np.float64)
        self.fixed_plan = np.arange(self.n, dtype=np.int64)
        self.diversity = pairwise_diversity(self.p.features)

    def assess_threat_level(self, sample: np.ndarray) -> Tuple[np.ndarray, bool]:
        if self.predictor is not None:
            threat = self.predictor.predict(sample)
        else:
            known = softmax(sample @ self.known_proj)
            unknown = float(np.max(known) < 0.5)
            threat = np.concatenate([known, np.array([unknown])])
        return threat, bool(threat[-1] > 0.5)

    def calculate_heterogeneity(self) -> np.ndarray:
        # Paper Eq. (10): one score per executor relative to co-active executors.
        active = self.prev if len(self.prev) else np.arange(self.n)
        return self.diversity[:, active].mean(axis=1)

    def choose_action(self, total_steps: int = 1000) -> int:
        epsilon = max(0.01, 0.10 * (1.0 - min(self.step_id, total_steps) / total_steps))
        if self.rng.random() < epsilon:
            return int(self.rng.integers(3))
        return int(np.argmax(self.q[0]))

    def update_weights(self, action: int) -> None:
        q_value = self.q[0, action]
        self.weights[action] = min(self.weights[action] + self.alpha * q_value, 1.0)
        self.weights /= self.weights.sum()

    def step(self, sample: np.ndarray, r: int) -> np.ndarray:
        threat, is_unknown = self.assess_threat_level(sample)

        # Eq. (9) in the paper; this corrects the sign ambiguity in DCPS.ipynb.
        defense = -(self.p.vulnerabilities @ threat)
        task_success = np.clip(1.0 + defense, 0.0, 1.0)
        history_confidence = 0.80 * self.p.confidence + 0.20 * (
            0.70 * task_success + 0.30 * math.exp(-0.10)
        )
        heterogeneity = self.calculate_heterogeneity()

        action = self.choose_action()
        self.update_weights(action)
        scores = (
            self.weights[0] * defense
            + self.weights[1] * history_confidence
            + self.weights[2] * heterogeneity
        )
        if is_unknown:
            selected = self.fixed_plan[:r].copy()
        else:
            scores += self.rng.normal(0.0, 0.10, size=self.n)
            selected = top_r(scores, r)

        progress = min(self.step_id, 1000) / 1000.0
        delta_d = float(np.mean(defense) - np.mean(self.defense_prev))
        delta_h = float(np.mean(heterogeneity) - np.mean(self.heterogeneity_prev))
        delta_c = abs(float(np.mean(history_confidence) - np.mean(self.confidence_prev)))
        threat_reward = 1.0 - float(threat[-1])
        alpha_t = self.alpha_0 * (1.0 - progress)
        beta_t = self.beta_0 + progress * (self.beta_max - self.beta_0)
        gamma_t = self.gamma_0 + progress * (self.gamma_max - self.gamma_0)
        delta_t = self.delta_0 + progress * (self.delta_max - self.delta_0)
        reward = alpha_t * delta_d + beta_t * delta_h + gamma_t * delta_c + delta_t * threat_reward

        best_next_action = int(np.argmax(self.q[1]))
        target = reward + self.gamma * self.q[1, best_next_action]
        self.q[0, action] += self.alpha * (target - self.q[0, action])
        self.defense_prev = defense.copy()
        self.heterogeneity_prev = heterogeneity.copy()
        self.confidence_prev = history_confidence.copy()
        self.update_common_state(selected, task_success)
        return selected


class OADSFcheduler(Scheduler):
    name = "OADSF"

    def __init__(self, input_dim: int, profiles: ExecutorProfiles, seed: int):
        super().__init__(input_dim, profiles, seed)
        state_dim = self.n + self.n_threats
        self.dqn_w1 = self.rng.normal(0, 0.12, (state_dim, 64))
        self.dqn_w2 = self.rng.normal(0, 0.12, (64, 64))
        self.dqn_w3 = self.rng.normal(0, 0.12, (64, 32))
        self.value_head = self.rng.normal(0, 0.10, (32, 1))
        self.advantage_head = self.rng.normal(0, 0.10, (32, self.n))

    def step(self, sample: np.ndarray, r: int) -> np.ndarray:
        threat = self.threat(sample)
        direct_risk = self.p.vulnerabilities @ threat
        propagated = direct_risk.copy()
        frontier = direct_risk.copy()
        for depth in range(3):
            frontier = self.p.attack_graph.T @ frontier / (self.n + depth)
            propagated += (0.55 ** (depth + 1)) * frontier
        state = np.concatenate([threat, propagated])
        hidden1 = np.maximum(state @ self.dqn_w1, 0.0)
        hidden2 = np.maximum(hidden1 @ self.dqn_w2, 0.0)
        hidden3 = np.maximum(hidden2 @ self.dqn_w3, 0.0)
        value = float(hidden3 @ self.value_head[:, 0])
        advantage = hidden3 @ self.advantage_head
        priorities = value + advantage - np.mean(advantage)
        scores = priorities - propagated - 0.10 * self.p.service_cost
        selected = top_r(scores, r)
        success = np.clip(1.0 - direct_risk, 0.0, 1.0)
        reward = float(np.mean(success[selected]) - 0.05 * np.mean(self.p.service_cost[selected]))
        target = reward + 0.95 * float(np.max(priorities))
        td_error = target - float(np.mean(priorities[selected]))
        self.advantage_head[:, selected] += 0.002 * td_error * hidden3[:, None]
        self.value_head[:, 0] += 0.001 * td_error * hidden3
        self.update_common_state(selected, success)
        return selected


class ERLScheduler(Scheduler):
    name = "ERL"

    def __init__(self, input_dim: int, profiles: ExecutorProfiles, seed: int):
        super().__init__(input_dim, profiles, seed)
        state_dim = self.n_threats + self.n * 2
        self.actor1 = self.rng.normal(0, 0.15, (state_dim, 48))
        self.actor2 = self.rng.normal(0, 0.15, (48, self.n + 4))
        self.value_w = self.rng.normal(0, 0.10, state_dim)

    def step(self, sample: np.ndarray, r: int) -> np.ndarray:
        threat = self.threat(sample)
        risk = self.p.vulnerabilities @ threat
        state = np.concatenate([threat, risk, self.p.confidence])
        hidden = np.tanh(state @ self.actor1)
        logits = hidden @ self.actor2
        policy = softmax(logits)
        executor_policy = policy[: self.n]
        encryption_policy = policy[self.n :]
        attack_cost = risk * (1.0 + np.dot(encryption_policy, np.arange(1, 5)))
        value = float(state @ self.value_w)
        scores = executor_policy + 0.08 * self.p.confidence - 0.12 * attack_cost + 0.002 * value
        selected = top_r(scores, r)
        success = np.clip(1.0 - risk, 0.0, 1.0)
        reward = float(np.mean(success[selected]) - 0.05 * np.mean(attack_cost[selected]))
        advantage = reward - value
        policy_gradient = -policy
        policy_gradient[selected] += 1.0 / r
        self.actor2 += 0.001 * advantage * np.outer(hidden, policy_gradient)
        self.value_w += 0.001 * advantage * state
        self.update_common_state(selected, success)
        return selected


class MDSFScheduler(Scheduler):
    name = "MDSF"

    def __init__(self, input_dim: int, profiles: ExecutorProfiles, seed: int):
        super().__init__(input_dim, profiles, seed)
        self.output_projection = self.rng.normal(
            0.0, 1.0 / math.sqrt(input_dim), size=(input_dim, self.n)
        )
        self.sequences: Dict[int, np.ndarray] = {}
        self.sequence_positions: Dict[int, int] = {}
        self.current_schemes: Dict[int, np.ndarray] = {}

    def build_mtg_sequence(self, r: int) -> np.ndarray:
        schemes = np.asarray(list(itertools.combinations(range(self.n), r)), dtype=np.int64)
        membership = np.zeros((len(schemes), self.n), dtype=np.int8)
        membership[np.arange(len(schemes))[:, None], schemes] = 1
        intersections = membership @ membership.T
        hop_distance = r - intersections

        # Greedy Hamiltonian-path approximation: repeatedly choose the most
        # distant unvisited SIG, breaking ties randomly to increase entropy.
        unvisited = np.ones(len(schemes), dtype=bool)
        current = int(self.rng.integers(len(schemes)))
        order = [current]
        unvisited[current] = False
        while np.any(unvisited):
            candidates = np.flatnonzero(unvisited)
            distances = hop_distance[current, candidates]
            farthest = candidates[distances == distances.max()]
            current = int(self.rng.choice(farthest))
            order.append(current)
            unvisited[current] = False
        return schemes[np.asarray(order)]

    def step(self, sample: np.ndarray, r: int) -> np.ndarray:
        if r not in self.sequences:
            self.sequences[r] = self.build_mtg_sequence(r)
            self.sequence_positions[r] = 0

        executor_outputs = np.tanh(sample @ self.output_projection)
        active = self.current_schemes.get(r)
        if active is None:
            inconsistent = True
        else:
            active_outputs = executor_outputs[active]
            inconsistent = float(np.std(active_outputs)) > 0.28

        if inconsistent:
            position = self.sequence_positions[r]
            result = self.sequences[r][position].copy()
            self.sequence_positions[r] = (position + 1) % len(self.sequences[r])
            self.current_schemes[r] = result
        else:
            result = active.copy()
        success = np.clip(1.0 - np.abs(executor_outputs), 0.0, 1.0)
        self.update_common_state(result, success)
        return result


class HCVCSScheduler(Scheduler):
    name = "HCVCS"

    def __init__(self, input_dim: int, profiles: ExecutorProfiles, seed: int):
        super().__init__(input_dim, profiles, seed)
        self.diversity = pairwise_diversity(self.p.features)
        self.evidence_projection = self.rng.normal(
            0.0, 1.0 / math.sqrt(input_dim), size=(input_dim, self.n_threats)
        )

    def step(self, sample: np.ndarray, r: int) -> np.ndarray:
        # Vulnerability M-fork tree evidence, without an AIM-like classifier.
        evidence = np.abs(np.tanh(sample @ self.evidence_projection))
        evidence /= evidence.sum() + 1e-12
        vulnerability = self.p.vulnerabilities @ evidence
        # Vulnerability M-fork proxy: aggregate the strongest threat branches.
        branch_risk = np.sort(self.p.vulnerabilities * evidence, axis=1)[:, -3:].sum(axis=1)

        # HET-CON/HCVCS evaluates candidate online-executor schemes. For ten
        # executors this is C(10, R), matching the combination cost discussed
        # in the original paper instead of reducing it to a top-R sort.
        schemes = np.asarray(list(itertools.combinations(range(self.n), r)), dtype=np.int64)
        scheme_diversity = self.diversity[schemes[:, :, None], schemes[:, None, :]]
        pair_count = r * (r - 1)
        scheme_h = scheme_diversity.sum(axis=(1, 2)) / max(1, pair_count)
        scheme_c = self.p.confidence[schemes].mean(axis=1)
        scheme_risk = (vulnerability + branch_risk)[schemes].mean(axis=1)

        decision = np.column_stack([scheme_h, scheme_c, scheme_risk])
        normalized = decision / (np.linalg.norm(decision, axis=0) + 1e-12)
        weighted = normalized * np.array([0.55, 0.30, 0.15])
        positive = np.array([weighted[:, 0].max(), weighted[:, 1].max(), weighted[:, 2].min()])
        negative = np.array([weighted[:, 0].min(), weighted[:, 1].min(), weighted[:, 2].max()])
        d_positive = np.linalg.norm(weighted - positive, axis=1)
        d_negative = np.linalg.norm(weighted - negative, axis=1)
        closeness = d_negative / (d_positive + d_negative + 1e-12)
        selected = schemes[int(np.argmax(closeness))]
        success = np.clip(1.0 - vulnerability, 0.0, 1.0)
        self.update_common_state(selected, success)
        return selected


class TTTAScheduler(Scheduler):
    name = "TTTA"

    def __init__(self, input_dim: int, profiles: ExecutorProfiles, seed: int):
        super().__init__(input_dim, profiles, seed)
        self.last_switch = 0
        self.task_counter = 0
        self.task_projection = self.rng.normal(
            0.0, 1.0 / math.sqrt(input_dim), size=(input_dim, self.n)
        )

    def step(self, sample: np.ndarray, r: int) -> np.ndarray:
        task_load = np.abs(np.tanh(sample @ self.task_projection))
        self.task_counter += 1
        time_trigger = (self.step_id - self.last_switch) >= 7
        stochastic_threshold = self.rng.uniform(0.58, 0.82)
        task_trigger = self.task_counter >= 11 or float(np.max(task_load)) > stochastic_threshold
        if time_trigger or task_trigger or len(self.prev) != r:
            jitter = self.rng.uniform(-0.03, 0.03, self.n)
            score = self.p.confidence - 0.35 * task_load - 0.08 * self.p.service_cost + jitter
            selected = top_r(score, r)
            self.last_switch = self.step_id
            self.task_counter = 0
        else:
            selected = self.prev.copy()
        success = np.clip(1.0 - task_load, 0.0, 1.0)
        self.update_common_state(selected, success)
        return selected


class HHACScheduler(Scheduler):
    name = "HHAC"

    def __init__(self, input_dim: int, profiles: ExecutorProfiles, seed: int):
        super().__init__(input_dim, profiles, seed)
        self.status = np.ones(self.n, dtype=np.int8)
        self.health_projection = self.rng.normal(
            0.0, 1.0 / math.sqrt(input_dim), size=(input_dim, self.n)
        )

    def step(self, sample: np.ndarray, r: int) -> np.ndarray:
        observed_loss = np.abs(np.tanh(sample @ self.health_projection))
        health = 0.58 * self.p.confidence + 0.42 * (1.0 - observed_loss)
        self.status[health < 0.44] = 0
        self.status[health > 0.61] = 1
        score = health + 0.08 * self.status - 0.04 * self.p.service_cost
        selected = top_r(score, r)
        self.status[selected] = 1
        success = np.clip(1.0 - observed_loss, 0.0, 1.0)
        self.update_common_state(selected, success)
        return selected


class MDHRScheduler(Scheduler):
    name = "MDHR"

    def __init__(self, input_dim: int, profiles: ExecutorProfiles, seed: int):
        super().__init__(input_dim, profiles, seed)
        self.diversity = pairwise_diversity(self.p.features)
        self.executor_models = self.rng.normal(
            0.0, 1.0 / math.sqrt(input_dim), size=(self.n, input_dim, 3)
        )

    def step(self, sample: np.ndarray, r: int) -> np.ndarray:
        # Scheduler-arbitrator collaboration from heterogeneous outputs.
        outputs = np.einsum("d,ndk->nk", sample, self.executor_models)
        votes = np.argmax(outputs, axis=1)
        counts = np.bincount(votes, minlength=3)
        majority = int(np.argmax(counts))
        consistency = (votes == majority).astype(np.float64)
        output_margin = np.partition(outputs, -2, axis=1)[:, -1] - np.partition(outputs, -2, axis=1)[:, -2]
        arbitration = 0.70 * consistency + 0.30 * np.tanh(np.abs(output_margin))
        selected: List[int] = [int(np.argmax(arbitration))]
        while len(selected) < r:
            diversity = self.diversity[:, selected].mean(axis=1)
            score = 0.45 * diversity + 0.35 * arbitration + 0.20 * self.p.confidence
            score[selected] = -np.inf
            selected.append(int(np.argmax(score)))
        result = np.asarray(selected, dtype=np.int64)
        success = np.clip(arbitration, 0.0, 1.0)
        self.update_common_state(result, success)
        return result


class HTSNScheduler(Scheduler):
    name = "HTSN"

    def __init__(self, input_dim: int, profiles: ExecutorProfiles, seed: int):
        super().__init__(input_dim, profiles, seed)
        self.flow_projection = self.rng.normal(
            0.0, 1.0 / math.sqrt(input_dim), size=(input_dim, self.n)
        )

    def step(self, sample: np.ndarray, r: int) -> np.ndarray:
        flow_time = np.abs(np.tanh(sample @ self.flow_projection))
        durations = self.p.service_cost * (1.0 + flow_time)
        priority = self.p.confidence + 0.25 * self.p.deadlines - 0.20 * durations

        # Phase 1: assign streams in descending priority to earliest slots.
        order = np.argsort(priority)[::-1]
        start = np.zeros(self.n, dtype=np.float64)
        finish = np.zeros(self.n, dtype=np.float64)
        cursor = 0.0
        for executor in order:
            start[executor] = cursor
            finish[executor] = cursor + durations[executor]
            cursor = finish[executor]

        # Phase 2: reverse-priority adjustment to reduce end-to-end delay.
        for executor in order[::-1]:
            slack = max(0.0, self.p.deadlines[executor] - durations[executor])
            shift = min(start[executor], 0.5 * slack)
            start[executor] -= shift
            finish[executor] -= shift
        score = priority - 0.15 * finish
        selected = top_r(score, r)
        success = np.clip(1.0 - flow_time, 0.0, 1.0)
        self.update_common_state(selected, success)
        return selected


SCHEDULER_TYPES = {
    "AMDS": AMDSScheduler,
    "OADSF": OADSFcheduler,
    "ERL": ERLScheduler,
    "MDSF": MDSFScheduler,
    "HCVCS": HCVCSScheduler,
    "TTTA": TTTAScheduler,
    "HHAC": HHACScheduler,
    "MDHR": MDHRScheduler,
    "HTSN": HTSNScheduler,
}


def benchmark_one(
    dataset: DatasetBundle,
    algorithm: str,
    r: int,
    iterations: int,
    warmup: int,
    repeats: int,
    n_executors: int,
    n_threats: int,
    seed: int,
    amds_predictor: Optional[KerasThreatPredictor],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    n_samples = len(dataset.x)
    for repeat in range(repeats):
        run_seed = stable_seed(seed, dataset.name, algorithm, r, repeat)
        profiles = make_profiles(n_executors, n_threats, run_seed)
        if algorithm == "AMDS":
            scheduler = AMDSScheduler(
                dataset.x.shape[1], profiles, run_seed + 1, predictor=amds_predictor
            )
        else:
            scheduler = SCHEDULER_TYPES[algorithm](
                dataset.x.shape[1], profiles, run_seed + 1
            )
        order_rng = np.random.default_rng(run_seed + 2)
        order = order_rng.integers(0, n_samples, size=warmup + iterations)
        executor_sets: List[Tuple[int, ...]] = []
        similarity = 1.0 - pairwise_diversity(profiles.features)

        for index in order[:warmup]:
            selected = scheduler.step(dataset.x[index], r)
            executor_sets.append(tuple(int(v) for v in selected))
            evaluate_runtime_metrics(executor_sets, profiles.fault_rates, similarity)

        gc_was_enabled = gc.isenabled()
        gc.disable()
        start = time.perf_counter_ns()
        checksum = 0
        for index in order[warmup:]:
            selected = scheduler.step(dataset.x[index], r)
            executor_sets.append(tuple(int(v) for v in selected))
            td, psi, cmfr = evaluate_runtime_metrics(
                executor_sets, profiles.fault_rates, similarity
            )
            checksum += int(selected[0])
        elapsed_ns = time.perf_counter_ns() - start
        if gc_was_enabled:
            gc.enable()

        rows.append(
            {
                "dataset": dataset.name,
                "source": dataset.source,
                "algorithm": algorithm,
                "R": r,
                "repeat": repeat + 1,
                "iterations": iterations,
                "runtime_ms_per_cycle": elapsed_ns / iterations / 1e6,
                "timing_scope": "full_method_control_cycle",
                "checksum": checksum + int((td + psi + cmfr) * 1e6),
            }
        )
    return rows


def summarize(raw_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str, int], List[float]] = {}
    sources: Dict[Tuple[str, str, int], str] = {}
    for row in raw_rows:
        key = (str(row["dataset"]), str(row["algorithm"]), int(row["R"]))
        groups.setdefault(key, []).append(float(row["runtime_ms_per_cycle"]))
        sources[key] = str(row["source"])

    summary = []
    for (dataset, algorithm, r), values in groups.items():
        a = np.asarray(values, dtype=np.float64)
        summary.append(
            {
                "dataset": dataset,
                "source": sources[(dataset, algorithm, r)],
                "algorithm": algorithm,
                "R": r,
                "mean_ms": float(a.mean()),
                "std_ms": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                "median_ms": float(np.median(a)),
                "min_ms": float(a.min()),
                "max_ms": float(a.max()),
                "repeats": len(a),
                "timing_scope": "full_method_control_cycle",
            }
        )
    return sorted(summary, key=lambda x: (x["dataset"], x["algorithm"], x["R"]))


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    import csv

    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_dataset(dataset: str, summary: Sequence[Dict[str, object]], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for figure generation") from exc

    colors = (
        "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
        "#56B4E9", "#000000", "#7A7A7A", "#6A3D9A",
    )
    markers = ("o", "s", "^", "D", "v", "P", "X", "<", ">")
    linestyles = ("-", "--", "-.", ":", "-", "--", "-.", ":", "-")

    fig, ax = plt.subplots(figsize=(8.8, 5.4), constrained_layout=True)
    all_means: List[float] = []
    for i, algorithm in enumerate(ALGORITHMS):
        rows = sorted(
            (x for x in summary if x["dataset"] == dataset and x["algorithm"] == algorithm),
            key=lambda x: int(x["R"]),
        )
        x = np.asarray([int(row["R"]) for row in rows])
        y = np.asarray([float(row["mean_ms"]) for row in rows])
        err = np.asarray([float(row["std_ms"]) for row in rows])
        all_means.extend(y.tolist())
        ax.errorbar(
            x, y, yerr=err, label=algorithm, color=colors[i], marker=markers[i],
            linestyle=linestyles[i], linewidth=1.8, markersize=6.2,
            markerfacecolor="white" if algorithm != "AMDS" else colors[i],
            markeredgewidth=1.3, capsize=2.5, elinewidth=0.9, zorder=10 - i,
        )

    positive = [v for v in all_means if v > 0]
    use_log = positive and max(positive) / min(positive) >= 12.0
    if use_log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    display_name = "CICIDS-2018" if dataset == "CICIDS" else "UNSW-NB15"
    ax.set_title(display_name, fontsize=14, fontweight="bold", pad=11)
    ax.set_xlabel("Redundancy level $R$", fontsize=12)
    ax.set_ylabel("Runtime per scheduling cycle (ms)", fontsize=12)
    ax.set_xticks(REDUNDANCY_LEVELS)
    ax.tick_params(axis="both", labelsize=10, direction="in", top=True, right=True)
    ax.grid(which="major", axis="both", color="#D9D9D9", linewidth=0.75, alpha=0.75)
    ax.grid(which="minor", axis="y", color="#ECECEC", linewidth=0.55, alpha=0.70)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("#333333")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5,
        frameon=False, fontsize=9, handlelength=2.7, columnspacing=1.25,
    )
    fig.savefig(output_dir / f"{dataset}_runtime.png", dpi=600, bbox_inches="tight")
    fig.savefig(output_dir / f"{dataset}_runtime.pdf", bbox_inches="tight")
    plt.close(fig)


def print_summary(summary: Sequence[Dict[str, object]]) -> None:
    print("\nMean runtime per scheduling cycle (ms)")
    print("Dataset  Algorithm   R=2       R=3       R=4       R=5")
    print("-" * 62)
    for dataset in ("CICIDS", "UNSW"):
        for algorithm in ALGORITHMS:
            values = {
                int(row["R"]): float(row["mean_ms"])
                for row in summary
                if row["dataset"] == dataset and row["algorithm"] == algorithm
            }
            print(
                f"{dataset:<8} {algorithm:<9} "
                + "  ".join(f"{values[r]:8.4f}" for r in REDUNDANCY_LEVELS)
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cicids", help="CICIDS CSV/NPY/NPZ file or CSV directory")
    parser.add_argument("--unsw", help="UNSW CSV/NPY/NPZ file or CSV directory")
    parser.add_argument(
        "--amds-model",
        help="Fallback AMDS model used for both datasets when dataset-specific models are absent",
    )
    parser.add_argument("--cicids-model", help="CICIDS AIM/MSTP Keras model")
    parser.add_argument("--unsw-model", help="UNSW AIM/MSTP Keras model")
    parser.add_argument("--output-dir", default="runtime_results")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--executors", type=int, default=10)
    parser.add_argument("--threat-classes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--strict-data", action="store_true",
        help="Fail instead of using proxy data when a dataset path is absent",
    )
    parser.add_argument(
        "--preserve-input-scale",
        action="store_true",
        help="Do not z-score input features (enabled automatically with --amds-model)",
    )
    return parser.parse_args()


def evaluate_runtime_metrics(
    executor_sets: Sequence[Tuple[int, ...]],
    fault_rates: np.ndarray,
    similarity: np.ndarray,
) -> Tuple[float, float, float]:
    """Evaluate Td, PSI and CMFR as part of the complete control cycle."""
    if len(executor_sets) < 2:
        td = 1.0
    else:
        current = executor_sets[-1]
        previous_occurrences = [
            i for i, item in enumerate(executor_sets[:-1]) if item == current
        ]
        td = float(len(executor_sets) - 1 - previous_occurrences[-1]) if previous_occurrences else float(len(executor_sets))

    selected = np.asarray(executor_sets[-1], dtype=np.int64)
    n = len(selected)
    exponent = math.floor(td / 10.0)
    psi = (1.0 - 0.1) ** (n - 1) * (1.0 - (1.0 - 0.2) ** (n ** exponent))

    numerator = 0.0
    denominator = 0.0
    for i_pos in range(n):
        i = selected[i_pos]
        for j_pos in range(i_pos + 1, n):
            j = selected[j_pos]
            phi = float(similarity[i, j])
            numerator += float(fault_rates[i] * fault_rates[j] * phi)
            denominator += phi
    cmfr = numerator / denominator if denominator > 1e-12 else 0.0
    return td, psi, cmfr


def validate_args(args: argparse.Namespace) -> None:
    for field in ("iterations", "repeats", "max_samples", "executors", "threat_classes"):
        if getattr(args, field) <= 0:
            raise ValueError(f"--{field.replace('_', '-')} must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if args.executors < max(REDUNDANCY_LEVELS):
        raise ValueError("--executors must be at least 5")


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_paths = {
        "CICIDS": args.cicids_model or args.amds_model,
        "UNSW": args.unsw_model or args.amds_model,
    }
    predictors: Dict[str, Optional[KerasThreatPredictor]] = {}
    threat_classes: Dict[str, int] = {}
    for dataset_name, model_path in model_paths.items():
        if model_path:
            predictor = KerasThreatPredictor(Path(model_path).expanduser())
            predictors[dataset_name] = predictor
            threat_classes[dataset_name] = predictor.threat_classes
            print(
                f"[model] {dataset_name}: {predictor.model_path}, "
                f"input_shape={predictor.input_shape}, "
                f"threat_classes={predictor.threat_classes}"
            )
        else:
            predictors[dataset_name] = None
            threat_classes[dataset_name] = args.threat_classes
            print(
                f"[warning] {dataset_name} AMDS model not supplied; AIM threat "
                "assessment uses a deterministic validation proxy."
            )

    datasets = (
        load_dataset(
            args.cicids, "CICIDS", args.max_samples, args.seed,
            args.strict_data,
            args.preserve_input_scale or predictors["CICIDS"] is not None,
        ),
        load_dataset(
            args.unsw, "UNSW", args.max_samples, args.seed,
            args.strict_data,
            args.preserve_input_scale or predictors["UNSW"] is not None,
        ),
    )
    for dataset in datasets:
        print(
            f"[data] {dataset.name}: {len(dataset.x)} samples, "
            f"{dataset.x.shape[1]} numeric features, source={dataset.source}"
        )
    print(
        "[timing] Full control-cycle scope: every method executes its own "
        "observation/perception, decision, update and Td/PSI/CMFR evaluation."
    )

    raw_rows: List[Dict[str, object]] = []
    total = len(datasets) * len(ALGORITHMS) * len(REDUNDANCY_LEVELS)
    task = 0
    for dataset in datasets:
        for algorithm in ALGORITHMS:
            for r in REDUNDANCY_LEVELS:
                task += 1
                print(f"[{task:02d}/{total}] {dataset.name:<7} {algorithm:<6} R={r}")
                raw_rows.extend(
                    benchmark_one(
                        dataset=dataset,
                        algorithm=algorithm,
                        r=r,
                        iterations=args.iterations,
                        warmup=args.warmup,
                        repeats=args.repeats,
                        n_executors=args.executors,
                        n_threats=threat_classes[dataset.name],
                        seed=args.seed,
                        amds_predictor=predictors[dataset.name],
                    )
                )

    summary = summarize(raw_rows)
    write_csv(output_dir / "runtime_raw.csv", raw_rows)
    write_csv(output_dir / "runtime_summary.csv", summary)
    plot_dataset("CICIDS", summary, output_dir)
    plot_dataset("UNSW", summary, output_dir)
    print_summary(summary)

    metadata = [
        f"python={sys.version.split()[0]}",
        f"platform={platform.platform()}",
        f"processor={platform.processor()}",
        f"numpy={np.__version__}",
        f"iterations={args.iterations}",
        f"warmup={args.warmup}",
        f"repeats={args.repeats}",
        "timer=time.perf_counter_ns",
        "baseline_implementation=mechanism_aligned_reference",
        f"amds_implementation=paper_aligned_DCPS_refactor",
        f"cicids_amds_model={predictors['CICIDS'].model_path if predictors['CICIDS'] else 'projection_validation_only'}",
        f"unsw_amds_model={predictors['UNSW'].model_path if predictors['UNSW'] else 'projection_validation_only'}",
        "timing_scope=full_method_control_cycle",
        "included=method_specific_perception,state_building,decision,online_update,Td_PSI_CMFR",
        "excluded=dataset_file_io,result_csv_io,plotting",
    ]
    (output_dir / "runtime_environment.txt").write_text("\n".join(metadata) + "\n", encoding="utf-8")
    print(f"\nSaved results and figures to: {output_dir}")


if __name__ == "__main__":
    main()
