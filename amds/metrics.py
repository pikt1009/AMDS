"""Unified evaluation metrics (T_d, PSI, CMFR) matching Section V-B of the AMDS manuscript."""

from typing import Sequence, Tuple
import numpy as np


def compute_td(executor_sets: Sequence[Tuple[int, ...]]) -> float:
    """Mean interval between consecutive changes of the active executor set (higher = more stable)."""
    if len(executor_sets) < 2:
        return 1.0
    changes = [
        idx
        for idx in range(1, len(executor_sets))
        if executor_sets[idx] != executor_sets[idx - 1]
    ]
    if len(changes) >= 2:
        return float(changes[-1] - changes[-2])
    if len(changes) == 1:
        return float(len(executor_sets) - changes[0])
    return float(len(executor_sets))


def compute_psi(
    threat_exposure: float,
    redundancy: int,
    td: float,
    attack_period_ta: float = 10.0,
    abnormality_ph: float = 0.08,
) -> float:
    """Probability of Successful Intrusion (PSI) from Section V-B(2) (lower = safer)."""
    r = max(2, int(redundancy))
    p_ip = float(np.clip(threat_exposure, 1e-6, 0.999))
    exponent = r * max(1, int(td // max(1e-6, attack_period_ta)))
    return float(((1.0 - abnormality_ph) ** (r - 1)) * (1.0 - (1.0 - p_ip) ** exponent))


def compute_cmfr(
    failure_rates: np.ndarray,
    similarity_matrix: np.ndarray,
    active_set: Sequence[int],
) -> float:
    """Common Mode Failure Ratio (CMFR) across co-active executors from Section V-B(3) (lower = more reliable)."""
    idx = list(active_set)
    if len(idx) < 2:
        return 0.0
    num = 0.0
    den = 0.0
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            phi = float(similarity_matrix[i, j])
            num += float(failure_rates[i]) * float(failure_rates[j]) * phi
            den += phi
    return num / max(den, 1e-12)
