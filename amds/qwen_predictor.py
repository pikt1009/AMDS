"""Single-step first-token logit extractor for Qwen3-8B (Eqs. 4–5 in the manuscript)."""

import json
import math
from typing import List, Tuple

import llama_cpp
from llama_cpp import Llama
import numpy as np


def prepare_class_token_ids(llm: Llama, c_num: int) -> Tuple[np.ndarray, List[int]]:
    """Map class indices 0..C-1 to single-token uppercase letters A..J and tokenize psi prompt suffix."""
    letters = [chr(ord("A") + i) for i in range(c_num)]
    toks = [llm.tokenize(ch.encode("utf-8"), add_bos=False) for ch in letters]
    assert all(len(t) == 1 for t in toks), f"Expected 1 token per class letter, got {toks}"
    class_ids = np.asarray([t[0] for t in toks], dtype=np.int64)
    psi_suffix = llm.tokenize(b"\nVulnerability weight class:", add_bos=False)
    return class_ids, psi_suffix


def build_first_token_prompt(classes: List[str], hist_ctx, vulnerabilities: np.ndarray) -> str:
    """Construct compact chat prompt ending immediately before the predicted class token."""
    c_num = len(classes)
    letters = [chr(ord("A") + i) for i in range(c_num)]
    cls_map = ", ".join(f"{letters[i]}={classes[i]}" for i in range(c_num))
    payload = {
        "history": np.round(hist_ctx, 2).tolist(),
        "vuln": np.round(vulnerabilities, 2).tolist(),
    }
    return (
        f"<|im_start|>system\nThreat classes: {cls_map}. Output single letter A-{letters[-1]}. /no_think<|im_end|>\n"
        "<|im_start|>user\n" + json.dumps(payload, separators=(",", ":")) + "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\nNext threat class:"
    )


def qwen_first_token_predict(
    llm: Llama,
    n_vocab: int,
    class_ids: np.ndarray,
    psi_suffix: List[int],
    classes: List[str],
    hist_ctx,
    vulnerabilities: np.ndarray,
    current: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, bool, int]:
    """Extract forecast z^(t+Delta) = softmax(r^(t+Delta)) and KV-reused psi^(t) from first-token logits."""
    n = len(current)
    try:
        prompt = build_first_token_prompt(classes, hist_ctx, vulnerabilities)
        toks = llm.tokenize(prompt.encode("utf-8"), add_bos=False)
        llm.reset()
        llm.eval(toks)
        ptr1 = llama_cpp.llama_get_logits_ith(llm._ctx.ctx, -1)
        r_fc = np.asarray([float(ptr1[int(idx)]) for idx in class_ids], dtype=np.float64)
        e_fc = np.exp(r_fc - np.max(r_fc))
        forecast = e_fc / e_fc.sum()

        llm.eval(psi_suffix)
        ptr2 = llama_cpp.llama_get_logits_ith(llm._ctx.ctx, -1)
        r_psi = np.asarray([float(ptr2[int(idx)]) for idx in class_ids], dtype=np.float64)
        e_psi = np.exp(r_psi - np.max(r_psi))
        psi = e_psi / e_psi.sum()

        valid = (
            np.all(np.isfinite(forecast))
            and np.all(np.isfinite(psi))
            and math.isclose(float(forecast.sum()), 1.0, abs_tol=1e-4)
            and math.isclose(float(psi.sum()), 1.0, abs_tol=1e-4)
        )
        if not valid:
            raise ValueError("Non-finite or unnormalized logit distribution")
        return psi, forecast, False, len(toks)
    except Exception:
        return np.full(n, 1.0 / n, dtype=np.float64), current.copy(), True, 0
