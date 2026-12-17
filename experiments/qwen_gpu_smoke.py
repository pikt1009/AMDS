"""10-call GPU smoke test for Qwen3-8B-Q4_K_M.gguf using unmasked fast GPU decoding."""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from llama_cpp import Llama

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from amds.config import load_config, resolve_paths

MODEL_PATH = str(resolve_paths(load_config())["qwen_gguf"])


def make_prompt(num_classes: int, labels, threat_history, exec_vulns) -> str:
    ex_psi = [round(1.0 / num_classes, 2)] * num_classes
    ex_fc = [round(1.0 / num_classes, 2)] * (num_classes - 1)
    ex_fc.append(round(1.0 - sum(ex_fc), 2))
    example = json.dumps({"psi": ex_psi, "forecast": ex_fc}, separators=(",", ":"))
    prompt_data = {
        "ordered_classes": labels,
        "threat_history": threat_history,
        "executor_vulnerabilities": exec_vulns,
    }
    return (
        "<|im_start|>system\nYou calibrate cyber threat probabilities. "
        f"Return ONLY compact JSON with exact keys psi and forecast, each an array of {num_classes} "
        "nonnegative 2-decimal floats matching ordered_classes; normalize forecast to sum to 1.00. "
        f"Example output: {example}\nNo markdown, no text, no reasoning. /no_think<|im_end|>\n"
        "<|im_start|>user\n"
        + json.dumps(prompt_data, separators=(",", ":"))
        + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n{"psi":['
    )


def reconstruct_json(raw_tail: str) -> str:
    txt = '{"psi":[' + raw_tail.strip()
    if not txt.endswith("}"):
        txt = txt + "}"
    return txt


def validate_output(text: str, num_classes: int) -> bool:
    try:
        data = json.loads(text)
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    for k in ("psi", "forecast"):
        arr = data.get(k)
        if not isinstance(arr, list) or len(arr) != num_classes:
            return False
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 or x > 1 for x in arr):
            return False
    return sum(data["forecast"]) > 1e-6


def run_smoke(llm: Llama, num_classes: int, calls: int = 5):
    rng = random.Random(42 + num_classes)
    labels = [f"class_{i}" for i in range(num_classes)]
    exec_vulns = [
        {"executor": f"exec-{i}", "scores": [round(((i + j) % 8 + 1) / 10, 2) for j in range(num_classes)]}
        for i in range(10)
    ]
    latencies = []
    valid_cnt = 0
    for idx in range(calls):
        hist = []
        for _ in range(10):
            row = [rng.random() + 0.05 for _ in range(num_classes)]
            s = sum(row)
            hist.append([round(v / s, 4) for v in row])
        prompt = make_prompt(num_classes, labels, hist, exec_vulns)
        t0 = time.perf_counter()
        out = llm.create_completion(
            prompt=prompt,
            max_tokens=160,
            temperature=0.0,
            stop=["}", "<|im_end|>"],
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        txt = reconstruct_json(out["choices"][0]["text"])
        ok = validate_output(txt, num_classes)
        valid_cnt += int(ok)
        latencies.append(dt_ms)
        print(f"  C={num_classes} call={idx} dt={dt_ms:.2f}ms valid={ok} text={txt}")
    return valid_cnt, latencies


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-gguf", type=str, default=MODEL_PATH)
    args = parser.parse_args()
    t_load = time.perf_counter()
    llm = Llama(
        model_path=args.qwen_gguf,
        n_ctx=2048,
        n_batch=512,
        n_gpu_layers=-1,
        flash_attn=True,
        use_mmap=True,
        verbose=False,
    )
    print(f"Loaded in {(time.perf_counter() - t_load):.2f}s")
    v6, l6 = run_smoke(llm, 6, calls=5)
    v10, l10 = run_smoke(llm, 10, calls=5)
    print(f"Summary C=6: {v6}/5 valid, steady mean(skip1)={sum(l6[1:])/4:.2f}ms")
    print(f"Summary C=10: {v10}/5 valid, steady mean(skip1)={sum(l10[1:])/4:.2f}ms")
