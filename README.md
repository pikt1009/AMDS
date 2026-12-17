# AMDS: Adaptive Mimic Defense with Executor Scheduling based on Meta-Learning and LLM

Official clean code release for the manuscript **"Adaptive Mimic Defense with Executor Scheduling based on Meta-Learning and LLM for Cloud Platform Management"**.

This repository contains **only the core source code, unified configuration, and verified benchmark summaries** (no multi-gigabyte datasets, model weights, or raw image caches).

---

## Repository Structure

```text
AMDS-Code/
├── config.yaml                         # Single unified source of truth for paths & hyperparameters
├── PARAMETERS.md                       # Symbol-to-code mapping (Eqs. 1–9, Algorithms 1–2)
├── requirements.txt                    # Python dependencies
├── amds/
│   ├── __init__.py
│   ├── config.py                       # YAML/env/CLI configuration loader
│   ├── packet_aim_runtime.py           # PacketAIM (DCA + PE + Asymmetric CNN) & OnlineDAML (Eqs. 1–2, 6)
│   ├── qwen_predictor.py               # Qwen3-8B single-step first-token logit extractor (Eq. 5)
│   ├── window_latency_runtime.py       # WeightQ, executor_values, WindowController (Eqs. 3–5, 7–9)
│   ├── baseline_schedulers.py          # Baseline scheduler definitions (OADSF, ERL, MDSF, HCVCS, TTTA, HHAC, MDHR, HTSN)
│   └── metrics.py                      # Unified Td, PSI, and CMFR evaluation metrics
├── experiments/
│   ├── run_aim_unknown_eval.py         # Table II: Zero-leakage unknown-threat benchmark (5 seeds, GPU)
│   ├── run_first_token_eval.py         # Table IV & Table V: AMDS GPU end-to-end runtime (first-token logits)
│   ├── run_baselines_full_e2e.py       # Table IV: Complete end-to-end GPU benchmark for all 8 baselines
│   └── qwen_gpu_smoke.py               # Sanity test for Qwen3-8B CUDA offload
├── legacy/                             # Historical prototype scripts (DCPS, CMFR, T_d prototypes)
└── results/                            # Verified CSV & JSON audit outputs for Tables II, IV, and V
```

---

## Environment Setup

1. **Install Python dependencies** (Python 3.10+, PyTorch with CUDA):
   ```bash
   pip install -r requirements.txt
   ```

2. **Enable CUDA offload in `llama-cpp-python`** (example for NVIDIA Ada `sm_89` with CUDA 11.8):
   ```bash
   export CUDACXX=/usr/local/cuda/bin/nvcc
   CMAKE_BUILD_PARALLEL_LEVEL=16 \
   CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=89" \
   FORCE_CMAKE=1 \
   pip install --no-cache-dir --force-reinstall --no-deps llama-cpp-python==0.3.16
   ```
   Verify GPU offload:
   ```bash
   python -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"
   ```

3. **Prepare Datasets & LLM Weight** (not bundled due to size):
   - **CICIDS-2018**: Place CSVs (`02-14-2018.csv`, `02-15-2018.csv`, `02-16-2018.csv`, `02-21-2018.csv`, `02-28-2018.csv`, `03-02-2018.csv`) under `./data/cicids2018/` (or set `AMDS_CICIDS_DIR`).
   - **UNSW-NB15**: Place `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` under `./data/unsw_nb15/` (or set `AMDS_UNSW_DIR`).
   - **Qwen3-8B-Q4_K_M.gguf**: Download `Qwen3-8B-Instruct` Q4_K_M GGUF and place at `./models/Qwen3-8B-Q4_K_M.gguf` (or set `AMDS_QWEN_GGUF`).

---

## Reproducing Paper Tables

All scripts read defaults from [`config.yaml`](config.yaml) and accept `--cicids-dir`, `--unsw-dir`, `--qwen-gguf`, and `--out-dir` overrides:

1. **Table II — Unknown-Threat Detection (Zero Data Leakage, 5 Seeds)**:
   ```bash
   python experiments/run_aim_unknown_eval.py
   ```
2. **Table IV (AMDS) & Table V — End-to-End Component Latency ($R=5$, 5×200 Cycles, First-Token Logit Inference)**:
   ```bash
   python experiments/run_first_token_eval.py --repeats 5 --warmup 20 --cycles-per-run 200 --r 5
   ```
   *(If PyTorch & `llama-cpp-python` load conflicting `libstdc++.so.6`, launch with `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6`.)*
3. **Table IV (All 8 Baselines) — Complete End-to-End Baseline Pipelines ($R=5$, 5×200 Cycles)**:
   ```bash
   python experiments/run_baselines_full_e2e.py --repeats 5 --warmup 20 --cycles-per-run 200 --r 5
   ```

---

## Summary of Verified Results (in `results/`)

### Table II (AIM Unknown-Threat Evaluation, 5-Seed Mean)

| Dataset | Setting | Macro-F1 (%) | Balanced Accuracy (%) | Unknown Recall (%) | Perturbed Recall (%) | Benign FPR (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| UNSW-NB15 | Class holdout (`Shellcode`, `Worms`) | 90.32 | 90.11 | 93.77 | — | 4.81 |
| UNSW-NB15 | Feature perturbation (10%) | 90.02 | 89.56 | — | 86.80 | — |
| CICIDS-2018 | Class holdout (`Bot`) | 96.65 | 96.99 | 98.57 | — | 4.49 |
| CICIDS-2018 | Feature perturbation (10%) | 96.85 | 96.97 | — | 98.42 | — |

### Table IV & Table V (End-to-End Controller Runtime at $R=5$, 1,000 Cycles/Dataset on NVIDIA vGPU-32GB)

- **AMDS Complete Cycle**: **`118.489 ± 0.383 ms`** (CICIDS-2018: AIM `2.192 ms` + SL `116.162 ms` + Control `0.135 ms`), **`173.126 ± 0.413 ms`** (UNSW-NB15: AIM `2.263 ms` + SL `170.722 ms` + Control `0.141 ms`); `1,000/1,000` valid predictions on both datasets.
- **Complete End-to-End Baselines**: `OADSF` `4.560 / 4.598 ms`, `ERL` `1.817 / 1.883 ms`, `HCVCS` `1.126 / 1.135 ms`, `MDHR` `1.074 / 1.091 ms`, `HTSN` `0.982 / 0.929 ms`, `HHAC` `0.962 / 0.927 ms`, `MDSF` `0.939 / 0.911 ms`, `TTTA` `0.853 / 0.853 ms`.
- **High-Confidence Fast-Path (Cached LLM Prior)**: **`1.843 ± 0.032 ms`** (CICIDS-2018) and **`1.904 ± 0.067 ms`** (UNSW-NB15).

For full hyperparameter definitions, see [`PARAMETERS.md`](PARAMETERS.md).
