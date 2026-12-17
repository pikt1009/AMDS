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

## Core Parameter & LLM Configuration (`Qwen3-8B-Instruct`)

All hyperparameters are unified in [`config.yaml`](config.yaml) and documented in full in [`PARAMETERS.md`](PARAMETERS.md).

### 1. Frozen LLM Backbone & Serving Settings (Section III-B / IV-B / V-E)

| Configuration Item | Exact Value | Description |
| :--- | :--- | :--- |
| **Paper LLM Model** | **`Qwen3-8B-Instruct`** (frozen, zero fine-tuning) | Used in SL to produce vulnerability weights $\boldsymbol{\psi}^{(t)}$ and threat forecast $\hat{\mathbf{z}}^{(t+\Delta)}$ |
| **Quantized Weight File** | `Qwen3-8B-Q4_K_M.gguf` (`Q4_K_M`, 5.03 GB) | Verified SHA-256: `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| **Inference Runtime** | `llama-cpp-python==0.3.16` (`GGML_CUDA=on`, `sm_89`) | Full GPU offload (`n_gpu_layers=-1`), `flash_attn=True`, `use_mmap=True` |
| **Context & Decoding** | `n_ctx=2048`, `n_batch=512`, `logits_all=False`, `temperature=0.0` | Greedy deterministic evaluation over 10-step history + $10\times C$ CVSS matrix |
| **Thinking Mode** | Disabled (`/no_think` + prefilled `<think>\n\n</think>\n`) | Suppresses chain-of-thought text tokens for low-latency control loops |
| **Inference Mode** | **Single-step first-token logit extraction** (`Eq. 5`) + KV reuse | Reads class-letter logits (`A..F` / `A..J`) $\mathbf{r}^{(t+\Delta)} \to \mathrm{softmax}(\mathbf{r}^{(t+\Delta)})$, then evaluates `\nVulnerability weight class:` reusing the cycle KV-cache for $\boldsymbol{\psi}^{(t)}$ |
| **Validation / Fallback** | Strict finiteness & simplex check (`1000/1000` valid) | Section IV-B guard: defaults to $\boldsymbol{\psi}=\mathbf{1}/C$, $\hat{\mathbf{z}}=\mathbf{z}^{(t)}$ on invalid output |

### 2. Unified AIM, DAML, and SL Scheduling Hyperparameters

| Module | Key Parameters (`config.yaml`) |
| :--- | :--- |
| **AIM Packet Tensor** | $P=10$ packets/window, $L=1486$ bytes/packet, 3 channels (`bytes/255`, `log1p(dt)`, `dir`), DCA (`2->8->2`), sinusoidal PE |
| **Lightweight CNN** | Asymmetric conv blocks (`3->32->64`, `(1,3)+(3,1)`), early-exit threshold $\tau=0.95$, label smoothing $\varepsilon=0.10$ |
| **DAML (Algorithm 1)** | `inner_steps=5` (`3` offline), $\alpha_{\text{backbone}}=10^{-4}$, $\alpha_{\text{head}}=10^{-3}$, Hessian $\eta_{\text{imp}}=10^{-2}$, MINRES (`tol=1e-5`, `maxiter=20`), meta-LR $\beta_t=10^{-3}/(1+L_{\text{val}})$, rollback $\delta_{\text{dev}}=0.10$, buffer $|\mathcal{B}_g|=5$ |
| **SL Calibration & Q-Learning** | $\lambda_u=1.0$, $\kappa=0.5$, $\rho=0.1$; $N=10$ executors, $R\in\{2,3,4,5\}$ ($R=5$ runtime), 66-action simplex (`0.1` step), $\eta_q=0.4$, $\gamma_q=0.2$, $\varepsilon: 0.10\to 0.01$ (`1000` steps), $\xi=0.9, \phi=0.5, \lambda=0.1$ |
| **Evaluation & Hardware** | 5 seeds (`42..46`), runtime `5 runs x (20 warm-up + 200 cycles)` on NVIDIA vGPU-32GB (CUDA 11.8, PyTorch `2.7.1+cu118`) |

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
