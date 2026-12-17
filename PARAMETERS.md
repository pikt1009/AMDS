# AMDS Unified Parameter Reference (`PARAMETERS.md`)

All hyperparameters and paths in this repository are centralized in [`config.yaml`](config.yaml) and loaded via [`amds/config.py`](amds/config.py). Every parameter below matches the notation and equations in the manuscript *"Adaptive Mimic Defense with Executor Scheduling based on Meta-Learning and LLM for Cloud Platform Management"*.

---

## 1. Path & Environment Overrides

| Config Key (`config.yaml`) | Default Path | Environment Variable | CLI Flag | Description |
| :--- | :--- | :--- | :--- | :--- |
| `paths.cicids_dir` | `./data/cicids2018` | `AMDS_CICIDS_DIR` | `--cicids-dir` | Directory holding CICIDS-2018 daily CSV files |
| `paths.unsw_dir` | `./data/unsw_nb15` | `AMDS_UNSW_DIR` | `--unsw-dir` | Directory holding `UNSW_NB15_{training,testing}-set.csv` |
| `paths.qwen_gguf` | `./models/Qwen3-8B-Q4_K_M.gguf` | `AMDS_QWEN_GGUF` | `--qwen-gguf` | Quantized `Qwen3-8B-Instruct` GGUF checkpoint |
| `paths.output_dir` | `./outputs` | `AMDS_OUT_DIR` | `--out-dir` / `--results-dir` | Root output directory for runtime logs & CSVs |

---

## 2. Dataset & Unknown-Threat Evaluation Protocol

| Parameter | CICIDS-2018 Value | UNSW-NB15 Value | Source File |
| :--- | :--- | :--- | :--- |
| Threat classes $C$ | $6$ (`benign`, `dos`, `brute_force`, `bot`, `infiltration`, `other`) | $10$ (`normal`, `generic`, `exploits`, `fuzzers`, `dos`, `reconnaissance`, `analysis`, `backdoor`, `shellcode`, `worms`) | `experiments/run_first_token_eval.py` |
| Capture files / CSVs | `02-14`, `02-15`, `02-16`, `02-21`, `03-02` (+ `02-28` for 6-class runtime) | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` | `experiments/run_aim_unknown_eval.py` |
| Dropped leakage columns | `Label`, `Timestamp`, `Dst Port` | `id`, `label`, `attack_cat` | `experiments/run_aim_unknown_eval.py` |
| Categorical encoding | None (numeric flow features) | Top-$K$ one-hot (`proto=15`, `service=12`, `state=10`) | `experiments/run_aim_unknown_eval.py` |
| Held-out unknown classes | `Bot` (Table II class holdout) | `Shellcode`, `Worms` (Table II class holdout) | `experiments/run_aim_unknown_eval.py` |
| Split protocol | Within-day chronological + flow-disjoint ($70\% / 15\% / 15\%$) | Exact feature-fingerprint deduplication + disjoint ($70\% / 15\% / 15\%$) | `experiments/run_aim_unknown_eval.py` |
| Random seeds | `42, 43, 44, 45, 46` ($5$ independent runs) | `42, 43, 44, 45, 46` ($5$ independent runs) | `config.yaml` |
| Perturbation ratio | $10\%$ Gaussian perturbation | $10\%$ Gaussian perturbation | `experiments/run_aim_unknown_eval.py` |
| Threshold calibration $\tau_{\text{val}}$ | Validation-only Neyman–Pearson ($\text{FPR}_{\text{benign}} \le 5\%$) | Validation-only quantile ($\text{FPR}_{\text{benign}} \le 5\%$) | `experiments/run_aim_unknown_eval.py` |

---

## 3. AIM Module: Packet Representation & Lightweight CNN

| Paper Symbol | Config Key / Variable | Unified Value | Reference |
| :--- | :--- | :--- | :--- |
| $P$ | `aim.packet_window_size_P` | `10` consecutive packets / window | Section IV-A, `amds/packet_aim_runtime.py` |
| $L$ | `aim.packet_payload_bytes_L` | `1486` payload bytes / packet | Section IV-A, `amds/packet_aim_runtime.py` |
| Input tensor $\mathbf{I}$ | `aim.channels` | $(1, 3, 10, 1486)$: `[payload/255, log1p(dt), dir]` | `packet_tensor()`, `amds/packet_aim_runtime.py` |
| DCA MLP ($\mathbf{W}_1, \mathbf{W}_2$) | `aim.dca_hidden_dim` | `Linear(2, 8) -> ReLU -> Linear(8, 2) -> Softmax` | `PacketAIM.attention`, `amds/packet_aim_runtime.py` |
| Positional encoding | Sinusoidal PE buffer | Fixed $\sin/\cos$ across $L=1486$, $P=10$ | `PacketAIM.position`, `amds/packet_aim_runtime.py` |
| Asymmetric Conv blocks | `aim.cnn_channels` | `block1: 3 -> 32`, `block2: 32 -> 64` (`(1,3)` + `(3,1)` + `MaxPool2d(1,2)`) | `PacketAIM.block`, `amds/packet_aim_runtime.py` |
| $\tau$ (Early-exit threshold) | `aim.early_exit_threshold_tau` | `0.95` ($\max_c \hat{y}_{i,c} \ge \tau$) | Eq. (6), `PacketAIM.forward` |
| $\varepsilon$ (Label smoothing) | `aim.label_smoothing_eps` | `0.10` | Eq. (6), `smoothed_loss()` |

---

## 4. DAML: Dual-Loop Meta-Learning Parameter Adaptation (Algorithm 1)

| Paper Symbol | Config Key / Variable | Unified Value | Reference |
| :--- | :--- | :--- | :--- |
| $C_{\max}$ | `daml.inner_steps_online` / `offline` | `5` (online drift update) / `3` (offline refinement) | `OnlineDAML(inner_steps)` |
| $\boldsymbol{\alpha}$ | `daml.alpha_backbone` / `alpha_head` | `1e-4` (`block1.`, `block2.`), `1e-3` (attention & heads) | Eq. (1), `amds/packet_aim_runtime.py` |
| $\epsilon$ | `daml.inner_stop_epsilon` | `1e-4` (`|L_prev - L_cur| < epsilon`) | Algorithm 1 Line 12 |
| $\eta_{\text{imp}}$ | `daml.implicit_hessian_eta_imp` | `1e-2` in $(I + \eta_{\text{imp}} H_i)^{-1}$ | Eq. (2), `OnlineDAML.adapt` |
| MINRES solver | `minres_tolerance`, `minres_max_iter` | `tol = 1e-5` (`rtol = 1e-6`), `maxiter = 20` | `implicit_minres()` |
| $\beta_0, \chi_\beta$ | `daml.meta_lr_beta0`, `meta_lr_chi_beta` | `beta_t = 1e-3 / (1 + 1.0 * L_val)` | Algorithm 1 Line 21 |
| $\delta_{\text{dev}}$ | `daml.rollback_deviation_delta_dev` | `0.10` (rollback if $L_{\text{val}} > 1.1 \cdot \bar{\ell}_{\text{hist}}$) | Algorithm 1 Line 25 |
| $|\mathcal{B}_g|$, baseline window | `checkpoint_buffer_size`, `historical_baseline_window` | `5` checkpoints, `10`-step moving baseline | `OnlineDAML` `deque(maxlen=...)` |

---

## 5. SL Module: Qwen3-8B-Instruct Semantic Guidance & LLM-Guided Q-Learning

### 5.1 LLM Model & Serving Configuration (`Qwen3-8B-Instruct`)

| Aspect | Unified Setting | Purpose / Notes |
| :--- | :--- | :--- |
| **Paper LLM Model** | `Qwen3-8B-Instruct` (frozen, no fine-tuning) | Referenced in Section III-B (`[35]`) and Section IV-B for semantic threat prediction & vulnerability weighting |
| **Deployment Format & Quantization** | `Qwen3-8B-Q4_K_M.gguf` (5.03 GB; SHA-256: `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`) | 4-bit K-quant GGUF fits cleanly inside GPU VRAM alongside PyTorch AIM & RL tensors |
| **Inference Engine** | `llama-cpp-python==0.3.16` compiled with CUDA 11.8 (`-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=89`) | Full GPU offload (`n_gpu_layers=-1`), `flash_attn=True`, `use_mmap=True` |
| **Context & Batching** | `n_ctx = 2048`, `n_batch = 512`, `logits_all = False`, `temperature = 0.0` | Accommodates $10$-step threat history ($C=6$ or $10$) + $10\times C$ CVSS vulnerability matrix (~679 / ~1085 prompt tokens) |
| **Reasoning Suppression** | `/no_think` in system prompt + prefilled empty block `<think>\n\n</think>\n` | Disables multi-sentence chain-of-thought reasoning to keep control-plane latency deterministic |
| **First-Token Logit Extraction** | Map classes $0 \dots C-1 \to$ single-token letters `A..F` (CICIDS) / `A..J` (UNSW); run `eval(prompt)` and extract `r^(t+Delta)` from final logit vector via $\hat{\mathbf{z}}^{(t+\Delta)} = \mathrm{softmax}(\mathbf{r}^{(t+\Delta)})$ (Eq. 5) | Directly realizes Eq. (5) in a single forward pass without autoregressive JSON decoding (`1000/1000` valid probability vectors) |
| **Intra-Cycle KV-Cache Reuse** | Append `\nVulnerability weight class:` (`psi_suffix`) and run `eval(psi_suffix)` without `reset()` | Reuses the prompt's GPU KV-cache to extract $\boldsymbol{\psi}^{(t)}$ in one incremental step |
| **Hallucination / Validation Guard** | Verify finiteness, $[0, 1]$ bounds, and $\sum \hat{z}_c = 1$; fallback to $\boldsymbol{\psi} = \mathbf{1}/C$ and $\hat{\mathbf{z}} = \mathbf{z}^{(t)}$ | Section IV-B safety guard (`0/1000` fallbacks observed under logit extraction) |

### 5.2 Semantic Calibration & Q-Learning Parameters

| Paper Symbol | Config Key / Variable | Unified Value | Reference |
| :--- | :--- | :--- | :--- |
| LLM Backbone | `sl_qwen.paper_model_name` / `gguf_file` | `Qwen3-8B-Instruct` (`Qwen3-8B-Q4_K_M.gguf`) | Section III-B, `amds/qwen_predictor.py` |
| Inference Strategy | `sl_qwen.inference_mode` | Single-step first-token logit extraction ($\hat{\mathbf{z}}^{(t+\Delta)} = \mathrm{softmax}(\mathbf{r}^{(t+\Delta)})$ via Eq. 5) + KV-cache reuse for $\boldsymbol{\psi}^{(t)}$ | Section III-B & V-E |
| $\lambda_u$ | `sl_qwen.confidence_sensitivity_lambda_u` | `1.0` ($u^{(t)} = \exp(-\lambda_u L_{\text{val}}^{(t)})$) | Section III-B |
| $\kappa$ | `sl_qwen.semantic_calibration_kappa` | `0.5` ($\mathbf{z}^{(t)} = \mathrm{norm}(\mathbf{s} \odot [\mathbf{1} + \kappa(1 - u^{(t)})\boldsymbol{\psi}^{(t)}])$) | Eq. (4) |
| $\rho$ | `sl_qwen.predictive_gain_rho` | `0.1` ($\lambda_{\text{pred}}^{(t)} = \rho(1 - u^{(t)})$) | Eq. (3) |
| $N, R$ | `executor_pool_N`, `runtime_benchmark_R` | $N = 10$ executors, $R \in \{2,3,4,5\}$ ($R=5$ in runtime Tables IV–V) | Section IV-B & V-E |
| Action space $\mathcal{A}'$ | `scheduling.q_learning.action_step` | `66` normalized weight triples $(\omega_d, \omega_h, \omega_c)$ on $0.1$-grid | `WeightQ`, `amds/window_latency_runtime.py` |
| $\eta_q, \gamma_q$ | `learning_rate_eta_q`, `discount_factor_gamma_q` | `0.4`, `0.2` | `WeightQ.choose` |
| $\varepsilon$-greedy schedule | `epsilon_start`, `epsilon_end`, `decay_steps` | Linear decay `0.10 -> 0.01` over `1000` steps | `WeightQ.choose` |
| $\xi, \phi, \lambda$ | `confidence_params` | $\xi = 0.9$, $\phi = 0.5$, $\lambda = 0.1$ | Section IV-B, `executor_values()` |

---

## 6. End-to-End Runtime Benchmark & Baseline Settings (Tables IV & V)

| Component / Method | Parameter Summary | Source File |
| :--- | :--- | :--- |
| **Measurement Boundary** | Raw packet window ready $\to$ CUDA-synced GPU preprocessing & perception $\to$ scheduling/RL update $\to$ flushed JSONL command | `experiments/run_first_token_eval.py`, `experiments/run_baselines_full_e2e.py` |
| **Cycle Budget** | $R = 5$, $5$ independent runs (`seeds 42..46`), `20` warm-up + `200` measured cycles/run = `1,000` cycles/dataset | `config.yaml` |
| **Baselines Shared Front-End** | `StandardCNN` (`3->32->64`, `(1,3)+(3,1)` conv, no DCA/PE/DAML/early-exit), `4` offline epochs | `experiments/run_baselines_full_e2e.py` |
| **OADSF** [26] | 3-hop attack-graph risk propagation + GPU Dueling DQN (`128->128->64`, replay `512`, batch `32`, `lr=1e-3`, $\gamma=0.95$, soft $\tau=0.05$) | `experiments/run_baselines_full_e2e.py` |
| **ERL** [28] | GPU PPO Actor-Critic (`128->128`, rollout `16`, `3` epochs, clip `0.20`, `lr=3e-4`) + encryption-layer cost | `experiments/run_baselines_full_e2e.py` |
| **HCVCS** [18] & **MDSF** [6] | Exhaustive $\binom{10}{5} = 252$ candidate schemes (symbiotic diversity TOPSIS / MTG inconsistency switching) | `experiments/run_baselines_full_e2e.py` |
| **TTTA, HHAC, MDHR, HTSN** | `StandardCNN` perception + complete scheduling controller + JSONL command publication | `experiments/run_baselines_full_e2e.py` |

---

## 7. Hardware & Software Testbed (`runtime_audit.json`)

| Item | Specification |
| :--- | :--- |
| **GPU** | NVIDIA vGPU-32GB (Ada Lovelace `sm_89`) |
| **CUDA / PyTorch** | CUDA 11.8 (`nvcc V11.8.89`), PyTorch `2.7.1+cu118` |
| **Python / LLM Runtime** | Python `3.10`, `llama-cpp-python==0.3.16` (`GGML_CUDA=on`, `flash_attn=True`) |
| **Timing Synchronization** | `torch.cuda.synchronize()` enforced at all stage and cycle boundaries |
