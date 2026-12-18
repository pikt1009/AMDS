# AMDS experimental parameters

*Adaptive Mimic Defense with Executor Scheduling based on Meta-Learning and LLM for Cloud Platform Management*

Sections 1 and 2 describe the manuscript's packet-based experiments. Section 3 specifies the revised controller benchmark. Section 4 records the alternative CSV configuration, project identifiers and unresolved settings. Equation numbers follow the supplied manuscript. The reported configurations have not been independently verified against execution logs.

## 1. Traffic representation and threat detection

### 1.1 Data partitioning and evaluation

The packet protocol in Sections IV-A, V-A, V-E and Appendix A uses bidirectional flows as the unit of partitioning. Each window inherits the split of its parent flow.

| Parameter | Setting |
|---|---|
| Datasets | UNSW-NB15 and CICIDS-2018 (CSE-CIC-IDS2018). |
| Input | IP-layer packet captures with direction and timing information. |
| Chronological split | Assign the earliest 70% of flows to development and the remaining 30% to testing. Draw validation flows from development. |
| Leakage control | Partition flows before constructing windows or applying noise. Use development data for normalization, model selection and threshold calibration. Reserve test labels for evaluation. |
| Class holdout | Exclude Shellcode and Worms on UNSW-NB15 and Infiltration on CICIDS-2018 from training and validation. Evaluate these attacks only at test time. |
| Byte perturbation | In a separate experiment, perturb 10% of the known-class test samples. Add Gaussian noise with standard deviation $25/255$ to normalized byte values and clip to $[0,1]$. Keep the original labels. |
| Metrics | Report macro-F1 and balanced accuracy in both settings. Evaluate recall on held-out attacks for class holdout and on perturbed known attacks for byte perturbation. |

Balanced accuracy averages the class recalls with equal weights. Recall on an attack subset depends on the detection rule. Flagging a sample as malicious and assigning it an explicit unknown label are distinct evaluation criteria.

### 1.2 AIM architecture and training

| Parameter | Setting |
|---|---|
| Window and length | $P=10$ consecutive packets. Truncate or pad each IP-layer packet to $L=1486$ bytes. |
| Input representation | $P\times L\times 3$ per window. The channel-first tensor has shape $(B,3,10,1486)$ for batch size $B$. |
| Channels | Normalized byte value $b/255$, log interval $\log(1+\Delta t)$ and binary direction. |
| Directional attention | Two directional summaries enter a $2\to8\to2$ network with ReLU and softmax. Apply fixed sinusoidal positional encoding. |
| Convolutional blocks | Channels $3\to32\to64$. Each block combines $1\times3$ and $3\times1$ kernels with $1\times2$ max pooling. |
| Classification head | Global average pooling followed by a $C$-class softmax produces the current threat distribution $\mathbf H_{\mathrm{cur}}$. |
| Loss, Eq. (7) | Inverse-frequency class weights and label smoothing $\varepsilon=0.1$. Assign $1-\varepsilon$ to the true class and $\varepsilon/(C-1)$ to each other class. |
| CNN optimization | Adam, learning rate $10^{-3}$ and mini-batch size 32. |

## 2. Adaptation and executor scheduling

### 2.1 Dual-loop meta-learning (DAML)

| Parameter | Setting |
|---|---|
| Task sampling | Two tasks per meta-update. Each task uses five support and five query samples per class from development flows. |
| Update budget | Up to five inner adaptation steps per task and 1,000 outer updates. |
| Inner rates, Eq. (1) | $10^{-4}$ for the convolutional blocks and $10^{-3}$ for attention and classification layers. |
| Stopping rule | Stop when the absolute change in consecutive query losses falls below $10^{-4}$ (Algorithm 1, line 12). |
| Correction, Eq. (2) | $\eta_{\mathrm{imp}}=10^{-2}$. Appendix A specifies at most 20 MINRES iterations and a relative residual tolerance of $10^{-5}$. |
| Outer learning rate | $\beta_t=\beta_0/(1+\chi_\beta\bar{\ell}_t)$, with $\beta_0=10^{-3}$ and $\chi_\beta=1$. The term $\bar{\ell}_t$ denotes mean query loss over the current task batch. |
| Rollback | Restore the checkpoint with the lowest stored loss from the five-entry buffer if $\bar{\ell}_t>1.1\bar{\ell}_{\mathrm{hist}}$. The baseline averages the preceding ten meta-updates. |

### 2.2 Q-learning and executor selection

| Parameter | Setting |
|---|---|
| Executor pool | $N=10$ candidates and $R\in\{2,3,4,5\}$ active executors. Runtime measurements use $R=5$. |
| State and confidence | Current threat class, redundancy and confidence bin. Use $u^{(t)}=\exp(-\lambda_u L_{\mathrm{val}}^{(t)})$, $\lambda_u=1$, and $b_t=\min(9,\lfloor10u^{(t)}\rfloor)$. |
| Actions | 66 nonnegative triples $(\omega_d,\omega_h,\omega_c)$ on a 0.1 grid. The weights sum to one. |
| Q-update, Eq. (3) | Learning rate $\eta_q=0.4$ and discount factor $\gamma_q=0.2$. Exploration decreases linearly from 0.10 to 0.01 over 1,000 steps. |
| Reward, Eqs. (4), (6) | Weight the negative KL divergence from the forecast to the calibrated current distribution by $\lambda_{\mathrm{pred}}^{(t)}=\rho(1-u^{(t)})$ with $\rho=0.1$. |
| Calibration, Eq. (5) | $\mathbf z^{(t)}=\mathrm{norm}(\mathbf s\odot[\mathbf 1+\kappa(1-u^{(t)})\boldsymbol\psi^{(t)}])$, with $\kappa=0.5$ and $\mathbf s=\mathbf H_{\mathrm{cur}}$. |
| Selection, Eqs. (8)–(10) | Use the current threat distribution and CVSS profiles to score defense and heterogeneity. Combine these with historical confidence and activate the top $R$. Confidence parameters are $\xi=0.9$, $\phi=0.5$ and $\lambda=0.1$. |

### 2.3 Forecasting comparison

AMDS-LSTM and AMDS-GRU replace only the forecast. Both retain AIM, Qwen-based semantic calibration, the Q-learning configuration and the executor selection rule (Section V-C). The manuscript uses ten recent threat distributions and the executor vulnerability profiles as inputs to frozen Qwen3-8B. In the Appendix A configuration, Transformers uses BF16 inference with greedy decoding. A five-second timeout or invalid output triggers uniform calibration weights and uses the current distribution as the forecast.

## 3. Revised controller runtime benchmark

### 3.1 Quantized Qwen3-8B inference

| Parameter | Setting |
|---|---|
| Checkpoint | Frozen Qwen3-8B, `Qwen3-8B-Q4_K_M.gguf`, approximately 5.03 GB. |
| Inference engine | `llama-cpp-python` 0.3.16, full GPU offload, Flash Attention and memory mapping enabled. |
| Context and batching | Context limit 2,048 tokens, prompt batch capacity 512 tokens, final-position logits only. |
| Prompt | Ten recent threat distributions and a $10\times C$ CVSS matrix. About 679 tokens on CICIDS-2018 and 1,085 on UNSW-NB15. |
| Candidate labels | Map the ordered classes to A–F on CICIDS-2018 ($C=6$) and A–J on UNSW-NB15 ($C=10$). Each candidate is a single token. |
| Forecast | Evaluate the prompt. Select the $C$ candidate logits at the first output position and compute $\hat{\mathbf z}^{(t+\Delta)}=\mathrm{softmax}(\mathbf r^{(t+\Delta)})$ over those candidates. |
| Semantic prior | Append the vulnerability-weight suffix and evaluate it using the prompt's existing KV cache. This incremental evaluation supplies $\boldsymbol\psi^{(t)}$ for Eq. (5). |
| Validation and fallback | Check finiteness, probability bounds and unit sum. For invalid output, use a uniform prior and the current calibrated distribution as the forecast. |

Both evaluations share a prefix within one cycle. The cached scheduling variant reuses a prior from an earlier cycle and skips the semantic update.

### 3.2 Timing and reporting

| Parameter | Setting |
|---|---|
| Environment | NVIDIA 32 GB vGPU (Ada, SM 89), CUDA 11.8, Python 3.10 and PyTorch 2.7.1+cu118. |
| Benchmark design | $R=5$. Five runs with seeds 42–46. Each run has 20 warm-up and 200 measured cycles, giving 1,000 timed cycles per dataset. |
| Controller boundary | Start when the packet window is ready for preprocessing. Stop after writing and flushing the selection command to the JSONL output. Synchronize CUDA at stage and cycle boundaries. |
| Full-cycle definition | Include preprocessing, AIM inference, both Qwen evaluations, the Q-learning update, executor scoring and selection, and command publication. |
| Separate costs | Exclude packet collection, loading, warm-up, physical switching and asynchronous DAML updates from steady-state controller timing. Report drift-triggered adaptation separately. |
| Reporting | Summarize the five run means by their mean and standard deviation. For the component table, compute each statistic within each dataset and average the two values equally. |

Averages of dataset medians and 95th percentiles are distinct from pooled quantiles. Switching latency starts at the reconfiguration command and ends when the new executor set is ready.

## 4. Configuration records and implementation details

### 4.1 Scope of the inference configurations

| Parameter | Manuscript, Appendix A and Section V-F | Revised timing benchmark |
|---|---|---|
| Model | Frozen Qwen/Qwen3-8B, BF16 [37] | Frozen Qwen3-8B, Q4_K_M GGUF |
| Engine | Transformers | llama-cpp-python 0.3.16 |
| Context | 4,096 tokens | 2,048 tokens |
| Output | Greedy decoding, at most 256 new tokens | Forecast from prompt logits and semantic prior from incremental suffix logits |
| Guard | Five-second timeout or invalid output triggers fallback | Distribution validity checks. No separate timeout specified. |
| Online adaptation | One update in each timed controller cycle | Drift-triggered and asynchronous, measured separately |
| Platform | Ubuntu 22.04 LTS, Xeon Platinum 8481C, 25 vCPUs, 90 GB RAM, 32 GB vGPU, Python 3.10, PyTorch 2.1.2 | Section 3.2 of this reference |
| Baseline timing | Scheduling-loop benchmark with synthetic proxy inputs | Shared CNN and controller benchmark in Section 4.4 of this reference |

The two protocols differ in both inference and adaptation. Their latency difference cannot be attributed solely to quantization or to next-token scoring. A complete timing audit requires both Qwen calls and the associated postprocessing to fall inside the measured interval.

### 4.2 Flow-feature CSV configuration

The following record for `experiments/run_aim_unknown_eval.py` differs from the paper's packet protocol. Identify the script and split that generated each result before associating the revised recall values with either configuration.

| Item | CICIDS-2018 | UNSW-NB15 |
|---|---|---|
| CSV files | 02-14, 02-15, 02-16, 02-21, 03-02. The runtime record also lists 02-28. | Official training and testing CSVs |
| Excluded columns | `Label`, `Timestamp`, `Dst Port` | `id`, `label`, `attack_cat` |
| Categorical processing | Numeric flow features | One-hot encoding of the most frequent `proto` (15), `service` (12) and `state` (10) values |
| Held-out attacks | Bot | Shellcode and Worms |
| Train / validation / test | 70% / 15% / 15% within days, chronological, grouped by flow | 70% / 15% / 15% with exact feature-fingerprint deduplication |
| Decision threshold | Validation-only Neyman–Pearson rule | Validation quantile |
| Target benign false-positive rate | At most 5% on validation data | At most 5% on validation data |

The CSV record gives “10% Gaussian perturbation” without specifying the sampling unit, affected columns, standard deviation or clipping. Exact feature deduplication alone cannot establish flow disjointness. That requires a check of flow identities across splits.

### 4.3 Revised runtime options

| Item | Configuration record |
|---|---|
| Class order, CICIDS-2018 | A benign, B dos, C brute_force, D bot, E infiltration, F other |
| Class order, UNSW-NB15 | A normal, B generic, C exploits, D fuzzers, E dos, F reconnaissance, G analysis, H backdoor, I shellcode, J worms |
| GGUF source | [Qwen/Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/main/Qwen3-8B-Q4_K_M.gguf) |
| SHA-256 | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| Build | CUDA 11.8, nvcc V11.8.89, `-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=89` |
| Model options | `n_gpu_layers=-1`, `flash_attn=True`, `use_mmap=True`, `n_ctx=2048`, `n_batch=512`, `logits_all=False`, `temperature=0.0` |
| Prompt formatting | `/no_think` and the prefilled block `<think>\n\n</think>\n` |
| Incremental evaluation | After `eval(prompt)`, append `\nVulnerability weight class:` and call `eval(psi_suffix)` without `reset()`. |
| Output checks | The timing record reports 1,000 valid vectors per dataset with no fallback. This verifies numerical validity only. |
| CNN early exit | The runtime configuration lists a threshold of 0.95 on the largest class probability. The manuscript does not locate the exit branch. |
| DAML steps | Up to five for an online drift update and three for offline refinement in the implementation record. |
| MINRES tolerance | The record lists `tol=1e-5` and `rtol=1e-6`. Appendix A gives a relative tolerance of $10^{-5}$. Check the active solver argument for each run. |
| Synchronization | `torch.cuda.synchronize()` at each stage and cycle boundary. |

### 4.4 Revised baseline timing settings

Reference numbers follow Section V-D of the supplied PDF. These are benchmark implementations.

| Method | Benchmark configuration |
|---|---|
| Shared front end | StandardCNN with channels $3\to32\to64$ and kernels $1\times3$ and $3\times1$. Four offline epochs. DCA, positional encoding, DAML and early exit disabled. |
| OADSF [26] | Three-hop risk propagation, dueling DQN layers 128/128/64, replay capacity 512, batch size 32, learning rate $10^{-3}$, discount 0.95 and soft update 0.05. |
| ERL [28] | PPO actor–critic layers 128/128, rollout length 16, three epochs, clip 0.20, learning rate $3\times10^{-4}$ and encryption-layer cost. |
| HCVCS [19] and MDSF [7] | Enumerate $\binom{10}{5}=252$ candidate sets. HCVCS uses symbiotic diversity and TOPSIS. MDSF uses MTG inconsistency switching. |
| TTTA [20], HHAC [43], MDHR [6] and HTSN [44] | StandardCNN, method-specific scheduling and JSONL command publication. |

### 4.5 Forecasting ablations

| Parameter | AMDS-LSTM | AMDS-GRU |
|---|---|---|
| Replaced output | Future threat distribution | Future threat distribution |
| Retained components | AIM, Qwen semantic calibration, Q-learning and top-$R$ selection | Same as AMDS-LSTM |
| Predictor | LSTM | GRU |
| Sequence length, input layout and forecast horizon | Unreported | Unreported |
| Hidden units, recurrent depth and dropout | Unreported | Unreported |
| Loss, optimizer, learning rate, batch size and stopping rule | Unreported | Unreported |

The ten-step Qwen prompt does not establish the training sequence length used in either recurrent baseline.

### 4.6 Repository paths and identifiers

The following paths and configuration keys are transcribed from the project reference. Source files, effective overrides and run logs are outside the supplied materials.

| Config Key (`config.yaml`) | Default Path | Environment Variable | CLI Flag | Description |
| :--- | :--- | :--- | :--- | :--- |
| `paths.cicids_dir` | `./data/cicids2018` | `AMDS_CICIDS_DIR` | `--cicids-dir` | Directory holding CICIDS-2018 daily CSV files |
| `paths.unsw_dir` | `./data/unsw_nb15` | `AMDS_UNSW_DIR` | `--unsw-dir` | Directory holding `UNSW_NB15_{training,testing}-set.csv` |
| `paths.qwen_gguf` | `./models/Qwen3-8B-Q4_K_M.gguf` | `AMDS_QWEN_GGUF` | `--qwen-gguf` | Quantized `Qwen3-8B` GGUF checkpoint |
| `paths.output_dir` | `./outputs` | `AMDS_OUT_DIR` | `--out-dir` / `--results-dir` | Root output directory for runtime logs & CSVs |

| Purpose | Module or script |
|---|---|
| Configuration | `config.yaml` and `amds/config.py` |
| Packet representation and adaptation | `amds/packet_aim_runtime.py` |
| Semantic prediction | `amds/qwen_predictor.py` |
| Q-learning | `amds/window_latency_runtime.py` |
| CSV detection evaluation | `experiments/run_aim_unknown_eval.py` |
| Runtime measurement | `experiments/run_first_token_eval.py` and `experiments/run_baselines_full_e2e.py` |
| Timing metadata | `runtime_audit.json` |

| Parameter | Recorded key or identifier |
|---|---|
| $P$ | `aim.packet_window_size_P` |
| $L$ | `aim.packet_payload_bytes_L` |
| Input tensor $\mathbf{I}$ | `aim.channels` |
| DCA MLP ($\mathbf{W}_1, \mathbf{W}_2$) | `aim.dca_hidden_dim` |
| Positional encoding | Sinusoidal PE buffer |
| Asymmetric Conv blocks | `aim.cnn_channels` |
| $\tau$ (Early-exit threshold) | `aim.early_exit_threshold_tau` |
| $\varepsilon$ (Label smoothing) | `aim.label_smoothing_eps` |
| $C_{\max}$ | `daml.inner_steps_online` / `offline` |
| $\boldsymbol{\alpha}$ | `daml.alpha_backbone` / `alpha_head` |
| $\epsilon$ | `daml.inner_stop_epsilon` |
| $\eta_{\text{imp}}$ | `daml.implicit_hessian_eta_imp` |
| MINRES solver | `minres_tolerance`, `minres_max_iter` |
| $\beta_0, \chi_\beta$ | `daml.meta_lr_beta0`, `meta_lr_chi_beta` |
| $\delta_{\text{dev}}$ | `daml.rollback_deviation_delta_dev` |
| $\lvert\mathcal{B}_g\rvert$, baseline window | `checkpoint_buffer_size`, `historical_baseline_window` |
| LLM Backbone | `sl_qwen.paper_model_name` / `gguf_file` |
| Inference Strategy | `sl_qwen.inference_mode` |
| $\lambda_u$ | `sl_qwen.confidence_sensitivity_lambda_u` |
| $\kappa$ | `sl_qwen.semantic_calibration_kappa` |
| $\rho$ | `sl_qwen.predictive_gain_rho` |
| $N, R$ | `executor_pool_N`, `runtime_benchmark_R` |
| Action space $\mathcal{A}'$ | `scheduling.q_learning.action_step` |
| $\eta_q, \gamma_q$ | `learning_rate_eta_q`, `discount_factor_gamma_q` |
| $\varepsilon$-greedy schedule | `epsilon_start`, `epsilon_end`, `decay_steps` |
| $\xi, \phi, \lambda$ | `confidence_params` |
