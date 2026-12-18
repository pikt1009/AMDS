# AMDS Parameter Reference

AMDS loads configuration values from `config.yaml` through `amds/config.py`. The tables below group settings by module. Paths are relative to the project root.

## Paths and overrides

| Configuration key | Default path | Environment variable | Command-line option |
|---|---|---|---|
| `paths.cicids_dir` | `./data/cicids2018` | `AMDS_CICIDS_DIR` | `--cicids-dir` |
| `paths.unsw_dir` | `./data/unsw_nb15` | `AMDS_UNSW_DIR` | `--unsw-dir` |
| `paths.qwen_gguf` | `./models/Qwen3-8B-Q4_K_M.gguf` | `AMDS_QWEN_GGUF` | `--qwen-gguf` |
| `paths.output_dir` | `./outputs` | `AMDS_OUT_DIR` | `--out-dir` or `--results-dir` |

## Data and evaluation

### Flow features

`experiments/run_aim_unknown_eval.py` reads the flow-feature CSV files. The class holdout and Gaussian perturbation settings apply to separate evaluations.

| Setting | CICIDS-2018 | UNSW-NB15 |
|---|---|---|
| Input files | Daily CSVs for `02-14`, `02-15`, `02-16`, `02-21`, `03-02` | `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` |
| Columns excluded from features | `Label`, `Timestamp`, `Dst Port` | `id`, `label`, `attack_cat` |
| Categorical encoding | Numeric features only | One-hot encoding of the top 15 `proto`, 12 `service` and 10 `state` values |
| Partitioning | Chronological within each day, with each flow assigned to one split | Deduplication by exact feature fingerprint before partitioning |
| Training / validation / test | 70% / 15% / 15% | 70% / 15% / 15% |
| Classes excluded from training and validation | `Bot` | `Shellcode`, `Worms` |
| Gaussian perturbation ratio | 10% | 10% |
| Detection threshold | Neyman–Pearson rule on the validation set | Quantile of validation scores |
| Target false-positive rate on benign validation samples | At most 5% | At most 5% |

### Runtime classes and token mapping

`experiments/run_first_token_eval.py` uses six classes for CICIDS-2018 and ten for UNSW-NB15. The six-class CICIDS-2018 input also includes `02-28`. Class IDs start at zero. Each class maps to a single candidate token.

| Class ID | Token | CICIDS-2018 | UNSW-NB15 |
|---:|:---:|---|---|
| 0 | `A` | `benign` | `normal` |
| 1 | `B` | `dos` | `generic` |
| 2 | `C` | `brute_force` | `exploits` |
| 3 | `D` | `bot` | `fuzzers` |
| 4 | `E` | `infiltration` | `dos` |
| 5 | `F` | `other` | `reconnaissance` |
| 6 | `G` | — | `analysis` |
| 7 | `H` | — | `backdoor` |
| 8 | `I` | — | `shellcode` |
| 9 | `J` | — | `worms` |

## AIM

### Packet representation and CNN

`amds/packet_aim_runtime.py` constructs packet windows and runs the lightweight CNN. A single window has shape `(1, 3, 10, 1486)` in batch, channel, packet and byte order.

| Key or component | Value | Meaning |
|---|---|---|
| `aim.packet_window_size_P` | `10` | Consecutive packets per window |
| `aim.packet_payload_bytes_L` | `1486` | Payload bytes per packet |
| `aim.channels` | `3` | Channel order is `payload / 255`, `log1p(dt)`, `dir` |
| `aim.dca_hidden_dim` | `8` | Hidden width of the directional channel attention network |
| `PacketAIM.attention` | `Linear(2, 8) → ReLU → Linear(8, 2) → Softmax` | Weights the two traffic directions |
| `PacketAIM.position` | Fixed sinusoidal encoding | Encodes positions within the packet window |
| `aim.cnn_channels` | `[32, 64]` | Output channels of the first and second convolutional blocks |
| `PacketAIM.block` | `1 × 3` and `3 × 1` kernels, `1 × 2` max pooling | Asymmetric convolutions and pooling in each block |
| `aim.early_exit_threshold_tau` | `0.95` | Exit `PacketAIM.forward` when the highest class probability reaches the threshold |

### CNN training

| Parameter | Value | Meaning |
|---|---|---|
| Optimizer | `Adam` | Updates the CNN parameters during training |
| Learning rate | `1e-3` | Initial learning rate for Adam |
| Batch size | `32` | Packet windows per training mini-batch |
| Loss | Class-weighted cross-entropy | Class weights are inversely proportional to class frequencies |
| `aim.label_smoothing_eps` | `0.10` | Label smoothing applied by `smoothed_loss()` |

## DAML

### Training schedule

| Parameter | Value | Meaning |
|---|---|---|
| Outer-loop updates | `1000` | Number of global meta-parameter updates |
| Tasks per update | `2` | Tasks sampled for each outer-loop update |
| Support samples | `5` | Samples per class per task for inner-loop adaptation |
| Query samples | `5` | Samples per class per task for evaluating the adapted model |

Each outer-loop update processes a batch of sampled tasks. An epoch counts a full pass through the training set.

### Inner-loop adaptation

`OnlineDAML.adapt` uses separate learning rates for the CNN backbone and prediction heads.

| Parameter | Value | Meaning |
|---|---|---|
| `daml.inner_steps_online` | `5` | Maximum steps for a drift-triggered online update |
| Offline refinement steps | `3` | Maximum steps during offline refinement |
| `daml.alpha_backbone` | `1e-4` | Learning rate for `block1` and `block2` |
| `alpha_head` | `1e-3` | Learning rate for attention and classification heads |
| `daml.inner_stop_epsilon` | `1e-4` | Stop when the absolute change in consecutive query losses falls below this value |

### Meta-updates and rollback

| Parameter | Value | Meaning |
|---|---|---|
| `daml.implicit_hessian_eta_imp` | `1e-2` | Scale of the Hessian term in the implicit gradient correction |
| `minres_tolerance` | `1e-5` | Configured MINRES tolerance |
| `rtol` | `1e-6` | Relative tolerance listed for `implicit_minres()` |
| `minres_max_iter` | `20` | Maximum MINRES iterations |
| `daml.meta_lr_beta0` | `1e-3` | Initial meta-learning rate |
| `meta_lr_chi_beta` | `1.0` | Sensitivity of the meta-learning rate to validation loss |
| `daml.rollback_deviation_delta_dev` | `0.10` | Trigger rollback when the current loss exceeds the historical mean by more than 10% |
| `checkpoint_buffer_size` | `5` | Number of checkpoints retained |
| `historical_baseline_window` | `10` | Number of preceding updates used to compute the historical mean |

The adaptive meta-learning rate is `beta0 / (1 + chi_beta * L_val)`, where `L_val` is the mean query loss for the current task batch.

## Qwen3-8B inference

### Model and engine

`amds/qwen_predictor.py` uses a frozen Qwen3-8B model with the `Q4_K_M` GGUF checkpoint.

| Parameter | Value |
|---|---|
| Checkpoint file (`gguf_file`) | `Qwen3-8B-Q4_K_M.gguf` |
| File size | Approximately 5.03 GB |
| SHA-256 | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| Inference engine | `llama-cpp-python==0.3.16` |
| `n_gpu_layers` | `-1` for full GPU offload |
| `flash_attn` | `True` |
| `use_mmap` | `True` |
| `n_ctx` | `2048` tokens |
| `n_batch` | `512` tokens per prompt-processing batch |
| `logits_all` | `False` for final-position logits |
| `temperature` | `0.0` |
| System prompt directive | `/no_think` |
| Prefilled block | `<think>\n\n</think>\n` |

### Semantic inputs and outputs

| Input | CICIDS-2018 | UNSW-NB15 |
|---|---:|---:|
| Recent threat distributions | 10 | 10 |
| Classes per distribution | 6 | 10 |
| CVSS matrix shape | `10 × 6` | `10 × 10` |
| Approximate prompt length | 679 tokens | 1,085 tokens |

The `sl_qwen.inference_mode` setting uses first-token logits and reuses the prompt's KV cache within each semantic update.

1. **Threat forecast.** Run `eval(prompt)`. Select the next-token logits for the candidate letters in class order. Apply softmax over these logits to obtain the forecast distribution.
2. **Vulnerability weights.** Append `\nVulnerability weight class:` and run `eval(psi_suffix)` without resetting the KV cache. Use the resulting scores to obtain the semantic calibration vector.
3. **Output validation.** Check that probabilities are finite, lie in the range [0, 1] and sum to one. If validation fails, assign each class a uniform weight of `1 / C` and use the current calibrated distribution as the forecast.

## Executor scheduling

### Semantic calibration and confidence

| Parameter | Value | Meaning |
|---|---|---|
| `sl_qwen.confidence_sensitivity_lambda_u` | `1.0` | Converts validation loss into confidence using `u = exp(-lambda_u * L_val)` |
| `sl_qwen.semantic_calibration_kappa` | `0.5` | Scales semantic calibration by `kappa * (1 - u)` |
| `sl_qwen.predictive_gain_rho` | `0.1` | Sets the predictive reward weight to `rho * (1 - u)` |
| Historical confidence weight | `0.9` | Weight assigned to the preceding confidence estimate |
| Reliability weight | `0.5` | Relative contribution of executor reliability to the new estimate |
| Time decay coefficient | `0.1` | Controls exponential decay with elapsed time |

The final three values correspond to `confidence_params` in the order `xi`, `phi`, `lambda`.

### Q-learning

`WeightQ.choose` in `amds/window_latency_runtime.py` selects the weights assigned to defense capability, executor heterogeneity and historical confidence.

| Parameter | Value | Meaning |
|---|---|---|
| `executor_pool_N` | `10` | Candidate executors |
| Active executor count | `2, 3, 4, 5` | Supported redundancy levels |
| `runtime_benchmark_R` | `5` | Active executors during runtime measurements |
| `scheduling.q_learning.action_step` | `0.1` | Grid spacing for the 66 nonnegative weight triples that sum to one |
| `learning_rate_eta_q` | `0.4` | Q-value update rate |
| `discount_factor_gamma_q` | `0.2` | Discount applied to future rewards |
| `epsilon_start` | `0.10` | Initial exploration probability |
| `epsilon_end` | `0.01` | Final exploration probability |
| `decay_steps` | `1000` | Steps in the linear exploration schedule |

## Runtime benchmark

### Measurement settings

| Setting | Value |
|---|---|
| AMDS entry point | `experiments/run_first_token_eval.py` |
| Baseline entry point | `experiments/run_baselines_full_e2e.py` |
| Random seeds | `42, 43, 44, 45, 46` |
| Independent runs | 5 per dataset |
| Warm-up cycles | 20 per run |
| Measured cycles | 200 per run, 1,000 per dataset |
| Start | Packet window ready for preprocessing |
| End | Selection command written and flushed to the JSONL output |
| GPU synchronization | `torch.cuda.synchronize()` at stage and cycle boundaries |

### Baseline settings

| Component | Configuration |
|---|---|
| Shared feature extractor | `StandardCNN` with channels `3 → 32 → 64` and kernels `1 × 3` and `3 × 1`. Directional attention, positional encoding, DAML and early exit are disabled. |
| Baseline CNN training epochs | `4` offline epochs for `StandardCNN` |
| OADSF | Three-hop attack-graph propagation and GPU dueling DQN. Layer widths `128 → 128 → 64`, replay capacity 512, batch size 32, learning rate `1e-3`, discount 0.95 and soft update coefficient 0.05. |
| ERL | GPU PPO actor–critic with widths `128 → 128`, rollout length 16, three epochs, clipping coefficient 0.20 and learning rate `3e-4`. Includes encryption-layer cost. |
| HCVCS | Evaluate all 252 five-executor subsets using symbiotic diversity and TOPSIS. |
| MDSF | Evaluate all 252 five-executor subsets using MTG inconsistency switching. |
| TTTA, HHAC, MDHR, HTSN | Shared CNN inference, method-specific scheduling and JSONL command publication. |

## Runtime environment

| Component | Value |
|---|---|
| GPU | NVIDIA vGPU, 32 GB, Ada Lovelace (`sm_89`) |
| CUDA | 11.8, `nvcc V11.8.89` |
| Python | `3.10` |
| PyTorch | `2.7.1+cu118` |
| CMake flags | `-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=89` |
| Runtime metadata | `runtime_audit.json` |
