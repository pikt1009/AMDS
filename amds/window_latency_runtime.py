"""Direct window-computation timing on explicitly synthetic reconstruction inputs."""

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import time

import numpy as np
import torch


LABELS = ('benign', 'dos', 'brute_force', 'bot', 'infiltration', 'other')


def synthetic_packet_window(rng, identity):
    lengths = rng.integers(64, 1601, size=10)
    return {'identity': identity,
            'packets': [rng.integers(0, 256, size=int(length), dtype=np.uint8).tobytes() for length in lengths],
            'timestamps': np.cumsum(rng.exponential(0.01, size=10)),
            'directions': rng.integers(0, 2, size=10)}


def synthetic_windows(count, seed, adaptation):
    rng = np.random.default_rng(seed)
    task_rng = np.random.default_rng(seed + 100)
    for index in range(count):
        window = synthetic_packet_window(rng, f'decision-{index}')
        window['logical_index'] = index
        tasks = []
        if adaptation:
            for task_index in range(2):
                task = {'role': 'development'}
                for split in ('support', 'query'):
                    examples = []
                    for label in range(len(LABELS)):
                        for sample in range(5):
                            identity = f'development-{index}-{task_index}-{split}-{label}-{sample}'
                            examples.append((synthetic_packet_window(task_rng, identity), label))
                    task[split] = examples
                tasks.append(task)
        window['tasks'] = tasks
        yield window


class WeightQ:
    def __init__(self, seed=42):
        self.actions = np.asarray([(defense / 10, heterogeneity / 10, (10 - defense - heterogeneity) / 10)
                                   for defense in range(11) for heterogeneity in range(11 - defense)])
        self.table = {}
        self.rng = np.random.default_rng(seed)
        self.decisions = 0
        self.pending = None

    def values(self, state):
        return self.table.setdefault(state, np.zeros(len(self.actions)))

    def choose(self, state):
        values = self.values(state)
        if self.pending is not None:
            previous, action, reward = self.pending
            old = self.values(previous)
            old[action] += 0.4 * (reward + 0.2 * values.max() - old[action])
        epsilon = max(0.01, 0.1 - 0.09 * self.decisions / 1000)
        if self.rng.random() < epsilon:
            action = int(self.rng.integers(len(values)))
        else:
            action = int(self.rng.choice(np.flatnonzero(values == values.max())))
        self.decisions += 1
        return action, self.actions[action]


def executor_values(threat, vulnerabilities, confidence, reliability, age, active):
    defense = -(vulnerabilities @ threat)
    weighted = vulnerabilities * threat[None, :]
    norms = np.linalg.norm(weighted, axis=1)
    denominator = norms[:, None] * norms[None, :]
    similarity = np.divide(weighted @ weighted.T, denominator,
                           out=np.zeros_like(denominator), where=denominator > 0)
    similarity[(norms == 0)[:, None] & (norms == 0)[None, :]] = 1
    similarity = np.clip(similarity, 0, 1)
    heterogeneity = (1 - similarity[:, active]).mean(axis=1) if active else np.zeros(len(norms))
    updated = 0.9 * confidence + 0.1 * (0.5 * reliability + 0.5 * np.exp(-0.1 * age))
    return np.column_stack((defense, heterogeneity, updated))


def checked_guidance(text, current):
    try:
        value = json.loads(text)
        for field in ('psi', 'forecast'):
            entries = value[field]
            if not isinstance(entries, list) or len(entries) != len(current):
                raise ValueError('Wrong output dimension.')
            if any(type(entry) not in (int, float) or not math.isfinite(entry) or not 0 <= entry <= 1 for entry in entries):
                raise ValueError('Invalid output entry.')
        if not math.isclose(sum(value['forecast']), 1, abs_tol=0.001):
            raise ValueError('Forecast must sum to one.')
        forecast = np.asarray(value['forecast'], dtype=float)
        return np.asarray(value['psi'], dtype=float), forecast / forecast.sum(), False
    except (ValueError, TypeError, KeyError, OverflowError):
        return np.full(len(current), 1 / len(current)), current.copy(), True


def rwkv_deadline_inference(adapter, tokens, timeout=5.0):
    started = time.perf_counter()
    generated, expired = [], False
    with torch.inference_mode():
        logits, state = adapter.model.forward(tokens, None)
        torch.cuda.synchronize()
        if time.perf_counter() - started >= timeout:
            return generated, True
        for index in range(adapter.max_new_tokens):
            token = int(logits.argmax().item())
            generated.append(token)
            if time.perf_counter() - started >= timeout:
                expired = True
                break
            if token == 0:
                break
            if index + 1 < adapter.max_new_tokens:
                logits, state = adapter.model.forward([token], state)
                torch.cuda.synchronize()
    return generated, expired


class WindowController:
    def __init__(self, model, llm, device, command_path, adaptation=False, seed=42):
        self.model, self.llm, self.device = model, llm, device
        self.adaptation = adaptation
        self.weights = torch.ones(len(LABELS), device=device)
        self.daml = OnlineDAML(model, self.weights)
        self.q = WeightQ(seed)
        rng = np.random.default_rng(seed + 1)
        self.vulnerabilities = rng.uniform(0, 1, size=(10, len(LABELS)))
        self.vulnerabilities[:, 0] = 0
        self.reliability = rng.uniform(0.8, 1, size=10)
        self.confidence = np.full(10, 0.5)
        self.activated_at = np.zeros(10)
        self.active = []
        self.history = [np.full(len(LABELS), 1 / len(LABELS)).tolist() for _ in range(9)]
        self.events = []
        self.validation_loss = math.log(len(LABELS))
        self.command_path = Path(command_path)
        self.redundancy = 3

    def __call__(self, window, timer):
        with timer.stage('aim_preprocess'):
            inputs = packet_tensor(window, self.device)
        adaptation = None
        if self.adaptation:
            with timer.stage('online_daml'):
                tasks = []
                for raw in window['tasks']:
                    task = {'role': raw['role']}
                    for split in ('support', 'query'):
                        examples = raw[split]
                        task[split] = (torch.cat([packet_tensor(example, self.device) for example, label in examples]),
                                       torch.tensor([label for example, label in examples], device=self.device))
                        task[split + '_ids'] = [example['identity'] for example, label in examples]
                    tasks.append(task)
                adaptation = self.daml.adapt(tasks)
                self.validation_loss = adaptation['query_loss']
        else:
            timer.not_invoked('online_daml', 'No online adaptation in this separately measured policy.')
        with timer.stage('aim_inference'):
            self.model.eval()
            with torch.inference_mode():
                probabilities, exits = self.model(inputs)
                current = probabilities[0].cpu().numpy().astype(float)
            confidence = math.exp(-self.validation_loss)
        with timer.stage('llm_io', 'prompt_and_tokenize'):
            history = (self.history + [current.tolist()])[-10:]
            prompt = ('User: Given ordered classes, threat history, and executor vulnerabilities, return only JSON '
                      'with psi and forecast arrays in class order. Use values in [0,1] and normalize forecast to sum to one. '
                      + json.dumps({'classes': LABELS, 'history': np.round(history, 6).tolist(),
                                    'executor_vulnerabilities': np.round(self.vulnerabilities, 4).tolist()},
                                   separators=(',', ':')) + '\n\nAssistant:')
            tokens = self.llm.encode(prompt)
        with timer.stage('llm_inference', 'joint_semantic_and_forecast'):
            generated, expired = rwkv_deadline_inference(self.llm, tokens)
        with timer.stage('llm_io', 'decode_validate_fallback'):
            text = self.llm.decode(generated)
            semantic, forecast, fallback = checked_guidance('' if expired else text, current)
            calibrated = current * (1 + 0.5 * (1 - confidence) * semantic)
            calibrated /= calibrated.sum()
            if fallback:
                forecast = calibrated.copy()
            clipped_forecast = np.maximum(forecast, 1e-8)
            clipped_current = np.maximum(calibrated, 1e-8)
            clipped_forecast /= clipped_forecast.sum()
            clipped_current /= clipped_current.sum()
            predictive = -float(np.sum(clipped_forecast * np.log(clipped_forecast / clipped_current)))
        with timer.stage('q_learning', 'previous_transition_and_current_action'):
            state = (int(np.argmax(current)), self.redundancy, min(9, int(confidence * 10)))
            action, weights = self.q.choose(state)
        with timer.stage('executor_scoring'):
            logical_time = float(window['logical_index'])
            values = executor_values(current, self.vulnerabilities, self.confidence, self.reliability,
                                     logical_time - self.activated_at, self.active)
            scores = values @ weights
            previous = list(self.active)
            if not previous:
                selected = sorted(range(10), key=lambda index: (-scores[index], index))[:self.redundancy]
            else:
                entrant = min((index for index in range(10) if index not in previous),
                              key=lambda index: (-scores[index], index))
                victim = min(previous, key=lambda index: (scores[index], index))
                selected = [index for index in previous if index != victim] + [entrant]
            before = values[previous].mean(axis=0) if previous else np.zeros(3)
            after = values[selected].mean(axis=0)
            self.confidence = values[:, 2].copy()
            self.active = selected
            for index in set(selected) - set(previous):
                self.activated_at[index] = logical_time
        with timer.stage('q_learning', 'current_reward'):
            reward = float(weights @ (after - before) + 0.1 * (1 - confidence) * predictive)
            self.q.pending = (state, action, reward)
        self.history = history
        self.events.append({'logical_index': window['logical_index'], 'fallback': fallback,
                            'timeout': expired, 'input_tokens': len(tokens), 'generated_tokens': len(generated),
                            'output_text': text, 'early_exits': exits, 'selected': selected,
                            'reward': reward, 'adaptation': adaptation})
        command = json.dumps({'window': window['identity'], 'activate': selected}, separators=(',', ':')) + '\n'
        with self.command_path.open('a', encoding='utf-8') as handle:
            handle.write(command)
            handle.flush()
        return selected


def run_window_scenario(llm, output, adaptation, warmup=20, repeats=100, seed=42, device='cuda', source_hashes=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    model = PacketAIM(len(LABELS)).to(device).eval()
    controller = WindowController(model, llm, device, output / 'commands.jsonl', adaptation, seed)
    initial_digest = hashlib.sha256(b''.join(parameter.detach().cpu().numpy().tobytes()
                                           for parameter in model.parameters())).hexdigest()
    metadata = {
        'boundary': 'Ready raw packet window to flushed local command-file publication; no actual executor switch.',
        'synchronization': 'torch.cuda.synchronize on the single participating CUDA device at all stage/cycle boundaries.',
        'identity': 'RECONSTRUCTED_CONTROLLER_SYNTHETIC_DATA_ALTERNATIVE_LLM',
        'source_sha256': source_hashes or {},
        'aim_checkpoint': 'Random initialization; no trained packet-AIM checkpoint is claimed.',
        'aim_initial_parameters_sha256': initial_digest,
        'labels': LABELS, 'seed': seed, 'batch_size': 1, 'redundancy': 3, 'executors': 10,
        'torch': torch.__version__, 'numpy': np.__version__, 'gpu': torch.cuda.get_device_name(),
        'llm': llm.manifest,
        'synthetic_data': 'Independent uniform random packet bytes; exponential intervals; random binary directions; balanced artificial development labels; uniform random vulnerability and reliability values. No real accuracy/attack evaluation.',
        'development_tasks_per_adaptation': 2, 'support_per_class': 5, 'query_per_class': 5,
        'inner_steps_max': 5, 'online_global_iterations_per_window': 1 if adaptation else 0,
        'adaptation_policy': 'Every window' if adaptation else 'Never',
        'confidence_without_adaptation': 'Fixed log(C) loss prior, not a measured validation loss.',
        'data_preparation': 'Raw synthetic data generation is outside ready-window timing; packet/tensor processing and development tensor conversion are inside the appropriate stages.',
        'timeout': '5s cooperative deadline after prefill and token forwards; an in-flight GPU operation cannot be preempted and may overshoot. No retry.',
        'publication': 'Actual append/flush/close to a local JSONL command sink; no gateway, network, fsync or physical actuation.',
        'choices': {
            'direction_pooling': 'Mean over all three channels/bytes of packets in each direction; missing direction gets zero.',
            'convolutions': 'Sequential 1x3 then 3x1 per block; equal average loss over both heads.',
            'position': 'Sin/cos across byte feature dimension indexed by packet position, broadcast to three channels.',
            'similarity': 'Cosine, max_sim=1; both zero vectors have similarity one; one zero has similarity zero; include self in active-set average.',
            'initial_heterogeneity': 'Zero with empty active set; initial top-R, deterministic ID tie-breaking.',
            'replacement': 'Activate highest-scoring inactive executor; replace lowest-scoring active executor each subsequent window.',
            'historical_confidence': 'xi=.9, phi=.5, lambda=.1; synthetic age in seconds since last activation, one-second logical intervals.',
            'reward_deltas': 'Selected-set mean minus previous-set mean under the same current scores; initial previous mean zero; not measured service feedback.',
            'q_transition': 'Update previous stored transition using current state; final transition remains pending without an observed successor.',
            'q_exploration': 'Linear decay .1 to .01 over 1000 decisions; uniform random tie-break for Q actions.',
            'rollback': 'Five-entry candidate buffer labeled by adapted query loss; ten-step arithmetic historical baseline; initial snapshot retained until eviction.',
            'warmup': 'Warm-up advances controller/Q/DAML state; measured cycles continue on distinct windows with fresh initial controller per scenario.',
        },
    }
    started = time.perf_counter()
    try:
        summary = benchmark_controller(controller, synthetic_windows(warmup + repeats, seed, adaptation),
                                       torch.cuda.synchronize, output / 'timing', metadata, warmup, repeats)
    finally:
        (output / 'cycle_outcomes.json').write_text(json.dumps(controller.events, indent=2), encoding='utf-8')
    totals = next(row for row in summary if row['component'] == 'controller_total')
    timed_events = controller.events[warmup:]
    result = dict(totals, scenario='online_daml' if adaptation else 'no_online_daml',
                  fallback_cycles=sum(event['fallback'] for event in timed_events),
                  timeout_cycles=sum(event['timeout'] for event in timed_events),
                  adaptation_cycles=sum(event['adaptation'] is not None for event in timed_events),
                  wall_seconds=time.perf_counter() - started)
    (output / 'window_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result
