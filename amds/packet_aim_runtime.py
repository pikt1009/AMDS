"""Manuscript-based packet AIM/DAML reconstruction, not recovered training weights."""

from collections import deque
from copy import deepcopy
import math

import numpy as np
from scipy.sparse.linalg import LinearOperator, minres
import torch
from torch import nn
from torch.nn import functional as functional


def packet_tensor(window, device):
    packets = window['packets']
    timestamps = np.asarray(window['timestamps'], dtype=np.float64)
    directions = np.asarray(window['directions'], dtype=np.int64)
    if len(packets) != 10 or timestamps.shape != (10,) or directions.shape != (10,):
        raise ValueError('Exactly ten ordered packets, timestamps and directions are required.')
    if not np.isfinite(timestamps).all() or (np.diff(timestamps) < 0).any():
        raise ValueError('Packet timestamps must be finite and nondecreasing.')
    if not np.isin(directions, (0, 1)).all():
        raise ValueError('Direction must be 0 or 1.')
    values = np.zeros((3, 10, 1486), dtype=np.float32)
    for index, packet in enumerate(packets):
        payload = np.frombuffer(packet, dtype=np.uint8)[:1486]
        values[0, index, :len(payload)] = payload / 255.0
    values[1] = np.log1p(np.diff(timestamps, prepend=timestamps[0]))[:, None]
    values[2] = directions[:, None]
    return torch.from_numpy(values).unsqueeze(0).to(device)


class PacketAIM(nn.Module):
    def __init__(self, classes=6, threshold=0.95):
        super().__init__()
        self.classes = classes
        self.threshold = threshold
        self.attention = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
        self.block1 = self.block(3, 32)
        self.block2 = self.block(32, 64)
        self.early_head = nn.Linear(32, classes)
        self.final_head = nn.Linear(64, classes)
        positions = torch.arange(10, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, 1486, 2) * (-math.log(10000.0) / 1486))
        encoding = torch.zeros(10, 1486)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        encoding[:, 1::2] = torch.cos(positions * frequencies)
        self.register_buffer('position', encoding[None, None])

    @staticmethod
    def block(inputs, outputs):
        return nn.Sequential(
            nn.Conv2d(inputs, outputs, (1, 3), padding=(0, 1)), nn.ReLU(),
            nn.Conv2d(outputs, outputs, (3, 1), padding=(1, 0)), nn.ReLU(),
            nn.MaxPool2d((1, 2)),
        )

    def features(self, tensor):
        directions = tensor[:, 2, :, 0].long()
        summaries = []
        for direction in (0, 1):
            mask = (directions == direction).to(tensor.dtype)[:, None, :, None]
            numerator = (tensor * mask).sum(dim=(1, 2, 3))
            denominator = mask.sum(dim=(1, 2, 3)).clamp_min(1) * tensor.shape[1] * tensor.shape[3]
            summaries.append(numerator / denominator)
        attention = self.attention(torch.stack(summaries, dim=1)).softmax(dim=1)
        gain = 1 + attention.gather(1, directions)
        return tensor * gain[:, None, :, None] + self.position

    def forward(self, tensor, both_heads=False):
        first = self.block1(self.features(tensor))
        early = self.early_head(first.mean(dim=(2, 3)))
        if both_heads:
            second = self.block2(first)
            return early, self.final_head(second.mean(dim=(2, 3)))
        probabilities = early.softmax(dim=1)
        needs_final = probabilities.amax(dim=1) < self.threshold
        if needs_final.any():
            second = self.block2(first[needs_final])
            probabilities = probabilities.clone()
            probabilities[needs_final] = self.final_head(second.mean(dim=(2, 3))).softmax(dim=1)
        return probabilities, int((~needs_final).sum().item())


def smoothed_loss(logits, labels, weights, smoothing=0.1):
    classes = logits.shape[-1]
    if classes < 2 or not 0 <= smoothing < 1:
        raise ValueError('At least two classes and smoothing in [0,1) are required.')
    targets = torch.full_like(logits, smoothing / (classes - 1))
    targets.scatter_(1, labels[:, None], 1 - smoothing)
    return -(targets * weights * functional.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def aim_loss(model, inputs, labels, weights):
    early, final = model(inputs, both_heads=True)
    return (smoothed_loss(early, labels, weights) + smoothed_loss(final, labels, weights)) / 2


def implicit_minres(operator, rhs, tolerance=1e-5, maximum=20):
    iterations = []
    linear = LinearOperator((len(rhs), len(rhs)), matvec=operator, dtype=np.float64)
    solution, status = minres(linear, rhs, rtol=tolerance * 0.1, maxiter=maximum,
                              callback=lambda value: iterations.append(1))
    residual = np.linalg.norm(operator(solution) - rhs) / max(np.linalg.norm(rhs), 1e-12)
    if status != 0 or not np.isfinite(residual) or residual > tolerance:
        raise RuntimeError(f'MINRES failed: status={status}, relative_residual={residual}.')
    return solution, {'iterations': len(iterations), 'relative_residual': float(residual)}


class OnlineDAML:
    def __init__(self, model, weights, inner_steps=5):
        self.model = model
        self.weights = weights
        self.inner_steps = inner_steps
        self.history = deque(maxlen=10)
        self.checkpoints = deque(maxlen=5)
        self.steps = 0

    def adapt(self, tasks):
        if not tasks:
            raise ValueError('Online adaptation requires labeled development tasks.')
        for task in tasks:
            if task.get('role') != 'development':
                raise ValueError('Only development support/query data may control adaptation.')
            if set(task['support_ids']) & set(task['query_ids']):
                raise ValueError('Support and query identities must be disjoint.')
        global_gradients, query_losses, diagnostics = [], [], []
        for task in tasks:
            local = deepcopy(self.model).train()
            previous = None
            support, support_labels = task['support']
            query, query_labels = task['query']
            for inner in range(self.inner_steps):
                parameters = tuple(local.parameters())
                gradients = torch.autograd.grad(aim_loss(local, support, support_labels, self.weights), parameters)
                with torch.no_grad():
                    for (name, parameter), gradient in zip(local.named_parameters(), gradients):
                        rate = 1e-4 if name.startswith(('block1.', 'block2.')) else 1e-3
                        parameter.add_(gradient, alpha=-rate)
                    current = float(aim_loss(local, query, query_labels, self.weights).item())
                if previous is not None and abs(previous - current) < 1e-4:
                    break
                previous = current
            parameters = tuple(local.parameters())
            query_gradient = torch.autograd.grad(aim_loss(local, query, query_labels, self.weights), parameters)
            rhs = torch.cat([gradient.reshape(-1) for gradient in query_gradient]).detach().double().cpu().numpy()
            support_gradient = torch.autograd.grad(
                aim_loss(local, support, support_labels, self.weights), parameters, create_graph=True)
            lengths = [parameter.numel() for parameter in parameters]

            def operator(vector):
                parts = torch.as_tensor(vector, device=parameters[0].device, dtype=parameters[0].dtype).split(lengths)
                product = sum((gradient * part.reshape_as(parameter)).sum()
                              for gradient, part, parameter in zip(support_gradient, parts, parameters))
                hessian = torch.autograd.grad(product, parameters, retain_graph=True)
                result = torch.cat([part.reshape(-1) for part in hessian]).detach().double().cpu().numpy()
                return vector + 1e-2 * result

            corrected, info = implicit_minres(operator, rhs)
            global_gradients.append(corrected)
            query_losses.append(current)
            diagnostics.append(dict(info, inner_steps=inner + 1))
            del support_gradient, local, parameters, query_gradient
        average = float(np.mean(query_losses))
        baseline = float(np.mean(self.history)) if self.history else average
        if not self.checkpoints:
            self.checkpoints.append((average, deepcopy(self.model.state_dict())))
        rate = 1e-3 / (1 + average)
        average_gradient = np.mean(global_gradients, axis=0)
        offset = 0
        with torch.no_grad():
            for parameter in self.model.parameters():
                length = parameter.numel()
                gradient = torch.as_tensor(average_gradient[offset:offset + length],
                                           device=parameter.device, dtype=parameter.dtype).reshape_as(parameter)
                parameter.add_(gradient, alpha=-rate)
                offset += length
        self.checkpoints.append((average, deepcopy(self.model.state_dict())))
        rollback = average > 1.1 * baseline
        if rollback:
            self.model.load_state_dict(min(self.checkpoints, key=lambda entry: entry[0])[1])
        self.history.append(average)
        self.steps += 1
        self.model.eval()
        return {'query_loss': average, 'meta_rate': rate, 'rollback': rollback,
                'global_updates': self.steps, 'tasks': diagnostics}
