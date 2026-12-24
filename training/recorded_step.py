"""Launch the many small GPU operations of a training step together.

The fusion network is small. One training step has about 2,100 GPU operations that need 12 ms, but
Python needs 100 ms to launch them one after the other. ``RecordedStep`` records a step as a CUDA
graph and launches it with one call. The operations, their order and the random numbers of the
dropout stay the same.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable

import torch


class RecordedStep:
    """Stands in for ``step(batch)``, which returns a dict of tensors and leaves gradients in .grad of ``parameters``.

    Every shape of a batch gets its own record, at most ``limit`` of them; further shapes take the
    ordinary way. All values that change between the steps have to be tensors of the batch, because a
    record repeats the numbers that Python knew when it was made. The returned tensors and the
    gradients are overwritten by the next step.
    """

    def __init__(self, step: Callable[[dict], dict], parameters: list[torch.nn.Parameter], limit: int = 8) -> None:
        self.step, self.parameters, self.limit = step, parameters, limit
        self.records: dict[tuple, tuple] = {}
        self.memory = None

    def __call__(self, batch: dict) -> dict:
        key = (tuple(batch["oct"].shape), tuple(batch["shown"].flatten().tolist()))
        if key not in self.records:
            if len(self.records) == self.limit:
                return self.step(batch)
            self.records[key] = self._record(batch)
        graph, inputs, logs, gradients = self.records[key]
        torch._foreach_copy_(list(inputs.values()), [batch[name] for name in inputs])
        graph.replay()
        for p, gradient in zip(self.parameters, gradients):
            p.grad = gradient
        return logs

    def _record(self, batch: dict) -> tuple:
        random_state = torch.cuda.get_rng_state()
        self.step(batch)  # an ordinary step first, because it fills the caches with constants from the CPU
        for p in self.parameters:
            p.grad = None  # so that the record gets gradients of its own
        inputs = {name: x.clone() for name, x in batch.items() if x.is_cuda}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.memory):
            logs = self.step(batch | inputs)
        self.memory = graph.pool()
        torch.cuda.set_rng_state(random_state)  # these two steps do not count
        return graph, inputs, logs, [p.grad for p in self.parameters]


class Backlog:
    """Lets the GPU fall at most ``steps`` steps behind Python, because a waiting step keeps its images in memory."""

    def __init__(self, device: torch.device, steps: int = 2) -> None:
        self.on_gpu, self.steps, self.events = device.type == "cuda", steps, deque()

    def wait(self) -> None:
        """Call it at the end of every step."""
        if self.on_gpu:
            self.events.append(torch.cuda.Event(blocking=True))
            self.events[-1].record()
            if len(self.events) > self.steps:
                self.events.popleft().synchronize()
