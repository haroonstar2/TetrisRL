"""Preallocated tensor replay memory for the Tetris DQN."""

from __future__ import annotations

import torch


class ReplayBuffer:
    def __init__(self, capacity: int, state_features: int = 254, num_actions: int = 40):
        self.capacity = capacity
        self.state_features = state_features
        self.num_actions = num_actions
        self.position = 0
        self.size = 0

        self.states = torch.empty((capacity, state_features), dtype=torch.uint8)
        self.next_states = torch.empty_like(self.states)
        self.rewards = torch.empty(capacity, dtype=torch.float32)
        self.actions = torch.empty(capacity, dtype=torch.long)
        self.dones = torch.empty(capacity, dtype=torch.bool)
        self.next_legal_masks = torch.empty(
            (capacity, num_actions), dtype=torch.bool
        )

    def push(self, transition: tuple) -> None:
        if len(transition) != 6:
            raise ValueError(
                "Replay transitions must be "
                "(state, next_state, reward, action, done, next_legal_mask)"
            )

        state, next_state, reward, action, done, next_legal_mask = transition
        index = self.position
        self.states[index].copy_(torch.as_tensor(state, dtype=torch.uint8))
        self.next_states[index].copy_(torch.as_tensor(next_state, dtype=torch.uint8))
        self.rewards[index] = float(reward)
        self.actions[index] = int(action)
        self.dones[index] = bool(done)
        self.next_legal_masks[index].copy_(
            torch.as_tensor(next_legal_mask, dtype=torch.bool)
        )

        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, ...]:
        if batch_size > self.size:
            raise ValueError("Cannot sample more transitions than the buffer contains")

        # Sampling with replacement is standard for experience replay and lets
        # tensor indexing replace Python's random.sample/deepcopy path.
        indices = torch.randint(self.size, (batch_size,))
        return (
            self.states[indices].to(device=device, dtype=torch.float32),
            self.next_states[indices].to(device=device, dtype=torch.float32),
            self.rewards[indices].to(device),
            self.actions[indices].to(device),
            self.dones[indices].to(device),
            self.next_legal_masks[indices].to(device),
        )

    def __len__(self) -> int:
        return self.size
