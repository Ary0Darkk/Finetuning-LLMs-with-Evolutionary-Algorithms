import torch
import numpy as np
from typing import List, Optional
import torch.nn as nn


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_rewards(rewards: List[float]) -> List[float]:
    if len(rewards) == 0:
        return rewards
    mean = np.mean(rewards)
    std = np.std(rewards) + 1e-8
    return [(r - mean) / std for r in rewards]


def compute_es_update(
    perturbations: List[torch.Tensor], normalized_rewards: List[float]
) -> torch.Tensor:
    if len(perturbations) != len(normalized_rewards):
        raise ValueError("Must have same number of perturbations and rewards")

    updates = []
    for eps, R in zip(perturbations, normalized_rewards):
        updates.append(R * eps)

    if len(updates) == 0:
        raise ValueError("No updates to compute")

    total_update = torch.stack(updates).sum(dim=0)
    return total_update


class ParameterPerturber:
    """Handles in-place perturbation and restoration of model parameters."""

    def __init__(self, model: nn.Module, noise_scale: float = 0.001):
        self.model = model
        self.noise_scale = noise_scale
        self.original_params: List[torch.Tensor] = []
        self.noise_tensors: List[torch.Tensor] = []
        self.seeds: List[int] = []

    def perturb(self, seed: int) -> torch.Tensor:
        """Perturb model parameters in-place using seeded random noise."""
        torch.manual_seed(seed)
        self.original_params.clear()
        self.noise_tensors.clear()
        self.seeds.clear()

        total_noise = None

        for name, param in self.model.named_parameters():
            if param.requires_grad and param.numel() > 0:
                self.original_params.append(param.data.clone())

                seed = np.random.randint(0, 2**31 - 1)
                self.seeds.append(seed)
                torch.manual_seed(seed)

                noise = torch.randn_like(param) * self.noise_scale
                self.noise_tensors.append(noise)

                param.data.add_(noise)

                if total_noise is None:
                    total_noise = noise.clone()
                else:
                    total_noise = total_noise + noise

        return total_noise

    def restore(self) -> Optional[List[torch.Tensor]]:
        """Restore original parameters after evaluation."""
        for (name, param), orig_data in zip(
            self.model.named_parameters(), self.original_params
        ):
            if param.requires_grad and param.numel() > 0:
                param.data.copy_(orig_data)

        self.original_params.clear()
        self.noise_tensors.clear()
        self.seeds.clear()

        return None

    def get_stored_noise(self) -> List[torch.Tensor]:
        """Return stored noise tensors for update computation."""
        return self.noise_tensors.copy()


def get_model_parameters(model: nn.Module) -> List[torch.Tensor]:
    """Get all trainable parameters as a flat list."""
    params = []
    for param in model.parameters():
        if param.requires_grad and param.numel() > 0:
            params.append(param)
    return params


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def apply_update(model: nn.Module, update: torch.Tensor, learning_rate: float) -> None:
    """Apply computed update to model parameters."""
    idx = 0
    for param in model.parameters():
        if param.requires_grad and param.numel() > 0:
            numel = param.numel()
            param.data.add_(update[idx : idx + numel].view_as(param) * learning_rate)
            idx += numel
