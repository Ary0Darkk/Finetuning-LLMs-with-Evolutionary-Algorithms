import os
import json
import torch
import numpy as np
from typing import List, Dict, Optional
from tqdm import tqdm
import random

from config import ESConfig
from dataset import load_math_dataset, format_prompt
from reward import compute_reward
from es_core import set_seed, normalize_rewards, ParameterPerturber, count_parameters


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ESTrainer:
    def __init__(self, model, tokenizer, config: ESConfig, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device

        self.population_size = config.population_size
        self.noise_scale = config.noise_scale
        self.learning_rate = config.learning_rate
        self.num_iterations = config.num_iterations

        self.perturber = ParameterPerturber(model, config.noise_scale)

        self.output_dir = config.output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.iteration = 0
        self.best_reward = float("-inf")
        self.history: List[Dict] = []

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if response.startswith(prompt):
            response = response[len(prompt) :]
        return response.strip()

    def evaluate_sample(self, sample: Dict, task: str, num_samples: int = 1) -> float:
        prompt = format_prompt(sample, task)
        responses = []

        for _ in range(num_samples):
            response = self.generate(prompt)
            responses.append(response)

        rewards = [compute_reward(sample, resp, task) for resp in responses]
        return float(np.mean(rewards))

    def evaluate_population(
        self, samples: List[Dict], task: str, indices: List[int], seed: int
    ) -> List[float]:
        """Evaluate all population members on a batch of samples."""
        rewards = []

        set_all_seeds(seed)

        for i, idx in enumerate(indices):
            sample = samples[idx % len(samples)]
            prompt = format_prompt(sample, task)

            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.max_length,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id
                    or self.tokenizer.eos_token_id,
                )

            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            if response.startswith(prompt):
                response = response[len(prompt) :]

            reward = compute_reward(sample, response.strip(), task)
            rewards.append(reward)

        return rewards

    def compute_update(
        self, perturbation_seeds: List[int], rewards: List[float]
    ) -> torch.Tensor:
        """Compute ES parameter update from perturbations and rewards."""
        normalized_rewards = normalize_rewards(rewards)

        all_perturbations = []

        for seed in perturbation_seeds:
            set_all_seeds(seed)

            perturbation = {}
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.numel() > 0:
                    noise = torch.randn_like(param) * self.noise_scale
                    perturbation[name] = noise

            flat_pert = torch.cat([p.flatten() for p in perturbation.values()])
            all_perturbations.append(flat_pert)

        update = torch.zeros_like(all_perturbations[0])
        for eps, R in zip(all_perturbations, normalized_rewards):
            update.add_(eps * R)

        return update

    def step(self, samples: List[Dict], task: str) -> Dict:
        """Single ES iteration: perturb, evaluate, update."""
        self.iteration += 1

        sample_indices = random.choices(range(len(samples)), k=self.population_size)

        perturbation_seeds = [
            random.randint(0, 2**31 - 1) for _ in range(self.population_size)
        ]

        rewards = self.evaluate_population(
            samples, task, sample_indices, perturbation_seeds[0]
        )

        rewards_before = np.mean(rewards)

        if rewards_before > self.best_reward:
            self.best_reward = rewards_before

        normalized_rewards = normalize_rewards(rewards)

        all_perturbations = []

        for seed in perturbation_seeds:
            set_all_seeds(seed)

            all_layer_noise = []
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.numel() > 0:
                    noise = torch.randn_like(param) * self.noise_scale
                    all_layer_noise.append(noise.flatten())

            flat_pert = torch.cat(all_layer_noise)
            all_perturbations.append(flat_pert)

        update = torch.zeros_like(all_perturbations[0])
        for eps, R in zip(all_perturbations, normalized_rewards):
            update.add_(eps * R)

        update.mul_(self.learning_rate)

        self._apply_update(update)

        return {
            "iteration": self.iteration,
            "mean_reward": rewards_before,
            "best_reward": self.best_reward,
            "update_norm": update.norm().item(),
        }

    def _apply_update(self, update: torch.Tensor):
        """Apply computed update to model parameters."""
        idx = 0
        for param in self.model.parameters():
            if param.requires_grad and param.numel() > 0:
                numel = param.numel()
                param.data.add_(update[idx : idx + numel].view_as(param))
                idx += 1

    def train(
        self,
        train_samples: List[Dict],
        task: str,
        eval_samples: Optional[List[Dict]] = None,
    ):
        """Main training loop."""
        print(f"Starting ES training for {self.num_iterations} iterations")
        print(f"Model parameters: {count_parameters(self.model):,}")
        print(f"Population size: {self.population_size}")
        print(f"Noise scale: {self.noise_scale}, Learning rate: {self.learning_rate}")

        for i in tqdm(range(self.num_iterations), desc="Training"):
            stats = self.step(train_samples, task)
            self.history.append(stats)

            if (i + 1) % self.config.evalEvery == 0 and eval_samples:
                eval_reward = self.evaluate(eval_samples, task)
                stats["eval_reward"] = eval_reward
                print(
                    f"\nIteration {i + 1}: Train={stats['mean_reward']:.4f}, Eval={eval_reward:.4f}"
                )

            if (i + 1) % self.config.saveEvery == 0:
                self.save_checkpoint(i + 1)

        print(f"\nTraining complete. Best reward: {self.best_reward:.4f}")

    def evaluate(self, samples: List[Dict], task: str, max_samples: int = 100) -> float:
        """Evaluate model on a sample set."""
        self.model.eval()

        rewards = []
        for sample in tqdm(samples[:max_samples], desc="Evaluating", leave=False):
            reward = self.evaluate_sample(sample, task)
            rewards.append(reward)

        self.model.train()
        return float(np.mean(rewards))

    def save_checkpoint(self, iteration: int):
        """Save model checkpoint."""
        path = os.path.join(self.output_dir, f"checkpoint-{iteration}.pt")
        torch.save(
            {
                "iteration": iteration,
                "model_state": self.model.state_dict(),
                "config": self.config.__dict__,
                "history": self.history,
            },
            path,
        )

        history_path = os.path.join(self.output_dir, "history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.iteration = checkpoint["iteration"]
        self.history = checkpoint.get("history", [])
