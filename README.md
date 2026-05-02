# ES Fine-tuning for LLM Math Reasoning

Evolution Strategies (ES) based LLM Fine-tuning - an alternative to RL for math reasoning tasks.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start (GSM8K Math Reasoning)

```bash
# Single GPU - Using smaller model first
python main.py \
  --model_name Qwen/Qwen2.5-0.5B-Instruct \
  --task gsm8k \
  --population_size 30 \
  --num_iterations 200 \
  --train_samples 1000
```

### Full Training

```bash
python main.py \
  --model_name Qwen/Qwen2.5-3B-Instruct \
  --task gsm8k \
  --population_size 30 \
  --num_iterations 500 \
  --train_samples 5000 \
  --eval_samples 200
```

### Countdown Task

```bash
python main.py \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --task countdown \
  --population_size 30 \
  --num_iterations 300
```

## Hyperparameters

| Flag | Default | Description |
|------|---------|-------------|
| `--population_size` | 30 | Number of perturbations per iteration |
| `--noise_scale` | 0.001 | Noise sigma (σ) |
| `--learning_rate` | 0.0005 | Learning rate (α) |
| `--num_iterations` | 500 | Total iterations |

## Key Features

- **No gradients required**: Only forward passes needed
- **Memory efficient**: Uses layer-by-layer perturbation and restoration
- **Z-score normalization**: Rewards normalized per iteration
- **Greedy decoding**: Deterministic evaluation
- **Population size 30**: Sufficient for billion-parameter models

## How ES Works

1. **Perturb**: Add Gaussian noise ε ~ N(0, σ²) to model parameters
2. **Evaluate**: Run forward pass and compute reward for each perturbation
3. **Normalize**: Z-score normalize rewards (mean=0, std=1)
4. **Update**: θ ← θ + α * Σ(R_n * ε_n)

## Based on Research

- "Evolution Strategies at Scale" (Qiu et al., 2025) - arxiv.org/abs/2509.24372
- "ESSAM" - Sharpness-Aware ES for Math (arxiv.org/abs/2602.01003v1)