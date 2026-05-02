import argparse
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import ESConfig
from dataset import load_math_dataset
from es_trainer import ESTrainer


def parse_args():
    parser = argparse.ArgumentParser(
        description="ES-based LLM Fine-tuning for Math Reasoning"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Model to fine-tune",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="gsm8k",
        choices=["gsm8k", "countdown", "mathqa"],
        help="Task",
    )
    parser.add_argument(
        "--population_size", type=int, default=30, help="Population size"
    )
    parser.add_argument(
        "--noise_scale", type=float, default=0.001, help="Noise scale (sigma)"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=0.0005, help="Learning rate"
    )
    parser.add_argument(
        "--num_iterations", type=int, default=500, help="Number of iterations"
    )
    parser.add_argument(
        "--train_samples", type=int, default=None, help="Number of training samples"
    )
    parser.add_argument(
        "--eval_samples", type=int, default=100, help="Number of eval samples"
    )
    parser.add_argument("--max_length", type=int, default=512, help="Max input length")
    parser.add_argument(
        "--output_dir", type=str, default="./output", help="Output directory"
    )
    parser.add_argument(
        "--save_every", type=int, default=50, help="Save every N iterations"
    )
    parser.add_argument(
        "--eval_every", type=int, default=25, help="Eval every N iterations"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    return parser.parse_args()


def main():
    args = parse_args()

    config = ESConfig(
        model_name=args.model_name,
        task=args.task,
        population_size=args.population_size,
        noise_scale=args.noise_scale,
        learning_rate=args.learning_rate,
        num_iterations=args.num_iterations,
        max_length=args.max_length,
        output_dir=args.output_dir,
        saveEvery=args.save_every,
        evalEvery=args.eval_every,
        seed=args.seed,
    )

    print(f"Loading model: {args.model_name}")
    device = args.device if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    )
    model.to(device)
    model.train()

    print(f"Loading {args.task} dataset...")
    train_samples = load_math_dataset(
        args.task, split="train", sample_size=args.train_samples
    )
    eval_samples = load_math_dataset(
        args.task, split="test", sample_size=args.eval_samples
    )

    print(f"Train samples: {len(train_samples)}, Eval samples: {len(eval_samples)}")

    trainer = ESTrainer(model, tokenizer, config, device=device)

    print("\n" + "=" * 50)
    print("Starting ES Fine-tuning")
    print("=" * 50 + "\n")

    trainer.train(train_samples, args.task, eval_samples)

    final_path = os.path.join(config.output_dir, "final_model")
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\nModel saved to {final_path}")


if __name__ == "__main__":
    main()
