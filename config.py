from dataclasses import dataclass
from typing import Optional


@dataclass
class ESConfig:
    population_size: int = 30
    noise_scale: float = 0.001
    learning_rate: float = 0.0005
    num_iterations: int = 500
    num_workers: int = 1
    seed: Optional[int] = 42

    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    task: str = "gsm8k"
    max_length: int = 512
    batch_size: int = 1

    output_dir: str = "./output"
    saveEvery: int = 50
    evalEvery: int = 25
