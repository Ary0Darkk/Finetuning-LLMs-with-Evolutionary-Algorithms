import random
from typing import List, Dict, Any
from datasets import load_dataset


def load_math_dataset(
    task: str, split: str = "train", sample_size: int = None
) -> List[Dict[str, Any]]:
    if task == "gsm8k":
        dataset = load_dataset("openai/gsm8k", "main", split=split)
        samples = []
        for item in dataset:
            samples.append(
                {
                    "question": item["question"],
                    "answer": item["answer"].split("####")[0].strip(),
                    "final_answer": item["answer"].split("####")[-1].strip(),
                }
            )
    elif task == "countdown":
        dataset = load_dataset("Chanthorn/Countdown", split=split)
        samples = []
        for item in dataset:
            target = item["target"]
            numbers = item["numbers"]
            question = f"Use the numbers {numbers} to get {target}. Numbers can be used at most once and only +, *, -, // operations allowed."
            samples.append({"question": question, "target": target, "numbers": numbers})
    elif task == "mathqa":
        dataset = load_dataset("MathQA/MATH", split=split)
        samples = []
        for item in dataset:
            samples.append(
                {
                    "problem": item["problem"],
                    "options": item["options"],
                    "answer": item["answer"],
                    "typed_operation": item.get("typed_operation", ""),
                }
            )
    else:
        raise ValueError(f"Unknown task: {task}")

    if sample_size and sample_size < len(samples):
        random.shuffle(samples)
        samples = samples[:sample_size]

    return samples


def format_prompt(sample: Dict[str, Any], task: str) -> str:
    if task == "gsm8k":
        return f"Problem: {sample['question']}\nSolution:"
    elif task == "countdown":
        return f"Problem: {sample['question']}\nSolution:"
    elif task == "mathqa":
        return f"Problem: {sample['problem']}\nOptions: {sample['options']}\nAnswer:"
    return sample.get("problem", sample.get("question", str(sample)))
