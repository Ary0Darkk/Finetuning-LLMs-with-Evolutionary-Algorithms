import re
from typing import Optional, Dict, Any


def extract_answer(response: str, task: str) -> Optional[Any]:
    if task == "gsm8k":
        return extract_gsm8k_answer(response)
    elif task == "countdown":
        return extract_countdown_answer(response)
    elif task == "mathqa":
        return extract_mathqa_answer(response)
    return None


def extract_gsm8k_answer(response: str) -> Optional[int]:
    patterns = [
        r"####\s*(-?[\d,]+)",
        r"The answer is\s*(-?[\d,]+)",
        r"=\s*(-?[\d,]+)",
        r"(-?\d+)\s*$",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, response)
        if matches:
            num_str = matches[-1].replace(",", "")
            try:
                return int(num_str)
            except ValueError:
                continue
    return None


def extract_countdown_answer(response: str) -> Optional[int]:
    patterns = [
        r"=\s*(-?\d+)",
        r"result is\s*(-?\d+)",
        r"equals?\s*(-?\d+)",
        r"(-?\d+)\s*$",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, response)
        if matches:
            try:
                return int(matches[-1])
            except ValueError:
                continue
    return None


def extract_mathqa_answer(response: str) -> Optional[str]:
    match = re.search(r"[a-eA-E]\)", response)
    if match:
        return match.group(0)[0].upper()
    match = re.search(r"\b([a-eA-E])\b", response)
    if match:
        return match.group(1).upper()
    return None


def compute_gsm8k_reward(response: str, golden_answer: str) -> float:
    pred = extract_gsm8k_answer(response)
    if pred is None:
        return 0.0
    try:
        target = int(golden_answer.replace(",", ""))
        return 1.0 if pred == target else 0.0
    except (ValueError, AttributeError):
        return 0.0


def compute_countdown_reward(response: str, target: int, numbers: list) -> float:
    pred = extract_countdown_answer(response)
    if pred is None:
        return -0.1
    if pred == target:
        return 1.0
    penalty = abs(pred - target) / (target + 1e-6)
    return max(-0.5, -penalty)


def compute_mathqa_reward(response: str, golden_answer: str) -> float:
    pred = extract_mathqa_answer(response)
    if pred is None:
        return 0.0
    return 1.0 if pred.upper() == golden_answer.upper() else 0.0


def compute_reward(sample: Dict[str, Any], response: str, task: str) -> float:
    if task == "gsm8k":
        return compute_gsm8k_reward(response, sample.get("final_answer", ""))
    elif task == "countdown":
        return compute_countdown_reward(
            response, sample.get("target", 0), sample.get("numbers", [])
        )
    elif task == "mathqa":
        return compute_mathqa_reward(response, sample.get("answer", ""))
    return 0.0
