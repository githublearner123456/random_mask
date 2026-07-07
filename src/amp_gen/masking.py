from __future__ import annotations

import random
from typing import Iterable, List, Optional


def build_random_mask_positions(seq_len: int, ratio_min: float, ratio_max: float) -> List[int]:
    if seq_len <= 0:
        return []
    ratio = random.uniform(ratio_min, ratio_max)
    count = max(1, int(round(seq_len * ratio)))
    count = min(count, seq_len)
    return sorted(random.sample(range(seq_len), count))


def sample_mask_positions(sequence: str, strategy: str, ratio_min: float, ratio_max: float) -> List[int]:
    if strategy == "random":
        return build_random_mask_positions(len(sequence), ratio_min, ratio_max)
    raise ValueError("This project is configured for random mask only. Set mask_strategies to ['random'].")


def apply_mask(
    sequence: str,
    mask_token: str,
    positions: Optional[Iterable[int]] = None,
    ratio_min: float = 0.15,
    ratio_max: float = 0.40,
    strategy: str = "random",
) -> tuple[str, list[int]]:
    chars = list(sequence)
    mask_positions = list(positions) if positions is not None else sample_mask_positions(sequence, strategy, ratio_min, ratio_max)
    for idx in mask_positions:
        if 0 <= idx < len(chars):
            chars[idx] = mask_token
    return " ".join(chars), mask_positions
