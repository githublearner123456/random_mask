from __future__ import annotations

from typing import Iterable, List, Sequence


def token_accuracy(preds: List[str], targets: List[str]) -> float:
    total = 0
    correct = 0
    for pred, target in zip(preds, targets):
        max_len = max(len(pred), len(target))
        for idx in range(max_len):
            total += 1
            p = pred[idx] if idx < len(pred) else None
            t = target[idx] if idx < len(target) else None
            if p == t:
                correct += 1
    return correct / total if total else 0.0


def full_sequence_recovery(preds: List[str], targets: List[str]) -> float:
    if not preds:
        return 0.0
    return sum(int(p == t) for p, t in zip(preds, targets)) / len(preds)


def edit_distance(a: str, b: str) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        dp[i][0] = i
    for j in range(len(b) + 1):
        dp[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1]


def masked_token_accuracy(preds: Sequence[str], targets: Sequence[str], mask_positions: Sequence[Sequence[int]]) -> float:
    total = 0
    correct = 0
    for pred, target, positions in zip(preds, targets, mask_positions):
        for pos in positions:
            total += 1
            p = pred[pos] if pos < len(pred) else None
            t = target[pos] if pos < len(target) else None
            if p == t:
                correct += 1
    return correct / total if total else 0.0


def mean_edit_distance(preds: Sequence[str], targets: Sequence[str]) -> float:
    if not preds:
        return 0.0
    return sum(edit_distance(p, t) for p, t in zip(preds, targets)) / len(preds)


def mean_normalized_edit_similarity(preds: Sequence[str], targets: Sequence[str]) -> float:
    if not preds:
        return 0.0
    scores = []
    for pred, target in zip(preds, targets):
        denom = max(len(pred), len(target), 1)
        scores.append(1.0 - edit_distance(pred, target) / denom)
    return sum(scores) / len(scores)
