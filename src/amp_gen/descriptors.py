from __future__ import annotations

from typing import Dict, Iterable

import numpy as np

from .constants import AROMATIC_AA, HYDROPHOBIC_AA, POSITIVE_AA, VALID_AA_SET

AA_MW = {
    "A": 89.09, "C": 121.15, "D": 133.10, "E": 147.13, "F": 165.19,
    "G": 75.07, "H": 155.16, "I": 131.17, "K": 146.19, "L": 131.17,
    "M": 149.21, "N": 132.12, "P": 115.13, "Q": 146.15, "R": 174.20,
    "S": 105.09, "T": 119.12, "V": 117.15, "W": 204.23, "Y": 181.19,
}

KD_SCALE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Chou-Fasman-like residue propensities used as lightweight structure proxies.
HELIX_PROPENSITY = {
    "A": 1.45, "C": 0.77, "D": 0.98, "E": 1.53, "F": 1.12,
    "G": 0.53, "H": 1.24, "I": 1.00, "K": 1.07, "L": 1.34,
    "M": 1.20, "N": 0.73, "P": 0.59, "Q": 1.17, "R": 0.79,
    "S": 0.79, "T": 0.82, "V": 1.14, "W": 1.14, "Y": 0.61,
}

TURN_PROPENSITY = {
    "A": 0.66, "C": 1.19, "D": 1.46, "E": 0.74, "F": 0.60,
    "G": 1.56, "H": 0.95, "I": 0.47, "K": 1.01, "L": 0.59,
    "M": 0.60, "N": 1.56, "P": 1.52, "Q": 0.98, "R": 0.95,
    "S": 1.43, "T": 0.96, "V": 0.50, "W": 0.96, "Y": 1.14,
}

# TOP-IDP-like simple disorder tendency proxy.
DISORDER_PROPENSITY = {
    "A": 0.06, "C": -0.02, "D": 0.19, "E": 0.18, "F": -0.70,
    "G": 0.17, "H": 0.12, "I": -0.49, "K": 0.59, "L": -0.33,
    "M": -0.25, "N": 0.01, "P": 0.99, "Q": 0.32, "R": 0.18,
    "S": 0.34, "T": 0.06, "V": -0.28, "W": -0.88, "Y": -0.51,
}


def clean_sequence(seq: str) -> str:
    seq = str(seq).strip().upper()
    return "".join(ch for ch in seq if ch in VALID_AA_SET)


def compute_sequence_properties(sequence: str) -> Dict[str, float]:
    seq = clean_sequence(sequence)
    length = len(seq)
    if length == 0:
        raise ValueError("Sequence becomes empty after cleaning.")

    aa = list(seq)
    mw = sum(AA_MW[x] for x in aa)
    net_charge = sum(1 for x in aa if x in "KR") + 0.1 * sum(1 for x in aa if x == "H") - sum(1 for x in aa if x in "DE")
    hydrophobicity = float(np.mean([KD_SCALE[x] for x in aa]))
    aromatic_ratio = sum(1 for x in aa if x in AROMATIC_AA) / length
    kr_ratio = sum(1 for x in aa if x in "KR") / length
    positive_density = sum(1 for x in aa if x in POSITIVE_AA) / length
    hydrophobic_ratio = sum(1 for x in aa if x in HYDROPHOBIC_AA) / length
    amphiphilicity = abs(hydrophobic_ratio - positive_density)
    aggregation_risk = max(0.0, hydrophobic_ratio * 0.7 + aromatic_ratio * 0.3)
    hemolysis_risk = max(0.0, hydrophobic_ratio * 0.6 + max(net_charge, 0.0) / length * 0.4)
    toxicity_risk = max(0.0, aromatic_ratio * 0.5 + aggregation_risk * 0.5)
    helix_propensity = float(np.mean([HELIX_PROPENSITY[x] for x in aa]))
    turn_propensity = float(np.mean([TURN_PROPENSITY[x] for x in aa]))
    disorder_tendency = float(np.mean([DISORDER_PROPENSITY[x] for x in aa]))

    return {
        "length": float(length),
        "molecular_weight": float(mw),
        "net_charge": float(net_charge),
        "hydrophobicity": float(hydrophobicity),
        "aromatic_ratio": float(aromatic_ratio),
        "kr_ratio": float(kr_ratio),
        "positive_density": float(positive_density),
        "hydrophobic_ratio": float(hydrophobic_ratio),
        "amphiphilicity_index": float(amphiphilicity),
        "aggregation_risk": float(aggregation_risk),
        "hemolysis_risk": float(hemolysis_risk),
        "toxicity_risk": float(toxicity_risk),
        "helix_propensity": float(helix_propensity),
        "turn_propensity": float(turn_propensity),
        "disorder_tendency": float(disorder_tendency),
    }


def nearest_similarity(sequence: str, references: Iterable[str]) -> float:
    sequence = clean_sequence(sequence)
    if not sequence:
        return 0.0
    best = 0.0
    for ref in references:
        ref = clean_sequence(ref)
        if not ref:
            continue
        overlap = sum(1 for a, b in zip(sequence, ref) if a == b)
        score = overlap / max(len(sequence), len(ref))
        if score > best:
            best = score
    return float(best)
