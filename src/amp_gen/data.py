from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from .descriptors import clean_sequence
from .masking import apply_mask
from .tokenization import PeptideTokenizer


def _load_split(path: str, min_length: int, max_length: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["SEQUENCE"] = df["SEQUENCE"].map(clean_sequence)
    df = df[df["SEQUENCE"].str.len().between(min_length, max_length)].reset_index(drop=True)
    return df


def load_dataset_splits(config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    min_length = config["data"]["min_length"]
    max_length = config["data"]["max_length"]
    train_df = _load_split(config["paths"]["train_csv"], min_length, max_length)
    val_df = _load_split(config["paths"]["val_csv"], min_length, max_length)
    test_df = _load_split(config["paths"]["test_csv"], min_length, max_length)
    return train_df, val_df, test_df


def fit_descriptor_normalizer(train_df: pd.DataFrame, descriptor_columns: List[str]) -> Dict[str, List[float]]:
    means = train_df[descriptor_columns].mean().astype("float32")
    stds = train_df[descriptor_columns].std(ddof=0).replace(0, 1.0).fillna(1.0).astype("float32")
    return {
        "columns": descriptor_columns,
        "mean": means.tolist(),
        "std": stds.tolist(),
    }


def normalize_descriptor_frame(frame: pd.DataFrame, normalizer: Dict[str, List[float]]) -> pd.DataFrame:
    columns = normalizer["columns"]
    means = pd.Series(normalizer["mean"], index=columns, dtype="float32")
    stds = pd.Series(normalizer["std"], index=columns, dtype="float32")
    normed = frame.copy()
    normed[columns] = (normed[columns].astype("float32") - means) / stds
    return normed


class AmpSequenceDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        descriptor_columns: List[str],
        tokenizer: PeptideTokenizer,
        ratio_min: float,
        ratio_max: float,
        mask_strategies: List[str],
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.descriptor_columns = descriptor_columns
        self.tokenizer = tokenizer
        self.ratio_min = ratio_min
        self.ratio_max = ratio_max
        self.mask_strategies = mask_strategies

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.frame.iloc[idx]
        sequence = clean_sequence(row["SEQUENCE"])
        mask_strategy = self.mask_strategies[idx % len(self.mask_strategies)] if len(self.mask_strategies) == 1 else self.mask_strategies[torch.randint(len(self.mask_strategies), (1,)).item()]
        masked_sequence, positions = apply_mask(
            sequence,
            mask_token="[MASK]",
            positions=None,
            ratio_min=self.ratio_min,
            ratio_max=self.ratio_max,
            strategy=mask_strategy,
        )
        src_ids = self.tokenizer.encode_masked_sequence(masked_sequence)
        tgt_ids = self.tokenizer.encode_sequence(sequence)
        descriptor = row[self.descriptor_columns].to_numpy(dtype="float32")
        return {
            "src_ids": torch.tensor(src_ids, dtype=torch.long),
            "tgt_ids": torch.tensor(tgt_ids, dtype=torch.long),
            "descriptor": torch.tensor(descriptor, dtype=torch.float32),
            "sequence": sequence,
            "mask_positions": positions,
            "mask_ratio": len(positions) / max(len(sequence), 1),
            "mask_strategy": mask_strategy,
        }


def collate_batch(batch: List[Dict[str, torch.Tensor]], pad_id: int) -> Dict[str, torch.Tensor | List[str]]:
    src_lengths = [len(item["src_ids"]) for item in batch]
    tgt_lengths = [len(item["tgt_ids"]) for item in batch]
    max_src = max(src_lengths)
    max_tgt = max(tgt_lengths)
    src = torch.full((len(batch), max_src), pad_id, dtype=torch.long)
    tgt = torch.full((len(batch), max_tgt), pad_id, dtype=torch.long)
    for i, item in enumerate(batch):
        src[i, : len(item["src_ids"])] = item["src_ids"]
        tgt[i, : len(item["tgt_ids"])] = item["tgt_ids"]
    descriptors = torch.stack([item["descriptor"] for item in batch])
    return {
        "src_ids": src,
        "tgt_ids": tgt,
        "src_padding_mask": src.eq(pad_id),
        "tgt_padding_mask": tgt.eq(pad_id),
        "descriptor": descriptors,
        "sequence": [item["sequence"] for item in batch],
        "mask_positions": [item["mask_positions"] for item in batch],
        "mask_ratio": torch.tensor([item["mask_ratio"] for item in batch], dtype=torch.float32),
        "mask_strategy": [item["mask_strategy"] for item in batch],
    }
