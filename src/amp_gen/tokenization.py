from __future__ import annotations

from typing import List

from .constants import AMINO_ACIDS, SPECIAL_TOKENS


class PeptideTokenizer:
    def __init__(self) -> None:
        vocab = SPECIAL_TOKENS + AMINO_ACIDS
        self.token_to_id = {tok: i for i, tok in enumerate(vocab)}
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}
        self.pad_id = self.token_to_id["[PAD]"]
        self.bos_id = self.token_to_id["[BOS]"]
        self.eos_id = self.token_to_id["[EOS]"]
        self.mask_id = self.token_to_id["[MASK]"]
        self.unk_id = self.token_to_id["[UNK]"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode_sequence(self, sequence: str, add_special_tokens: bool = True) -> List[int]:
        tokens = list(sequence.strip().upper())
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokens]
        if add_special_tokens:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def encode_masked_sequence(self, masked_sequence: str, add_special_tokens: bool = True) -> List[int]:
        tokens = masked_sequence.split()
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokens]
        if add_special_tokens:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        tokens = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "[UNK]")
            if skip_special_tokens and tok in SPECIAL_TOKENS:
                continue
            if tok.startswith("["):
                continue
            tokens.append(tok)
        return "".join(tokens)
