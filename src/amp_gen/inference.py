from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from .descriptors import compute_sequence_properties, nearest_similarity
from .masking import apply_mask


def _build_local_candidate(lead_sequence: str, decoded_sequence: str, mask_positions: Sequence[int]) -> tuple[str, list[int], bool]:
    lead_chars = list(lead_sequence)
    predicted_chars = list(decoded_sequence)
    changed_positions: list[int] = []
    unmasked_positions_preserved = True

    for idx in mask_positions:
        if 0 <= idx < len(lead_chars) and idx < len(predicted_chars):
            replacement = predicted_chars[idx]
            if replacement and replacement != lead_chars[idx]:
                lead_chars[idx] = replacement
                changed_positions.append(idx)

    candidate = "".join(lead_chars)
    mask_position_set = set(mask_positions)
    for idx, (lead_aa, candidate_aa) in enumerate(zip(lead_sequence, candidate)):
        if idx not in mask_position_set and lead_aa != candidate_aa:
            unmasked_positions_preserved = False
            break

    return candidate, changed_positions, unmasked_positions_preserved


def top_k_sample(logits: torch.Tensor, top_k: int, temperature: float) -> torch.Tensor:
    logits = logits / max(temperature, 1e-6)
    values, indices = torch.topk(logits, k=min(top_k, logits.size(-1)), dim=-1)
    probs = torch.softmax(values, dim=-1)
    picked = torch.multinomial(probs, num_samples=1)
    return indices.gather(-1, picked).squeeze(-1)


def build_target_descriptor(lead_sequence: str, overrides: Dict[str, float]) -> Dict[str, float]:
    desc = compute_sequence_properties(lead_sequence)
    desc.update(overrides)
    return desc


def generate_candidates(
    model,
    tokenizer,
    device: torch.device,
    lead_sequence: str,
    mask_positions: Sequence[int],
    descriptor_vector: torch.Tensor,
    descriptor_columns: Sequence[str],
    num_samples: int,
    top_k: int,
    temperature: float,
    reference_sequences: Sequence[str],
) -> List[Dict[str, float | str]]:
    model.eval()
    masked_sequence, used_positions = apply_mask(lead_sequence, "[MASK]", positions=mask_positions)
    src_ids = torch.tensor([tokenizer.encode_masked_sequence(masked_sequence)], dtype=torch.long, device=device)
    src_padding_mask = src_ids.eq(tokenizer.pad_id)
    descriptor_vector = descriptor_vector.to(device).unsqueeze(0)
    results = []
    with torch.no_grad():
        memory, mu, logvar, z = model.encode(src_ids, src_padding_mask, descriptor_vector)
        for _ in range(num_samples):
            generated = [tokenizer.bos_id]
            for _step in range(len(lead_sequence) + 2):
                tgt_ids = torch.tensor([generated], dtype=torch.long, device=device)
                tgt_padding_mask = tgt_ids.eq(tokenizer.pad_id)
                logits = model.decode(tgt_ids, memory, tgt_padding_mask, src_padding_mask, descriptor_vector, z)
                next_token = top_k_sample(logits[:, -1, :], top_k=top_k, temperature=temperature).item()
                generated.append(next_token)
                if next_token == tokenizer.eos_id:
                    break
            decoded_seq = tokenizer.decode(generated)
            seq, changed_positions, unmasked_positions_preserved = _build_local_candidate(
                lead_sequence=lead_sequence,
                decoded_sequence=decoded_seq,
                mask_positions=used_positions,
            )
            if not seq:
                continue
            desc = compute_sequence_properties(seq)
            similarity = nearest_similarity(seq, reference_sequences)
            novelty = 1.0 - similarity
            row = {
                "sequence": seq,
                "lead_sequence": lead_sequence,
                "masked_sequence": masked_sequence,
                "mask_positions": ",".join(str(x) for x in used_positions),
                "changed_positions": ",".join(str(x) for x in changed_positions),
                "num_changed_positions": len(changed_positions),
                "unmasked_positions_preserved": int(unmasked_positions_preserved),
                "nearest_neighbor_similarity": similarity,
                "novelty": novelty,
                "valid_peptide": int(bool(seq)),
            }
            row.update(desc)
            results.append(row)
    unique = []
    seen = set()
    for row in results:
        if row["sequence"] in seen:
            continue
        seen.add(row["sequence"])
        unique.append(row)
    return unique
