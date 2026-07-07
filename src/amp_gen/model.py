from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import masked_mean


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class ConditionalVAESeq2Seq(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        descriptor_dim: int,
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        latent_dim: int,
        descriptor_hidden_dim: int,
        pad_id: int,
        mask_id: int,
        max_seq_len: int,
        label_smoothing: float = 0.05,
        masked_loss_weight: float = 2.0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.mask_id = mask_id
        self.d_model = d_model
        self.label_smoothing = label_smoothing
        self.masked_loss_weight = masked_loss_weight
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.positional = PositionalEncoding(d_model, max_len=max_seq_len)
        self.descriptor_mlp = nn.Sequential(
            nn.Linear(descriptor_dim, descriptor_hidden_dim),
            nn.ReLU(),
            nn.Linear(descriptor_hidden_dim, d_model),
        )
        self.condition_norm = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)
        self.to_mu = nn.Linear(d_model, latent_dim)
        self.to_logvar = nn.Linear(d_model, latent_dim)
        self.latent_to_model = nn.Linear(latent_dim, d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, src_ids: torch.Tensor, src_padding_mask: torch.Tensor, descriptor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src_embed = self.token_embedding(src_ids) * math.sqrt(self.d_model)
        src_embed = self.positional(src_embed)
        descriptor_embed = self.descriptor_mlp(descriptor).unsqueeze(1)
        src_embed = self.condition_norm(src_embed + descriptor_embed)
        memory = self.encoder(src_embed, src_key_padding_mask=src_padding_mask)
        pooled = masked_mean(memory, (~src_padding_mask).unsqueeze(-1), dim=1)
        mu = self.to_mu(pooled)
        logvar = self.to_logvar(pooled)
        z = self.reparameterize(mu, logvar)
        return memory, mu, logvar, z

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, tgt_ids: torch.Tensor, memory: torch.Tensor, tgt_padding_mask: torch.Tensor, src_padding_mask: torch.Tensor, descriptor: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        tgt_embed = self.token_embedding(tgt_ids) * math.sqrt(self.d_model)
        tgt_embed = self.positional(tgt_embed)
        descriptor_embed = self.descriptor_mlp(descriptor).unsqueeze(1)
        latent_embed = self.latent_to_model(z).unsqueeze(1)
        tgt_embed = self.condition_norm(tgt_embed + descriptor_embed + latent_embed)
        tgt_mask = torch.triu(
            torch.ones((tgt_ids.size(1), tgt_ids.size(1)), device=tgt_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        decoded = self.decoder(
            tgt=tgt_embed,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        return self.output_proj(decoded)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        src_ids = batch["src_ids"]
        tgt_ids = batch["tgt_ids"]
        src_padding_mask = batch["src_padding_mask"]
        tgt_padding_mask = batch["tgt_padding_mask"]
        descriptor = batch["descriptor"]
        memory, mu, logvar, z = self.encode(src_ids, src_padding_mask, descriptor)
        logits = self.decode(
            tgt_ids[:, :-1],
            memory,
            tgt_padding_mask[:, :-1],
            src_padding_mask,
            descriptor,
            z,
        )
        return {"logits": logits, "mu": mu, "logvar": logvar, "z": z}

    def compute_loss(self, batch: Dict[str, torch.Tensor], outputs: Dict[str, torch.Tensor], kl_weight: float) -> Dict[str, torch.Tensor]:
        target = batch["tgt_ids"][:, 1:]
        logits = outputs["logits"]
        token_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target.reshape(-1),
            ignore_index=self.pad_id,
            reduction="none",
            label_smoothing=self.label_smoothing,
        ).view_as(target)
        non_pad_mask = target.ne(self.pad_id)
        masked_src = batch["src_ids"][:, 1:-1].eq(self.mask_id)
        masked_target = torch.cat(
            [masked_src, torch.zeros((masked_src.size(0), 1), dtype=torch.bool, device=masked_src.device)],
            dim=1,
        )
        weighted_loss = token_loss * non_pad_mask.float()
        weighted_loss = weighted_loss + token_loss * (masked_target & non_pad_mask).float() * (self.masked_loss_weight - 1.0)
        recon_loss = weighted_loss.sum() / non_pad_mask.float().sum().clamp_min(1.0)
        kl_loss = -0.5 * torch.mean(1 + outputs["logvar"] - outputs["mu"].pow(2) - outputs["logvar"].exp())
        total = recon_loss + kl_weight * kl_loss
        return {"loss": total, "recon_loss": recon_loss, "kl_loss": kl_loss}
