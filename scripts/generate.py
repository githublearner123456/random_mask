from __future__ import annotations

from pathlib import Path
import argparse
from datetime import datetime
import sys

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.amp_gen.data import fit_descriptor_normalizer, load_dataset_splits
from src.amp_gen.inference import generate_candidates
from src.amp_gen.model import ConditionalVAESeq2Seq
from src.amp_gen.tokenization import PeptideTokenizer
from src.amp_gen.train_utils import load_checkpoint
from src.amp_gen.utils import ensure_dir, load_config, resolve_device


def resolve_config_paths(config: dict) -> dict:
    for key in ["train_csv", "val_csv", "test_csv", "raw_xlsx", "output_dir", "checkpoint_dir"]:
        path = Path(config["paths"][key])
        if not path.is_absolute():
            config["paths"][key] = str(ROOT / path)
    return config


def parse_positions(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def resolve_default_checkpoint(config: dict) -> Path:
    checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
    best_path = checkpoint_dir / "best.pt"
    if best_path.exists():
        return best_path
    candidates = sorted(checkpoint_dir.glob("*.pt"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")


def normalize_descriptor_values(
    values: dict[str, float],
    normalizer: dict | None,
    descriptor_columns: list[str],
) -> dict[str, float]:
    if not normalizer:
        return values
    means = dict(zip(normalizer["columns"], normalizer["mean"]))
    stds = dict(zip(normalizer["columns"], normalizer["std"]))
    return {
        col: (float(values[col]) - float(means[col])) / max(float(stds[col]), 1e-8)
        for col in descriptor_columns
    }


def build_model(
    config: dict,
    tokenizer: PeptideTokenizer,
    descriptor_columns: list[str],
    device: torch.device,
) -> ConditionalVAESeq2Seq:
    return ConditionalVAESeq2Seq(
        vocab_size=tokenizer.vocab_size,
        descriptor_dim=len(descriptor_columns),
        d_model=config["model"]["d_model"],
        nhead=config["model"]["nhead"],
        num_encoder_layers=config["model"]["num_encoder_layers"],
        num_decoder_layers=config["model"]["num_decoder_layers"],
        dim_feedforward=config["model"]["dim_feedforward"],
        dropout=config["model"]["dropout"],
        latent_dim=config["model"]["latent_dim"],
        descriptor_hidden_dim=config["model"]["descriptor_hidden_dim"],
        pad_id=tokenizer.pad_id,
        mask_id=tokenizer.mask_id,
        max_seq_len=config["model"]["max_seq_len"],
        label_smoothing=config["train"].get("label_smoothing", 0.05),
        masked_loss_weight=config["train"].get("masked_loss_weight", 2.0),
    ).to(device)


def summarize_candidates(df: pd.DataFrame) -> pd.Series:
    summary = {
        "count": float(len(df)),
        "unique_rate": df["sequence"].nunique() / max(len(df), 1),
        "valid_peptide_rate": df["valid_peptide"].mean() if "valid_peptide" in df.columns else 0.0,
        "unmasked_preserved_rate": df["unmasked_positions_preserved"].mean() if "unmasked_positions_preserved" in df.columns else 0.0,
        "avg_changed_positions": df["num_changed_positions"].mean() if "num_changed_positions" in df.columns else 0.0,
        "avg_novelty": df["novelty"].mean() if "novelty" in df.columns else 0.0,
        "avg_nearest_neighbor_similarity": df["nearest_neighbor_similarity"].mean() if "nearest_neighbor_similarity" in df.columns else 0.0,
        "avg_net_charge": df["net_charge"].mean() if "net_charge" in df.columns else 0.0,
        "avg_hydrophobicity": df["hydrophobicity"].mean() if "hydrophobicity" in df.columns else 0.0,
        "avg_amphiphilicity_index": df["amphiphilicity_index"].mean() if "amphiphilicity_index" in df.columns else 0.0,
        "avg_hemolysis_risk": df["hemolysis_risk"].mean() if "hemolysis_risk" in df.columns else 0.0,
        "avg_toxicity_risk": df["toxicity_risk"].mean() if "toxicity_risk" in df.columns else 0.0,
        "avg_helix_propensity": df["helix_propensity"].mean() if "helix_propensity" in df.columns else 0.0,
        "avg_turn_propensity": df["turn_propensity"].mean() if "turn_propensity" in df.columns else 0.0,
        "avg_disorder_tendency": df["disorder_tendency"].mean() if "disorder_tendency" in df.columns else 0.0,
    }
    return pd.Series(summary)


def rerank_by_optional_targets(
    candidate_df: pd.DataFrame,
    target_helix_propensity: float | None,
    num_samples: int,
) -> pd.DataFrame:
    if candidate_df.empty:
        return candidate_df

    ranked = candidate_df.copy()
    sort_cols: list[str] = []
    ascending: list[bool] = []

    if target_helix_propensity is not None and "helix_propensity" in ranked.columns:
        ranked["helix_propensity_distance"] = (ranked["helix_propensity"] - float(target_helix_propensity)).abs()
        sort_cols.append("helix_propensity_distance")
        ascending.append(True)

    # Keep stronger AMP-like candidates earlier when distances tie.
    if "novelty" in ranked.columns:
        sort_cols.append("novelty")
        ascending.append(False)
    if "nearest_neighbor_similarity" in ranked.columns:
        sort_cols.append("nearest_neighbor_similarity")
        ascending.append(True)

    if sort_cols:
        ranked = ranked.sort_values(sort_cols, ascending=ascending, kind="mergesort")

    return ranked.head(num_samples).reset_index(drop=True)


def save_candidates(candidate_df: pd.DataFrame, output_dir: Path) -> Path:
    output_dir = ensure_dir(output_dir)
    default_path = output_dir / "generated_candidates.csv"
    try:
        candidate_df.to_csv(default_path, index=False)
        return default_path
    except PermissionError:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_path = output_dir / f"generated_candidates_{timestamp}.csv"
        candidate_df.to_csv(fallback_path, index=False)
        print(f"Default output file is in use, saved to: {fallback_path}")
        return fallback_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate locally optimized peptide candidates from a lead sequence."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "default.yaml"),
        help="Path to config file. Default: configs/default.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint path. Default: outputs/checkpoints/best.pt",
    )
    parser.add_argument(
        "--lead-sequence",
        required=True,
        help="Required. Lead peptide sequence to optimize.",
    )
    parser.add_argument(
        "--mask-positions",
        required=True,
        help="Required. Comma-separated masked positions, 0-based, e.g. 2,5,9",
    )
    parser.add_argument(
        "--net-charge",
        type=float,
        default=None,
        help="Optional. Target net_charge.",
    )
    parser.add_argument(
        "--hydrophobicity",
        type=float,
        default=None,
        help="Optional. Target hydrophobicity.",
    )
    parser.add_argument(
        "--amphiphilicity-index",
        type=float,
        default=None,
        help="Optional. Target amphiphilicity_index.",
    )
    parser.add_argument(
        "--helix-propensity",
        type=float,
        default=None,
        help="Optional. Target helix_propensity. Applied as a post-generation reranking target.",
    )
    parser.add_argument(
        "--num-samples",
        required=True,
        type=int,
        help="Required. Number of candidates to generate.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = resolve_config_paths(load_config(config_path))

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else resolve_default_checkpoint(config)
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path

    descriptor_columns = config["data"]["descriptor_columns"]
    device = resolve_device(config["train"]["device"])
    tokenizer = PeptideTokenizer()
    model = build_model(config, tokenizer, descriptor_columns, device)
    checkpoint = load_checkpoint(checkpoint_path, model, optimizer=None, map_location=str(device))

    train_df, _, _ = load_dataset_splits(config)
    descriptor_normalizer = checkpoint.get("config", {}).get("data", {}).get("descriptor_normalizer")
    if descriptor_normalizer is None:
        descriptor_normalizer = fit_descriptor_normalizer(train_df, descriptor_columns)

    descriptor_base = train_df[descriptor_columns].mean().to_dict()
    if args.net_charge is not None:
        descriptor_base["Net Charge"] = args.net_charge
    if args.hydrophobicity is not None:
        descriptor_base["Normalized Hydrophobicity"] = args.hydrophobicity
    if args.amphiphilicity_index is not None:
        descriptor_base["Amphiphilicity Index"] = args.amphiphilicity_index

    descriptor_base = normalize_descriptor_values(descriptor_base, descriptor_normalizer, descriptor_columns)
    descriptor_vector = torch.tensor([float(descriptor_base[col]) for col in descriptor_columns], dtype=torch.float32)

    requested_samples = args.num_samples
    generation_pool_size = requested_samples * 3 if args.helix_propensity is not None else requested_samples

    candidates = generate_candidates(
        model=model,
        tokenizer=tokenizer,
        device=device,
        lead_sequence=args.lead_sequence,
        mask_positions=parse_positions(args.mask_positions),
        descriptor_vector=descriptor_vector,
        descriptor_columns=descriptor_columns,
        num_samples=generation_pool_size,
        top_k=config["generation"]["top_k"],
        temperature=config["generation"]["temperature"],
        reference_sequences=train_df["SEQUENCE"].tolist(),
    )

    candidate_df = pd.DataFrame(candidates)
    candidate_df = rerank_by_optional_targets(
        candidate_df,
        target_helix_propensity=args.helix_propensity,
        num_samples=requested_samples,
    )
    out_path = save_candidates(candidate_df, Path(config["paths"]["output_dir"]))
    print(f"Generated {len(candidate_df)} candidate sequences. Saved to: {out_path}")
    print("\nCandidate summary:")
    print(summarize_candidates(candidate_df).to_string())


if __name__ == "__main__":
    main()
