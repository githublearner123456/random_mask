from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from functools import partial
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.amp_gen.data import AmpSequenceDataset, collate_batch, load_dataset_splits
from src.amp_gen.data import fit_descriptor_normalizer, normalize_descriptor_frame
from src.amp_gen.metrics import (
    full_sequence_recovery,
    masked_token_accuracy,
    mean_edit_distance,
    mean_normalized_edit_similarity,
    token_accuracy,
)
from src.amp_gen.model import ConditionalVAESeq2Seq
from src.amp_gen.tokenization import PeptideTokenizer
from src.amp_gen.train_utils import save_checkpoint
from src.amp_gen.utils import ensure_dir, kl_anneal, load_config, resolve_device, save_json, set_seed


def resolve_config_paths(config: dict) -> dict:
    for key in ["train_csv", "val_csv", "test_csv", "raw_xlsx", "output_dir", "checkpoint_dir"]:
        path = Path(config["paths"][key])
        if not path.is_absolute():
            config["paths"][key] = str(ROOT / path)
    return config


def build_mask_ratio_buckets(ratio_min: float, ratio_max: float, num_buckets: int = 3) -> list[tuple[str, float, float]]:
    if num_buckets <= 0:
        num_buckets = 1
    if ratio_max <= ratio_min:
        label = f"{ratio_min:.2f}-{ratio_max:.2f}"
        return [(label, ratio_min, ratio_max)]
    step = (ratio_max - ratio_min) / num_buckets
    buckets: list[tuple[str, float, float]] = []
    current = ratio_min
    for idx in range(num_buckets):
        low = current
        high = ratio_max if idx == num_buckets - 1 else ratio_min + step * (idx + 1)
        label = f"{low:.2f}-{high:.2f}"
        buckets.append((label, low, high))
        current = high
    return buckets


def validate_random_mask_config(config: dict) -> None:
    mask_strategies = config["data"].get("mask_strategies", ["random"])
    if mask_strategies != ["random"]:
        raise ValueError(
            "This project is intentionally restricted to random mask only. "
            "Please set data.mask_strategies to exactly ['random'] in the config."
        )
    ratio_min = float(config["data"]["random_mask_ratio_min"])
    ratio_max = float(config["data"]["random_mask_ratio_max"])
    if not (0.0 < ratio_min <= ratio_max <= 1.0):
        raise ValueError("random_mask_ratio_min/max must satisfy 0 < min <= max <= 1.")


def _history_series(history: list[dict], section: str, key: str) -> list[float]:
    return [float(item.get(section, {}).get(key, 0.0)) for item in history]


def plot_training_curves(history: list[dict], output_path: Path) -> None:
    if not history:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(item["epoch"]) for item in history]
    train_loss = _history_series(history, "train", "loss")
    val_loss = _history_series(history, "val", "loss")
    val_masked_acc = _history_series(history, "val", "masked_token_acc")
    val_token_acc = _history_series(history, "val", "token_acc")
    edit_distance = _history_series(history, "val", "edit_distance")
    greedy_edit_distance = _history_series(history, "val", "greedy_edit_distance")
    learning_rate = [float(item.get("learning_rate", 0.0)) for item in history]
    kl_weight = [float(item.get("kl_weight", 0.0)) for item in history]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    fig.suptitle("Training Curves for Conditional VAE-Seq2Seq AMP Model", fontsize=15, fontweight="bold")

    axes[0, 0].plot(epochs, train_loss, marker="o", linewidth=2, label="Train loss")
    axes[0, 0].plot(epochs, val_loss, marker="o", linewidth=2, label="Validation loss")
    axes[0, 0].set_title("Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, val_masked_acc, marker="o", linewidth=2, label="Masked token accuracy")
    axes[0, 1].plot(epochs, val_token_acc, marker="o", linewidth=2, label="Token accuracy")
    axes[0, 1].set_title("Validation Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].set_ylim(bottom=0)
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, edit_distance, marker="o", linewidth=2, label="Teacher-forcing edit distance")
    if any(v > 0 for v in greedy_edit_distance):
        axes[1, 0].plot(epochs, greedy_edit_distance, marker="o", linewidth=2, label="Greedy edit distance")
    axes[1, 0].set_title("Edit Distance")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Mean edit distance")
    axes[1, 0].legend()

    axes[1, 1].plot(epochs, learning_rate, marker="o", linewidth=2, label="Learning rate")
    axes[1, 1].set_title("Learning Rate and KL Annealing")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Learning rate")
    ax2 = axes[1, 1].twinx()
    ax2.plot(epochs, kl_weight, marker="s", linewidth=2, color="#C44E52", label="KL weight")
    ax2.set_ylabel("KL weight")
    lines, labels = axes[1, 1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1, 1].legend(lines + lines2, labels + labels2, loc="best")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Training curve figure saved to: {output_path}")


def greedy_decode_batch(model, batch, tokenizer, device):
    memory, mu, logvar, z = model.encode(batch["src_ids"], batch["src_padding_mask"], batch["descriptor"])
    generated = torch.full((batch["src_ids"].size(0), 1), tokenizer.bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch["src_ids"].size(0), dtype=torch.bool, device=device)
    max_steps = batch["tgt_ids"].size(1) - 1
    for _ in range(max_steps):
        tgt_padding_mask = generated.eq(tokenizer.pad_id)
        logits = model.decode(generated, memory, tgt_padding_mask, batch["src_padding_mask"], batch["descriptor"], z)
        next_token = logits[:, -1, :].argmax(dim=-1)
        next_token = torch.where(finished, torch.full_like(next_token, tokenizer.eos_id), next_token)
        generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
        finished = finished | next_token.eq(tokenizer.eos_id)
        if finished.all():
            break
    return [tokenizer.decode(row.tolist()) for row in generated[:, 1:]]


def summarize_group_metrics(records):
    if not records:
        return {}
    preds = [r["pred"] for r in records]
    targets = [r["target"] for r in records]
    positions = [r["mask_positions"] for r in records]
    return {
        "count": len(records),
        "token_acc": token_accuracy(preds, targets),
        "masked_token_acc": masked_token_accuracy(preds, targets, positions),
        "seq_recovery": full_sequence_recovery(preds, targets),
        "edit_distance": mean_edit_distance(preds, targets),
        "norm_edit_similarity": mean_normalized_edit_similarity(preds, targets),
    }


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    kl_weight,
    train_mode: bool,
    use_amp: bool,
    scaler=None,
    greedy_eval_batches: int = 0,
    mask_ratio_buckets: list[tuple[str, float, float]] | None = None,
):
    if train_mode:
        model.train()
    else:
        model.eval()
    total_loss = 0.0
    total_recon = 0.0
    total_kl = 0.0
    total_grad_norm = 0.0
    grad_norm_steps = 0
    preds = []
    targets = []
    all_mask_positions = []
    mask_ratios = []
    mask_strategies = []
    records = []
    greedy_preds = []
    greedy_targets = []
    greedy_positions = []
    greedy_records = []
    for batch_idx, batch in enumerate(loader):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        batch_mask_positions = batch["mask_positions"]
        batch_mask_ratio = batch["mask_ratio"]
        batch_mask_strategy = batch["mask_strategy"]
        with torch.set_grad_enabled(train_mode), torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(batch)
            losses = model.compute_loss(batch, outputs, kl_weight=kl_weight)
        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and use_amp:
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), loader.grad_clip)
                total_grad_norm += float(grad_norm)
                grad_norm_steps += 1
                scaler.step(optimizer)
                scaler.update()
            else:
                losses["loss"].backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), loader.grad_clip)
                total_grad_norm += float(grad_norm)
                grad_norm_steps += 1
                optimizer.step()
        total_loss += losses["loss"].item()
        total_recon += losses["recon_loss"].item()
        total_kl += losses["kl_loss"].item()
        pred_ids = outputs["logits"].argmax(dim=-1).detach().cpu().tolist()
        tgt_ids = batch["tgt_ids"][:, 1:].detach().cpu().tolist()
        for pids, tids, positions, ratio, strategy in zip(pred_ids, tgt_ids, batch_mask_positions, batch_mask_ratio.detach().cpu().tolist(), batch_mask_strategy):
            pred_seq = loader.dataset.tokenizer.decode(pids)
            t = loader.dataset.tokenizer.decode(tids)
            preds.append(pred_seq)
            targets.append(t)
            records.append(
                {
                    "pred": pred_seq,
                    "target": t,
                    "mask_positions": positions,
                    "mask_ratio": ratio,
                    "mask_strategy": strategy,
                }
            )
        if (not train_mode) and greedy_eval_batches > 0 and batch_idx < greedy_eval_batches:
            pred_sequences = greedy_decode_batch(model, batch, loader.dataset.tokenizer, device)
            for pred_seq, tids, positions, ratio, strategy in zip(pred_sequences, tgt_ids, batch_mask_positions, batch_mask_ratio.detach().cpu().tolist(), batch_mask_strategy):
                t = loader.dataset.tokenizer.decode(tids)
                greedy_preds.append(pred_seq)
                greedy_targets.append(t)
                greedy_positions.append(positions)
                greedy_records.append(
                    {
                        "pred": pred_seq,
                        "target": t,
                        "mask_positions": positions,
                        "mask_ratio": ratio,
                        "mask_strategy": strategy,
                    }
                )
        all_mask_positions.extend(batch_mask_positions)
        mask_ratios.extend(batch_mask_ratio.detach().cpu().tolist())
        mask_strategies.extend(batch_mask_strategy)
    denom = max(len(loader), 1)
    ratio_breakdown = {}
    active_buckets = mask_ratio_buckets or []
    for idx, (label, low, high) in enumerate(active_buckets):
        is_last = idx == len(active_buckets) - 1
        bucket_records = [
            r
            for r in records
            if low <= r["mask_ratio"] < high or (is_last and low <= r["mask_ratio"] <= high)
        ]
        ratio_breakdown[label] = summarize_group_metrics(bucket_records)
    strategy_breakdown = {}
    for strategy in sorted(set(mask_strategies)):
        strategy_breakdown[strategy] = summarize_group_metrics([r for r in records if r["mask_strategy"] == strategy])
    metrics = {
        "loss": total_loss / denom,
        "recon_loss": total_recon / denom,
        "kl_loss": total_kl / denom,
        "avg_grad_norm": total_grad_norm / max(grad_norm_steps, 1) if train_mode else 0.0,
        "token_acc": token_accuracy(preds, targets),
        "masked_token_acc": masked_token_accuracy(preds, targets, all_mask_positions),
        "seq_recovery": full_sequence_recovery(preds, targets),
        "edit_distance": mean_edit_distance(preds, targets),
        "norm_edit_similarity": mean_normalized_edit_similarity(preds, targets),
        "avg_mask_ratio": sum(mask_ratios) / max(len(mask_ratios), 1),
        "mask_ratio_curve": ratio_breakdown,
        "mask_strategy_breakdown": strategy_breakdown,
    }
    if greedy_preds:
        metrics["greedy_eval_count"] = len(greedy_preds)
        metrics["greedy_token_acc"] = token_accuracy(greedy_preds, greedy_targets)
        metrics["greedy_masked_token_acc"] = masked_token_accuracy(greedy_preds, greedy_targets, greedy_positions)
        metrics["greedy_seq_recovery"] = full_sequence_recovery(greedy_preds, greedy_targets)
        metrics["greedy_edit_distance"] = mean_edit_distance(greedy_preds, greedy_targets)
        metrics["greedy_norm_edit_similarity"] = mean_normalized_edit_similarity(greedy_preds, greedy_targets)
        metrics["greedy_mask_strategy_breakdown"] = {}
        for strategy in sorted({r["mask_strategy"] for r in greedy_records}):
            metrics["greedy_mask_strategy_breakdown"][strategy] = summarize_group_metrics([r for r in greedy_records if r["mask_strategy"] == strategy])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "default.yaml"),
        help="Path to a YAML config file. Defaults to configs/default.yaml.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path

    config = load_config(config_path)
    config = resolve_config_paths(config)
    validate_random_mask_config(config)
    set_seed(config["seed"])
    device = resolve_device(config["train"]["device"])
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    descriptor_columns = config["data"]["descriptor_columns"]
    mask_ratio_buckets = build_mask_ratio_buckets(
        float(config["data"]["random_mask_ratio_min"]),
        float(config["data"]["random_mask_ratio_max"]),
        num_buckets=int(config["data"].get("mask_ratio_num_buckets", 3)),
    )
    train_df, val_df, _ = load_dataset_splits(config)
    descriptor_normalizer = fit_descriptor_normalizer(train_df, descriptor_columns)
    config["data"]["descriptor_normalizer"] = descriptor_normalizer
    train_df = normalize_descriptor_frame(train_df, descriptor_normalizer)
    val_df = normalize_descriptor_frame(val_df, descriptor_normalizer)
    mask_strategies = config["data"].get("mask_strategies", ["random"])

    tokenizer = PeptideTokenizer()
    train_ds = AmpSequenceDataset(
        train_df,
        descriptor_columns,
        tokenizer,
        ratio_min=config["data"]["random_mask_ratio_min"],
        ratio_max=config["data"]["random_mask_ratio_max"],
        mask_strategies=mask_strategies,
    )
    val_ds = AmpSequenceDataset(
        val_df,
        descriptor_columns,
        tokenizer,
        ratio_min=config["data"]["random_mask_ratio_min"],
        ratio_max=config["data"]["random_mask_ratio_max"],
        mask_strategies=mask_strategies,
    )

    collate = partial(collate_batch, pad_id=tokenizer.pad_id)
    num_workers = config["train"]["num_workers"]
    loader_kwargs = {
        "batch_size": config["train"]["batch_size"],
        "num_workers": num_workers,
        "collate_fn": collate,
        "pin_memory": config["train"].get("pin_memory", device.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = config["train"].get("persistent_workers", True)
        loader_kwargs["prefetch_factor"] = config["train"].get("prefetch_factor", 4)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    train_loader.grad_clip = config["train"].get("grad_clip", 1.0)
    val_loader.grad_clip = config["train"].get("grad_clip", 1.0)

    model = ConditionalVAESeq2Seq(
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
    optimizer = AdamW(model.parameters(), lr=config["train"]["lr"], weight_decay=config["train"]["weight_decay"])
    use_amp = config["train"].get("use_amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config["train"].get("lr_decay_factor", 0.5),
        patience=config["train"].get("lr_patience", 3),
        min_lr=config["train"].get("min_lr", 1e-5),
    )

    checkpoint_dir = ensure_dir(config["paths"]["checkpoint_dir"])
    output_dir = ensure_dir(config["paths"]["output_dir"])
    best_val = float("inf")
    total_steps = config["train"]["epochs"] * max(len(train_loader), 1)
    global_step = 0
    history = []
    epochs_without_improvement = 0
    early_stop_patience = config["train"].get("early_stop_patience", 8)

    for epoch in range(1, config["train"]["epochs"] + 1):
        kl_weight = kl_anneal(global_step, total_steps, config["train"]["kl_weight"])
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            kl_weight,
            train_mode=True,
            use_amp=use_amp,
            scaler=scaler,
            mask_ratio_buckets=mask_ratio_buckets,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            kl_weight,
            train_mode=False,
            use_amp=use_amp,
            greedy_eval_batches=config["train"].get("greedy_eval_batches", 2),
            mask_ratio_buckets=mask_ratio_buckets,
        )
        global_step += len(train_loader)
        improved = val_metrics["loss"] < best_val
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_metrics["loss"])
        next_lr = optimizer.param_groups[0]["lr"]
        if improved:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        history.append(
            {
                "epoch": epoch,
                "kl_weight": kl_weight,
                "learning_rate": current_lr,
                "train": train_metrics,
                "val": val_metrics,
                "descriptor_normalizer": descriptor_normalizer,
                "epochs_without_improvement": epochs_without_improvement,
                "best_checkpoint_updated": improved,
            }
        )
        print(
            "Epoch {epoch:02d}/{total_epochs:02d} | "
            "lr={lr:.6f} kl_w={kl_weight:.4f} | "
            "train_loss={train_loss:.4f} recon={train_recon:.4f} kl={train_kl:.4f} grad_norm={grad_norm:.4f} | "
            "val_loss={val_loss:.4f} val_masked_acc={masked_acc:.4f} val_token_acc={token_acc:.4f} "
            "tf_seq_recovery={seq_recovery:.4f} greedy_seq_recovery={greedy_seq_recovery:.4f} "
            "edit_distance={edit_distance:.2f} greedy_edit_distance={greedy_edit_distance:.2f} "
            "norm_edit_sim={norm_edit_sim:.4f} avg_mask_ratio={avg_mask_ratio:.4f} "
            "patience={patience}{best_tag}{lr_tag}".format(
                epoch=epoch,
                total_epochs=config["train"]["epochs"],
                lr=current_lr,
                kl_weight=kl_weight,
                train_loss=train_metrics["loss"],
                train_recon=train_metrics["recon_loss"],
                train_kl=train_metrics["kl_loss"],
                grad_norm=train_metrics["avg_grad_norm"],
                val_loss=val_metrics["loss"],
                masked_acc=val_metrics["masked_token_acc"],
                token_acc=val_metrics["token_acc"],
                seq_recovery=val_metrics["seq_recovery"],
                greedy_seq_recovery=val_metrics.get("greedy_seq_recovery", 0.0),
                edit_distance=val_metrics["edit_distance"],
                greedy_edit_distance=val_metrics.get("greedy_edit_distance", 0.0),
                norm_edit_sim=val_metrics["norm_edit_similarity"],
                avg_mask_ratio=val_metrics["avg_mask_ratio"],
                patience=epochs_without_improvement,
                best_tag=" | best" if improved else "",
                lr_tag=" | lr_down" if next_lr < current_lr else "",
            )
        )
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            save_checkpoint(checkpoint_dir / "best.pt", model, optimizer, epoch, best_val, config)
        if epochs_without_improvement >= early_stop_patience:
            print(f"Early stopping at epoch {epoch} after {epochs_without_improvement} epochs without validation improvement.")
            break
    save_json(
        {
            "config": str(config_path),
            "best_val_loss": best_val,
            "descriptor_normalizer": descriptor_normalizer,
            "history": history,
        },
        output_dir / "train_history.json",
    )
    plot_training_curves(history, output_dir / "training_curves.png")


if __name__ == "__main__":
    main()
