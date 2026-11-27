import argparse
import os

import torch
import yaml
from jiwer import wer
from tqdm import tqdm
from whisper_ft.whisper_dataset import WhisperDataset
from whisper_ft.whisper_model import WhisperModel

import wandb
from whisper import whisper
from contextlib import nullcontext

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mucs--whisper-finentune-decoder_full.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Env setup (offline wandb, etc.)
    env_cfg = config.get("env", {})
    if "wandb_mode" in env_cfg:
        os.environ["WANDB_MODE"] = str(env_cfg["wandb_mode"])  # e.g., "offline"
    os.environ["WANDB_DIR"] = config["paths"]["wandb_dir"]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Initialize Weights & Biases
    if "wandb" in config:
        wandb.init(
            project=config["wandb"].get("project", "whisper-ft"),
            entity=config["wandb"].get("entity"),
            name=config["wandb"].get("name"),
            config=config,
        )

    # Unpack config
    model_name = config["model"]["model_name"]
    lang = config["model"]["lang"]
    task = config["model"]["task"]
    n_mels = config["model"]["mel_size"]
    encoder_layers_to_train = config["model"].get("encoder_layers_to_train", [])
    decoder_layers_to_train = config["model"]["decoder_layers_to_train"]
    encoder_adapter_name = config["model"]["encoder_adapter_name"]
    decoder_adapter_name = config["model"]["decoder_adapter_name"]
    
    learning_rate = config["training"]["learning_rate"]
    num_train_epochs = config["training"]["num_epochs"]
    warmup_steps = config["training"]["warmup_steps"]
    batch_size = config["training"]["batch_size"]
    valid_batch_size = config["training"]["valid_batch_size"]
    valid_frequency = config["training"]["validation_frequency"]
    train_dataloader_num_workers = config["training"]["train_dataloader_num_workers"]
    valid_dataloader_num_workers = config["training"]["valid_dataloader_num_workers"]

    data_dir = config["paths"]["data_dir"]
    train_manifest_rel = config["paths"]["train_data"]
    valid_manifest_rel = config["paths"]["valid_data"]
    path_to_manifest_train = os.path.join(data_dir, train_manifest_rel)
    path_to_manifest_valid = os.path.join(data_dir, valid_manifest_rel)
    path_to_checkpoints_dir = config["paths"]["checkpoints_dir"]

    os.makedirs(path_to_checkpoints_dir, exist_ok=True)

    # Derive checkpoint subdirectory from W&B run name (like train.py)
    wandb_name = config.get("wandb", {}).get("name", "default")
    checkpoint_dir = os.path.join(path_to_checkpoints_dir, wandb_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # load the model and model weights
    tokenizer = whisper.tokenizer.get_tokenizer(
        multilingual=True, language=lang, task=task
    )
    model = WhisperModel(
        model_name=model_name,
        lang=lang,
        device=device,
        encoder_layers_to_train=encoder_layers_to_train,
        decoder_layers_to_train=decoder_layers_to_train,
        encoder_adapter_name=encoder_adapter_name,
        decoder_adapter_name=decoder_adapter_name,
        tokenizer=tokenizer,
    )

    # load the dataset
    train_dataset = WhisperDataset(
        path_to_manifest_train, lang=lang, n_mels=n_mels, tokenizer=tokenizer
    )
    valid_dataset = WhisperDataset(
        path_to_manifest_valid, lang=lang, n_mels=n_mels, tokenizer=tokenizer
    )

    # load the dataloader
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=train_dataloader_num_workers,
        collate_fn=train_dataset.collate_fn,
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,
        batch_size=valid_batch_size,
        num_workers=valid_dataloader_num_workers,
        collate_fn=valid_dataset.collate_fn,
    )

    grad_scaler = torch.amp.GradScaler()    
    total_steps = len(train_dataloader) * num_train_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: (
            min(step / warmup_steps, 1)
            if step < warmup_steps
            else max(
                0.0,
                1
                - (step - warmup_steps)
                / (total_steps - warmup_steps),
            )
        ),
    )

    for epoch in range(num_train_epochs):
        best_val_loss = float("inf")
        model.train()

        train_pbar = tqdm(
            enumerate(train_dataloader), desc="Training", total=len(train_dataloader)
        )
        for batch_idx, batch in train_pbar:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model.training_step(batch, batch_idx)
                loss = output["train_loss_this_batch"]

            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
            lr_scheduler.step()
            optimizer.zero_grad()
            current_step = batch_idx + epoch * len(train_dataloader)
            train_pbar.set_postfix(
                {
                    "train_loss": str(output["train_loss_this_batch"].item()),
                    "current_step": current_step,
                    "lr": lr_scheduler.get_last_lr()[0],
                    "best_val_loss": str(best_val_loss),
                }
            )
            if wandb.run is not None:
                wandb.log(
                    {
                        "train/train_loss_this_batch": loss.detach()
                        .cpu()
                        .float()
                        .item(),
                        "train/learning_rate": lr_scheduler.get_last_lr()[0],
                    },
                    step=current_step,
                )
            
            if (current_step + 1) % valid_frequency == 0:
                with torch.no_grad():
                    total_val_loss = 0.0
                    num_val_batches = 0
                    model.eval()
                    valid_pbar = tqdm(
                        enumerate(valid_loader), desc="Validating", total=len(valid_loader)
                    )
                    for batch_idx, batch in valid_pbar:
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            output = model.validation_step(batch, batch_idx)
                        total_val_loss += (
                            output["val_loss_this_batch"].cpu().float().item()
                        )
                        num_val_batches += 1
                        if wandb.run is not None:
                            wandb.log(
                                {
                                    "valid/val_loss_this_batch": output[
                                        "val_loss_this_batch"
                                    ]
                                    .cpu()
                                    .float()
                                    .item()
                                },
                                step=current_step,
                            )
                    avg_val_loss = total_val_loss / num_val_batches
                    wandb.log(
                        {"valid/valid_loss": float(avg_val_loss)}, step=current_step,
                    )
                    if avg_val_loss < best_val_loss:
                        best_val_loss = avg_val_loss
                        # Save checkpoint paths like train.py under W&B-named directory
                        checkpoint_path = os.path.join(
                            checkpoint_dir,
                            f"best_model_val_loss_{best_val_loss:.4f}.pt",
                        )
                        checkpoint_path_no_loss = os.path.join(
                            checkpoint_dir, "best_model_no_loss.pt"
                        )
                        torch.save(model.state_dict(), checkpoint_path)
                        torch.save(model.state_dict(), checkpoint_path_no_loss)
                        if wandb.run is not None:
                            wandb.log(
                                {
                                    "valid/best_validation_loss": best_val_loss,
                                },
                                step=current_step,
                            )
                    if num_val_batches > 0 and wandb.run is not None:
                        avg_val_loss = total_val_loss / num_val_batches
                        wandb.log(
                            {"valid/valid_loss": float(avg_val_loss)}, step=current_step,
                        )
                    model.train()
