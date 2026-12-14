import math
import numpy as np
import argparse
from src.dataset import CustomDataset
from src.model import Llama2Model
from src.prepare_data import prepare_dataset
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset, DataLoader
import os.path
import signal
import wandb


# Loss function
criterion = nn.CrossEntropyLoss()

CHECKPOINT_ROOT = "checkpoints"


def default_checkpoint_path(cfg):
    return os.path.join(CHECKPOINT_ROOT, cfg.get("run_name", "default"), "last.pt")


def default_best_path(cfg):
    return os.path.join(CHECKPOINT_ROOT, cfg.get("run_name", "default"), "best.pt")


#
# Pause / resume helper functions
#

class PauseRequest:
    def __init__(self):
        self.requested = False
        signal.signal(signal.SIGINT, self._handler)
        signal.signal(signal.SIGTERM, self._handler)

    def _handler(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        print("\nPause requested: finishing current step and saving checkpoint...")
        self.requested = True


def save_checkpoint(path, model, optimizer, epoch, it, global_step, total_loss, best_val=float("inf")):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "it": it,
        "global_step": global_step,
        "total_loss": total_loss,
        "best_val": best_val,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
    }

    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()

    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)
    print(f"Checkpoint saved: {path} (epoch {epoch + 1}, batch {it}, step {global_step})")


def load_checkpoint(path, model, optimizer, device):
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"].cpu())
    np.random.set_state(state["numpy_rng"])
    if "cuda_rng" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    global_step = state.get("global_step", state["epoch"] * state["it"])
    print(f"Resumed from {path}: epoch {state['epoch'] + 1}, batch {state['it']}, step {global_step}")
    return (
        state["epoch"],
        state["it"],
        global_step,
        state["total_loss"],
        state.get("best_val", float("inf")),
    )


# Training loop
def train(model, cfg, device, checkpoint_path=None, resume=False):
    model.to(device)

    if checkpoint_path is None:
        checkpoint_path = default_checkpoint_path(cfg)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])

    start_epoch, start_it, global_step, start_loss = 0, 0, 0, 0.0
    best_val = float("inf")
    if resume:
        if os.path.isfile(checkpoint_path):
            start_epoch, start_it, global_step, start_loss, best_val = load_checkpoint(
                checkpoint_path, model, optimizer, device
            )
        else:
            print(f"No checkpoint at {checkpoint_path}, starting from scratch.")

    save_every = cfg.get("save_every", 500)  # batches between automatic checkpoints
    pause = PauseRequest()

    if not os.path.isfile("data/train.npy"):
        prepare_dataset()

    total_steps = get_total_steps(cfg)

    for epoch in range(start_epoch, cfg["num_epochs"]):

        resuming_this_epoch = (epoch == start_epoch and start_it > 0)
        total_loss = start_loss if resuming_this_epoch else 0.0
        it = start_it if resuming_this_epoch else 0

        train_dataset = CustomDataset(
            "data/train.npy",
            cfg["context_length"],
            samples_per_epoch=cfg.get("samples_per_epoch"),
            seed=cfg.get("seed", 0),
            epoch=epoch,
            start_sample=it * cfg["batch_size"],
        )


        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg["batch_size"],
        )

        model.train()

        for x, y in train_loader:
            if cfg["max_iter"] > 0 and it >= cfg["max_iter"]:
                break

            lr = get_lr(global_step, cfg, total_steps)
            for g in optimizer.param_groups:
                g["lr"] = lr

            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
            )

            loss.backward()

            grad_clip = cfg.get("grad_clip", 1.0)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

            total_loss += loss.item()
            it += 1
            global_step += 1

            if pause.requested:
                save_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer=optimizer,
                    epoch=epoch,
                    it=it,
                    global_step=global_step,
                    total_loss=total_loss,
                    best_val=best_val,
                )
                print("Training paused. Re-run with resume=True (--resume) to continue.")
                return False

            if save_every > 0 and global_step % save_every == 0:
                wandb.log({
                    "train/loss_step": loss.item(),
                    "lr": lr,
                    "epoch": epoch,
                }, step=global_step)

                save_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer=optimizer,
                    epoch=epoch,
                    it=it,
                    global_step=global_step,
                    total_loss=total_loss,
                    best_val=best_val,
                )

        average_loss = total_loss / max(it, 1)

        print(
            f"Epoch [{epoch + 1}/{cfg['num_epochs']}], "
            f"Loss: {average_loss:.4f}"
        )

        best_val, val_loss = validate(
            model, cfg, device, best_val, label=f"Epoch [{epoch + 1}/{cfg['num_epochs']}]"
        )
        wandb.log({
            "epoch": epoch,
            "global_step": global_step,
            "train/loss": average_loss,
            "val/loss": val_loss,
            "val/best_loss": best_val,
            "lr": optimizer.param_groups[0]["lr"],
        }, step=global_step)

        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            epoch + 1,
            0,
            global_step,
            0.0,
            best_val=best_val,
        )

    return True


@torch.no_grad()
def evaluate(model, cfg, device):
    model.eval()

    val_dataset = CustomDataset(
        "data/val.npy",
        cfg["context_length"],
        samples_per_epoch=cfg.get("val_samples"),
        seed=1234,
        epoch=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["batch_size"],
    )

    max_batches = cfg.get("val_batches", 100)
    total_loss, n_samples = 0.0, 0

    for b, (x, y) in enumerate(val_loader):
        if max_batches > 0 and b >= max_batches:
            break

        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
        )

        total_loss += loss.item() * x.size(0)
        n_samples += x.size(0)

    model.train()
    return total_loss / max(n_samples, 1)


def save_best_model(path, model):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)


def validate(model, cfg, device, best_val, label):
    val_loss = evaluate(model, cfg, device)
    print(f"{label} | Val loss: {val_loss:.4f}, Perplexity: {math.exp(val_loss):.2f}")
    if val_loss < best_val:
        best_val = val_loss
        best_path = default_best_path(cfg)
        save_best_model(best_path, model)
        print(f"New best validation loss, model saved to {best_path}")
    return best_val, val_loss


def get_total_steps(cfg):
    if cfg.get("total_steps", 0) > 0:
        return cfg["total_steps"]

    if cfg.get("max_iter", 0) > 0:
        return cfg["max_iter"] * cfg["num_epochs"]

    samples = cfg.get("samples_per_epoch")

    if samples is None:
        data = np.load("data/train.npy", mmap_mode="r")
        block_size = cfg["context_length"]
        samples = (len(data) - block_size - 1) // block_size + 1

    steps_per_epoch = math.ceil(samples / cfg["batch_size"])

    return steps_per_epoch * cfg["num_epochs"]


def get_lr(global_step, cfg, total_steps):
    min_lr_ratio = cfg.get("min_lr_ratio", 0.1)
    min_lr = cfg["lr"] * min_lr_ratio
    warmup_iters = cfg.get("warmup_iters", 0)

    if warmup_iters > 0 and global_step < warmup_iters:
        return cfg["lr"] * (global_step + 1) / warmup_iters

    if total_steps <= warmup_iters or global_step >= total_steps:
        return min_lr

    progress = (global_step - warmup_iters) / max(1, total_steps - warmup_iters)
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (cfg["lr"] - min_lr)

        
    