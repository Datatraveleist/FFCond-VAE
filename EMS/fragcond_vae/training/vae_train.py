# -*- coding: utf-8 -*-
"""Train the rule-constrained single-bond JT-VAE.

This script matches the optimized JTNNVAE interface:
    loss, kl, word_acc, topo_acc, assm_acc = model(batch, beta)

The implementation is organized as the ``fragcond_vae`` package.  Run this
module through ``scripts/train.py`` from the project root.

The training data are expected to be preprocessed MolTree batches readable by
``datautils.MolTreeFolder``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from ..core.vocab import Vocab
from ..core.jtnn_vae import JTNNVAE

from ..data.datautils import MolTreeFolder


@dataclass
class RunningStats:
    steps: int = 0
    samples: int = 0
    loss: float = 0.0
    kl: float = 0.0
    word_acc: float = 0.0
    topo_acc: float = 0.0
    assm_acc: float = 0.0
    grad_norm: float = 0.0

    def update(
        self,
        batch_size: int,
        loss: float,
        kl: float,
        word_acc: float,
        topo_acc: float,
        assm_acc: float,
        grad_norm: float,
    ) -> None:
        self.steps += 1
        self.samples += int(batch_size)
        self.loss += float(loss)
        self.kl += float(kl)
        self.word_acc += float(word_acc)
        self.topo_acc += float(topo_acc)
        self.assm_acc += float(assm_acc)
        self.grad_norm += float(grad_norm)

    def means(self) -> Dict[str, float]:
        d = max(1, self.steps)
        return {
            "loss": self.loss / d,
            "kl": self.kl / d,
            "word_acc": self.word_acc / d,
            "topo_acc": self.topo_acc / d,
            "assm_acc": self.assm_acc / d,
            "grad_norm": self.grad_norm / d,
        }

    def reset(self) -> None:
        self.steps = 0
        self.samples = 0
        self.loss = 0.0
        self.kl = 0.0
        self.word_acc = 0.0
        self.topo_acc = 0.0
        self.assm_acc = 0.0
        self.grad_norm = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train optimized energetic-molecule JT-VAE")

    parser.add_argument("--train", default="train", help="Directory containing preprocessed training data")
    parser.add_argument("--vocab", default="vocab.txt", help="Vocabulary file with one fragment SMILES per line")
    parser.add_argument("--save_dir", default="vae_model", help="Output directory for models and logs")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume training from")

    parser.add_argument("--hidden_size", type=int, default=450)
    parser.add_argument(
        "--latent_size",
        type=int,
        default=56,
        help="Total latent dimension; must be even to split equally between tree and graph",
    )
    parser.add_argument("--depthT", type=int, default=20, help="Tree message-passing depth")
    parser.add_argument("--depthG", type=int, default=3, help="Molecular graph message-passing depth")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--clip_norm", type=float, default=50.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)

    parser.add_argument("--beta_start", type=float, default=0.0)
    parser.add_argument("--beta_max", type=float, default=0.01)
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=10000,
        help="Optimizer steps for the linear KL weight ramp from beta_start to beta_max",
    )
    parser.add_argument(
        "--kl_anneal_interval",
        type=int,
        default=1,
        help="Optimizer steps between beta updates",
    )

    parser.add_argument("--lr_decay", type=float, default=0.9)
    parser.add_argument(
        "--lr_decay_interval",
        type=int,
        default=50000,
        help="Optimizer steps between learning rate decays; nonpositive values disable decay",
    )
    parser.add_argument("--min_lr", type=float, default=1e-6)

    parser.add_argument("--print_iter", type=int, default=10)
    parser.add_argument("--save_iter", type=int, default=50)
    parser.add_argument(
        "--save_epoch",
        action="store_true",
        help="Save an additional checkpoint after each epoch",
    )
    parser.add_argument(
        "--no_shuffle",
        action="store_true",
        help="Disable shuffling of training files and batches",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU execution. Older versions of nnutils.create_var may default to CUDA.",
    )
    parser.add_argument(
        "--detect_anomaly",
        action="store_true",
        help="Enable autograd anomaly detection for debugging; this slows training considerably",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def load_vocab(path: str) -> Tuple[Vocab, list[str]]:
    vocab_path = Path(path)
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")

    entries: list[str] = []
    seen = set()
    with vocab_path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            smi = raw.strip()
            if not smi or smi.startswith("#"):
                continue
            smi = smi.split()[0]
            if smi in seen:
                continue
            seen.add(smi)
            entries.append(smi)

    if not entries:
        raise ValueError(f"Empty vocabulary: {vocab_path}")

    return Vocab(entries), entries


def build_loader(args: argparse.Namespace, vocab: Vocab) -> Iterable[Any]:
    """Create MolTreeFolder while tolerating common API variants."""
    train_path = Path(args.train)
    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found: {train_path}")

    signature = inspect.signature(MolTreeFolder)
    params = signature.parameters
    kwargs: Dict[str, Any] = {}

    optional_values = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "shuffle": not args.no_shuffle,
        "assm": True,
        "replicate": None,
    }
    for name, value in optional_values.items():
        if name in params and value is not None:
            kwargs[name] = value

    # Most JT-VAE repositories use MolTreeFolder(data_folder, vocab, ...).
    try:
        return MolTreeFolder(str(train_path), vocab, **kwargs)
    except TypeError as first_error:
        # Some forks use keyword names such as data_folder/train_path.
        path_names = ("data_folder", "folder", "train_path", "data_path", "path")
        vocab_names = ("vocab", "vocabulary")
        named: Dict[str, Any] = dict(kwargs)
        for name in path_names:
            if name in params:
                named[name] = str(train_path)
                break
        for name in vocab_names:
            if name in params:
                named[name] = vocab
                break
        try:
            return MolTreeFolder(**named)
        except TypeError as second_error:
            raise TypeError(
                "Could not instantiate datautils.MolTreeFolder with signature "
                f"{signature}. Adapt build_loader() to datautils.py.\n"
                f"Positional argument error: {first_error}\n"
                f"Keyword argument error: {second_error}"
            ) from second_error


def infer_batch_size(batch: Any, default: int) -> int:
    try:
        mol_batch = batch[0]
        return len(mol_batch)
    except Exception:
        return int(default)


def current_beta(args: argparse.Namespace, global_step: int) -> float:
    if args.warmup_steps <= 0:
        return float(args.beta_max)
    effective_step = (global_step // max(1, args.kl_anneal_interval)) * max(
        1, args.kl_anneal_interval
    )
    ratio = min(1.0, effective_step / float(args.warmup_steps))
    return float(args.beta_start + ratio * (args.beta_max - args.beta_start))


def save_checkpoint(
    save_dir: Path,
    model: JTNNVAE,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    epoch: int,
    global_step: int,
    beta: float,
    tag: str,
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "domain": "EMS",
        "vocab": list(model.vocab.vocab),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "beta": float(beta),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
        "torch_version": str(torch.__version__),
    }

    final_path = save_dir / f"checkpoint_{tag}.pt"
    temp_path = save_dir / f".{final_path.name}.tmp"
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, final_path)

    # Sampling/reconstruction scripts often expect a plain state_dict.
    state_path = save_dir / f"model_{tag}.pt"
    temp_state_path = save_dir / f".{state_path.name}.tmp"
    torch.save(model.state_dict(), temp_state_path)
    os.replace(temp_state_path, state_path)

    latest_path = save_dir / "checkpoint_latest.pt"
    shutil.copy2(final_path, latest_path)
    return final_path


def load_checkpoint(
    path: str,
    model: JTNNVAE,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[int, int, float]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        if checkpoint.get("domain", "EMS") != "EMS":
            raise ValueError("Expected an EMS VAE checkpoint.")
        if checkpoint.get("vocab", model.vocab.vocab) != model.vocab.vocab:
            raise ValueError("Vocabulary entries or order differ from the EMS checkpoint.")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0))
        global_step = int(checkpoint.get("global_step", 0))
        beta = float(checkpoint.get("beta", 0.0))
        return start_epoch, global_step, beta

    # Also accept a plain model state_dict.
    model.load_state_dict(checkpoint, strict=True)
    return 0, 0, 0.0


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def decay_learning_rate(
    optimizer: torch.optim.Optimizer,
    factor: float,
    min_lr: float,
) -> float:
    new_lr = math.inf
    for group in optimizer.param_groups:
        group["lr"] = max(float(min_lr), float(group["lr"]) * float(factor))
        new_lr = min(new_lr, float(group["lr"]))
    return float(new_lr)


def main() -> None:
    args = parse_args()
    if args.latent_size <= 0 or args.latent_size % 2 != 0:
        raise ValueError(
            "--latent_size must be positive and even to split equally between tree and molecular latents."
        )
    if args.batch_size <= 0 or args.epochs <= 0:
        raise ValueError("--batch_size and --epochs must be positive.")

    set_seed(args.seed)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    write_json(save_dir / "train_config.json", vars(args))

    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"[Device] {device}")

    vocab, vocab_entries = load_vocab(args.vocab)
    print(f"[Vocab] {len(vocab_entries)} fragments")

    model = JTNNVAE(
        vocab=vocab,
        hidden_size=args.hidden_size,
        latent_size=args.latent_size,
        depthT=args.depthT,
        depthG=args.depthG,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    global_step = 0
    beta = current_beta(args, global_step)
    if args.resume:
        start_epoch, global_step, loaded_beta = load_checkpoint(
            args.resume, model, optimizer, device
        )
        if start_epoch >= args.epochs:
            raise ValueError("--epochs must exceed the completed epochs in the checkpoint.")
        beta = loaded_beta if global_step > 0 else current_beta(args, global_step)
        print(f"[Resume] epoch={start_epoch}, step={global_step}, beta={beta:.6g}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] total_params={total_params:,}, trainable_params={trainable_params:,}")

    log_path = save_dir / "train_log.jsonl"
    stats = RunningStats()
    train_start = time.time()

    try:
        for epoch in range(start_epoch, args.epochs):
            # Recreate the folder iterator each epoch. This is important for
            # MolTreeFolder implementations that are one-shot generators and
            # also allows file-level shuffling to refresh.
            loader = build_loader(args, vocab)
            model.train()
            epoch_start = time.time()
            epoch_steps = 0

            for batch in loader:
                global_step += 1
                epoch_steps += 1
                beta = current_beta(args, global_step)

                optimizer.zero_grad(set_to_none=True)
                output = model(batch, beta)
                if not isinstance(output, (tuple, list)) or len(output) != 5:
                    raise RuntimeError(
                        "Expected jtnn_vae.py forward() to return five values: "
                        "loss, kl, word_acc, topo_acc, assm_acc. "
                        f"Got: {type(output)} / length={getattr(output, '__len__', lambda: '?')()}"
                    )

                loss, kl_div, word_acc, topo_acc, assm_acc = output
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"step={global_step} non-finite loss: {loss.detach().item()}"
                    )

                loss.backward()
                grad_norm_tensor = clip_grad_norm_(
                    model.parameters(),
                    max_norm=args.clip_norm,
                    error_if_nonfinite=True,
                )
                optimizer.step()

                grad_norm = float(grad_norm_tensor.detach().item())
                batch_size = infer_batch_size(batch, args.batch_size)
                stats.update(
                    batch_size=batch_size,
                    loss=float(loss.detach().item()),
                    kl=float(kl_div),
                    word_acc=float(word_acc),
                    topo_acc=float(topo_acc),
                    assm_acc=float(assm_acc),
                    grad_norm=grad_norm,
                )

                if args.lr_decay_interval > 0 and global_step % args.lr_decay_interval == 0:
                    lr = decay_learning_rate(optimizer, args.lr_decay, args.min_lr)
                    print(f"[LR] step={global_step}, lr={lr:.8g}")

                if args.print_iter > 0 and global_step % args.print_iter == 0:
                    means = stats.means()
                    lr = min(float(g["lr"]) for g in optimizer.param_groups)
                    elapsed = max(1e-9, time.time() - train_start)
                    payload = {
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        "samples": stats.samples,
                        "loss": means["loss"],
                        "kl": means["kl"],
                        "beta": beta,
                        "word_acc": means["word_acc"],
                        "topo_acc": means["topo_acc"],
                        "assm_acc": means["assm_acc"],
                        "grad_norm": means["grad_norm"],
                        "lr": lr,
                        "elapsed_sec": elapsed,
                    }
                    append_jsonl(log_path, payload)
                    print(
                        "[Train] "
                        f"epoch={epoch + 1}/{args.epochs} "
                        f"step={global_step} "
                        f"loss={means['loss']:.4f} "
                        f"kl={means['kl']:.4f} "
                        f"beta={beta:.6f} "
                        f"word={means['word_acc']:.4f} "
                        f"topo={means['topo_acc']:.4f} "
                        f"assm={means['assm_acc']:.4f} "
                        f"grad={means['grad_norm']:.3f} "
                        f"lr={lr:.3e}"
                    )
                    stats.reset()

                if args.save_iter > 0 and global_step % args.save_iter == 0:
                    path = save_checkpoint(
                        save_dir=save_dir,
                        model=model,
                        optimizer=optimizer,
                        args=args,
                        epoch=epoch,
                        global_step=global_step,
                        beta=beta,
                        tag=f"step_{global_step}",
                    )
                    print(f"[Checkpoint] {path}")

            if epoch_steps == 0:
                raise RuntimeError(
                    "No batches read this epoch. Check --train, preprocessed files and MolTreeFolder."
                )

            epoch_payload = {
                "event": "epoch_end",
                "epoch": epoch + 1,
                "global_step": global_step,
                "beta": beta,
                "epoch_steps": epoch_steps,
                "epoch_elapsed_sec": time.time() - epoch_start,
            }
            append_jsonl(log_path, epoch_payload)
            print(
                f"[Epoch] {epoch + 1} completed, steps={epoch_steps}, "
                f"time={epoch_payload['epoch_elapsed_sec']:.1f}s"
            )

            if args.save_epoch:
                path = save_checkpoint(
                    save_dir=save_dir,
                    model=model,
                    optimizer=optimizer,
                    args=args,
                    epoch=epoch + 1,
                    global_step=global_step,
                    beta=beta,
                    tag=f"epoch_{epoch + 1}",
                )
                print(f"[Checkpoint] {path}")

    except KeyboardInterrupt:
        path = save_checkpoint(
            save_dir=save_dir,
            model=model,
            optimizer=optimizer,
            args=args,
            epoch=epoch if "epoch" in locals() else start_epoch,
            global_step=global_step,
            beta=beta,
            tag=f"interrupted_step_{global_step}",
        )
        print(f"\n[Interrupted] Saved to: {path}")
        raise

    final_path = save_checkpoint(
        save_dir=save_dir,
        model=model,
        optimizer=optimizer,
        args=args,
        epoch=args.epochs,
        global_step=global_step,
        beta=beta,
        tag="final",
    )
    print(f"[Finished] final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
