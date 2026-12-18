"""Train the JAK1 fragment-conditioned junction-tree VAE."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from ..core.jtnn_vae import JTNNVAE
from ..core.vocab import Vocab
from ..data.datautils import training_batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    entries = (args.run / "vocab.txt").read_text().split()
    vocab = Vocab(entries)
    model = JTNNVAE(vocab, 450, 56, 20, 3).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    step = 0
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        batches = 0
        for batch in training_batches(args.run, vocab, args.batch_size):
            step += 1
            beta = 0.01 * min(step / 10000, 1.0)
            optimizer.zero_grad(set_to_none=True)
            loss, *_ = model(batch, beta)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 50.0, error_if_nonfinite=True)
            optimizer.step()
            if step % 50000 == 0:
                for group in optimizer.param_groups:
                    group["lr"] = max(1e-6, group["lr"] * 0.9)
            total += loss.item()
            batches += 1
            if step == 1 or step % 10 == 0:
                print(f"Step {step}: loss={loss.item():.4f}", flush=True)
        if not batches:
            raise ValueError("No full training batch. Run scripts/preprocess.py or reduce --batch-size.")
        print(f"Epoch {epoch}: step={step} beta={beta:.6f} loss={total / batches:.4f}", flush=True)
        torch.save(
            {
                "domain": "JAK1",
                "model_state_dict": model.state_dict(),
                "vocab": entries,
                "epoch": epoch,
            },
            args.run / "vae.pt",
        )


if __name__ == "__main__":
    main()
