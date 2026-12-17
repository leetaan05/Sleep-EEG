"""CPC pretraining on labeled-source EEG (sleep-stage labels are ignored)."""

import argparse
import json
from pathlib import Path

import torch

from data import load_split, make_loader
from models import CPC, EEGEncoder


def epoch_pass(encoder, cpc, loader, device, optimizer=None):
    training = optimizer is not None
    encoder.train(training)
    cpc.train(training)
    total, count = 0.0, 0
    for (signals,) in loader:
        signals = signals.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            loss = cpc(encoder(signals))
            if training:
                loss.backward()
                optimizer.step()
        total += loss.detach().item() * signals.size(0)
        count += signals.size(0)
    if not count:
        raise ValueError("CPC loader is empty; check split size and batch size")
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../processed_dataset_subject_split"))
    parser.add_argument("--domain", choices=("a", "b"), default="a")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/subject_split/cpc_a.pt"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    train_x, _ = load_split(args.data_dir, "train", args.domain)
    val_x, _ = load_split(args.data_dir, "val", args.domain)
    train_loader = make_loader(train_x, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = make_loader(val_x, batch_size=args.batch_size, drop_last=False)

    encoder = EEGEncoder().to(device)
    cpc = CPC().to(device)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(cpc.parameters()), lr=args.lr,
                                 betas=(0.9, 0.99))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = epoch_pass(encoder, cpc, train_loader, device, optimizer)
        val_loss = epoch_pass(encoder, cpc, val_loader, device)
        record = {"epoch": epoch, "train_cpc_loss": train_loss, "val_cpc_loss": val_loss}
        history.append(record)
        print(json.dumps(record))
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "stage": "cpc_pretraining", "domain": args.domain,
                "epoch": epoch, "validation_loss": val_loss,
                "encoder_state_dict": encoder.state_dict(),
                "cpc_state_dict": cpc.state_dict(), "seed": args.seed,
            }, args.output)
    log_path = args.output.with_suffix(".json")
    log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best CPC checkpoint: {args.output} (val loss {best_val:.6f})")


if __name__ == "__main__":
    main()
