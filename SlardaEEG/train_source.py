"""Train the source sleep-stage classifier, initialized by a CPC checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from data import load_split, make_loader
from models import EEGClassifier


def evaluate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for signals, labels in loader:
            signals, labels = signals.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            logits, _ = model(signals)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
    if not count:
        raise ValueError("Evaluation split is empty")
    return loss_sum / count, correct / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../processed_dataset_subject_split"))
    parser.add_argument("--domain", choices=("a", "b"), default="a")
    parser.add_argument("--cpc-checkpoint", type=Path, default=Path("checkpoints/subject_split/cpc_a.pt"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/subject_split/source_a.pt"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    train_x, train_y = load_split(args.data_dir, "train", args.domain)
    val_x, val_y = load_split(args.data_dir, "val", args.domain)
    train_loader = make_loader(train_x, train_y, args.batch_size, shuffle=True)
    val_loader = make_loader(val_x, val_y, args.batch_size)

    cpc_checkpoint = torch.load(args.cpc_checkpoint, map_location="cpu")
    if cpc_checkpoint.get("stage") != "cpc_pretraining":
        raise ValueError("CPC checkpoint is missing stage=cpc_pretraining metadata")
    if cpc_checkpoint.get("domain") != args.domain:
        raise ValueError("CPC checkpoint domain must match source classifier domain")

    model = EEGClassifier().to(device)
    model.encoder.load_state_dict(cpc_checkpoint["encoder_state_dict"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.99))
    criterion = nn.CrossEntropyLoss()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, count = 0.0, 0, 0
        for signals, labels in train_loader:
            signals, labels = signals.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(signals)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item() * labels.size(0)
            correct += (logits.detach().argmax(1) == labels).sum().item()
            count += labels.size(0)
        if not count:
            raise ValueError("Source training split is empty")
        val_loss, val_acc = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": total_loss / count,
               "train_accuracy": correct / count, "val_loss": val_loss,
               "val_accuracy": val_acc}
        history.append(row)
        print(json.dumps(row))
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "stage": "source_supervised", "domain": args.domain,
                "epoch": epoch, "validation_loss": val_loss,
                "model_state_dict": model.state_dict(),
                "encoder_state_dict": model.encoder.state_dict(),
                "cpc_checkpoint": str(args.cpc_checkpoint), "seed": args.seed,
            }, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best source checkpoint: {args.output} (val loss {best_val:.6f})")


if __name__ == "__main__":
    main()
