"""Adapt the CPC-initialized source classifier from domain a to domain b."""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from sklearn.metrics import classification_report, confusion_matrix

from data import load_split, make_loader
from models import DomainDiscriminator, EEGClassifier


def metrics(model, samples, labels, device):
    loader = make_loader(samples, labels, batch_size=64)
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for signals, truth in loader:
            logits, _ = model(signals.to(device, non_blocking=True))
            predictions.extend(logits.argmax(1).cpu().tolist())
            targets.extend(truth.tolist())
    return {
        "accuracy": sum(p == y for p, y in zip(predictions, targets)) / max(1, len(targets)),
        "classification_report": classification_report(
            targets, predictions, labels=list(range(5)),
            target_names=["W", "N1", "N2", "N3", "REM"],
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=list(range(5))).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../processed_dataset_subject_split"))
    parser.add_argument("--source", choices=("a", "b"), default="a")
    parser.add_argument("--target", choices=("a", "b"), default="b")
    parser.add_argument("--source-checkpoint", type=Path, default=Path("checkpoints/subject_split/source_a.pt"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--disc-lr", type=float, default=1e-3)
    parser.add_argument("--teacher-weight", type=float, default=0.1)
    parser.add_argument("--confidence", type=float, default=0.9)
    parser.add_argument("--ema", type=float, default=0.996)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/subject_split"))
    args = parser.parse_args()
    if args.source == args.target:
        parser.error("source and target must differ")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    checkpoint = torch.load(args.source_checkpoint, map_location="cpu")
    if checkpoint.get("stage") != "source_supervised" or checkpoint.get("domain") != args.source:
        raise ValueError("Source checkpoint stage/domain does not match this adaptation run")

    source_model = EEGClassifier().to(device)
    source_model.load_state_dict(checkpoint["model_state_dict"])
    source_model.eval()
    for parameter in source_model.parameters():
        parameter.requires_grad_(False)
    target_model = copy.deepcopy(source_model).to(device)
    teacher_model = copy.deepcopy(source_model).to(device)
    teacher_model.eval()
    for parameter in teacher_model.parameters():
        parameter.requires_grad_(False)

    discriminator = DomainDiscriminator().to(device)
    source_x, source_y = load_split(args.data_dir, "train", args.source)
    target_x, _ = load_split(args.data_dir, "train", args.target)
    source_loader = make_loader(source_x, source_y, args.batch_size, shuffle=True, drop_last=True)
    target_loader = make_loader(target_x, batch_size=args.batch_size, shuffle=True, drop_last=True)
    if not len(source_loader) or not len(target_loader):
        raise ValueError("A training split has fewer samples than the batch size")

    criterion_domain = nn.BCEWithLogitsLoss()
    criterion_class = nn.CrossEntropyLoss()
    encoder_optimizer = torch.optim.Adam(target_model.parameters(), lr=args.lr,
                                         betas=(0.5, 0.99), weight_decay=3e-4)
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=args.disc_lr,
                                               betas=(0.5, 0.99), weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(encoder_optimizer, step_size=10, gamma=0.1)
    history = []

    for epoch in range(1, args.epochs + 1):
        target_model.train()
        discriminator.train()
        sums = {"domain_loss": 0.0, "pseudo_loss": 0.0, "confident": 0, "steps": 0}
        for (source_signals, source_labels), (target_signals,) in zip(source_loader, target_loader):
            source_signals = source_signals.to(device, non_blocking=True)
            source_labels = source_labels.to(device, non_blocking=True)
            target_signals = target_signals.to(device, non_blocking=True)

            with torch.no_grad():
                _, (_, source_features) = source_model(source_signals)
            target_logits, (_, target_features) = target_model(target_signals)

            # Train the discriminator to distinguish source from target features.
            discriminator_optimizer.zero_grad(set_to_none=True)
            domain_logits = discriminator(torch.cat((source_features, target_features), dim=0).detach())
            domain_labels = torch.cat((
                torch.ones(source_features.size(0), 1, device=device),
                torch.zeros(target_features.size(0), 1, device=device),
            ), dim=0)
            domain_loss = criterion_domain(domain_logits, domain_labels)
            domain_loss.backward()
            discriminator_optimizer.step()

            # Update target encoder to fool the discriminator and match confident teacher labels.
            encoder_optimizer.zero_grad(set_to_none=True)
            discriminator_optimizer.zero_grad(set_to_none=True)
            adversarial_logits = discriminator(target_features)
            adversarial_loss = criterion_domain(
                adversarial_logits, torch.ones_like(adversarial_logits)
            )
            with torch.no_grad():
                teacher_logits, _ = teacher_model(target_signals)
                probabilities = teacher_logits.softmax(dim=1)
                confidence, pseudo_labels = probabilities.max(dim=1)
                mask = confidence >= args.confidence
            pseudo_loss = (criterion_class(target_logits[mask], pseudo_labels[mask])
                           if mask.any() else target_logits.sum() * 0.0)
            total_loss = adversarial_loss + args.teacher_weight * pseudo_loss
            total_loss.backward()
            encoder_optimizer.step()
            discriminator_optimizer.step()

            with torch.no_grad():
                for teacher_param, target_param in zip(teacher_model.parameters(), target_model.parameters()):
                    teacher_param.mul_(args.ema).add_(target_param, alpha=1.0 - args.ema)
            sums["domain_loss"] += domain_loss.detach().item()
            sums["pseudo_loss"] += pseudo_loss.detach().item()
            sums["confident"] += int(mask.sum().item())
            sums["steps"] += 1
        scheduler.step()
        if not sums["steps"]:
            raise ValueError("No paired source/target batches were processed")
        row = {
            "epoch": epoch,
            "domain_loss": sums["domain_loss"] / sums["steps"],
            "pseudo_loss": sums["pseudo_loss"] / sums["steps"],
            "mean_confident_per_step": sums["confident"] / sums["steps"],
        }
        history.append(row)
        print(json.dumps(row))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"slarda_{args.source}_to_{args.target}"
    target_path = args.output_dir / f"{run_name}.pt"
    torch.save({
        "stage": "slarda_adaptation", "source": args.source, "target": args.target,
        "epochs": args.epochs, "model_state_dict": target_model.state_dict(),
        "source_checkpoint": str(args.source_checkpoint), "seed": args.seed,
    }, target_path)

    # Release large training tensors before loading the held-out target test split.
    del source_loader, target_loader, source_x, source_y, target_x
    test_x, test_y = load_split(args.data_dir, "test", args.target)
    result = {
        "source": args.source,
        "target": args.target,
        "target_test_source_only": metrics(source_model, test_x, test_y, device),
        "target_test_slarda": metrics(target_model, test_x, test_y, device),
        "history": history,
    }
    result_path = args.output_dir / f"{run_name}_results.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "target_test_source_only_accuracy": result["target_test_source_only"]["accuracy"],
        "target_test_slarda_accuracy": result["target_test_slarda"]["accuracy"],
        "checkpoint": str(target_path), "results": str(result_path),
    }))


if __name__ == "__main__":
    main()
